"""Offline scientific checks scoped to an observed skill's actual worker targets."""

from __future__ import annotations

from ai_scientist.protocol.canonical_json import canonical_content_hash
from ai_scientist.protocol.hashing import content_hash
from ai_scientist.utils.trajectory_binding import (
    ATTEMPT_DISPOSITION_PROTOCOL,
    TRAJECTORY_BINDING_PROTOCOL,
)

from .research_authority import require_independent_evaluator
from .research_closure import audit_research_closure
from .research_context import research_context_issues
from .research_git import (
    ResearchGitError,
    _head,
    _repository_read_lock,
    _repository_root,
)
from .research_lifecycle import ResearchLifecycle
from .research_vcs import ResearchRepository
from .skill_library import _Snapshot

# Descriptions and recommendations are fixed. Never propagate experiment text,
# reviewer instructions, model responses or host paths into a future prompt.
_CHECKS = {
    "terminal_negative_preserved": (
        "valid_negative_result",
        "Retain the measured result. Compare its metric and scope with the locked protocol.",
    ),
    "negative_result_unverified": (
        "evidence",
        "Recheck the attempt binding, negative disposition, measurement and original artifact.",
    ),
    "measurement_unbound": (
        "evidence",
        "Bind the result and metric values to the originating experiment and verify their digest.",
    ),
    "attempt_incomplete": (
        "method",
        "Review the execution state and disposition before interpreting this attempt.",
    ),
    "claim_outside_checkpoint": (
        "evidence",
        "Check that this exact claim is on the active frontier of the audited checkpoint.",
    ),
    "method_gap": (
        "method",
        "Compare the plan, controls and registered scope with the method asserted by the claim.",
    ),
    "evidence_gap": (
        "evidence",
        "Trace the claim to active measurements and assess unresolved counterevidence.",
    ),
    "missing_verified_reproduction": (
        "reproduction",
        "Check the executable checkpoint and require an independent rerun bound to this claim.",
    ),
    "missing_replay_inputs": (
        "reproduction",
        "Restore the recorded code, dataset, dependencies, environment and seed policy before rerunning.",
    ),
    "missing_passing_gate": (
        "independent_evaluation",
        "Check the review scope and gate authority against the complete claim lineage.",
    ),
    "local_review_objection": (
        "independent_evaluation",
        "Revisit the cited local review and verify its outstanding requirements against the evidence.",
    ),
    "local_review_advisory": (
        "independent_evaluation",
        "Retain the local review as advisory and verify external authority separately.",
    ),
    "review_binding_unverified": (
        "independent_evaluation",
        "Recheck evaluator independence, the exact review context and the matching decision gate.",
    ),
}

_METHOD_CODES = {
    "causal_claim_without_validated_mechanism",
    "causal_claim_without_quality_assessment",
    "method_discovery_without_generalization",
    "transferable_claim_without_transfer_matrix",
    "attempt_without_plan",
    "attempt_plan_not_active",
    "confirmatory_without_locked_preregistration",
    "invalid_study_phase",
    "competitive_design_without_locked_priority",
    "attempt_priority_not_locked",
    "attempt_priority_design_mismatch",
}
_REPLAY_CODES = {
    "missing_environment_identity",
    "missing_dependency_lock_identity",
    "missing_code_identity",
    "missing_data_identity",
    "seed_policy_unspecified",
}


def _finding(code: str, subject: str, refs=()) -> dict:
    category, check = _CHECKS[code]
    return {
        "category": category,
        "code": code,
        "subject_ref": subject,
        "source_refs": sorted({subject, *refs}),
        "next_check": check,
    }


def _context_targets(repo: _Snapshot, item: dict, kind: str) -> set[str]:
    payload = item["payload"]
    sources = {
        edge["target"]: repo.get(edge["target"])
        for edge in item["relations"]
        if edge["type"] == "depends_on" and edge.get("role") == "context_source"
    }
    if (
        item["kind"] != "context_snapshot"
        or item["state"] != "completed"
        or payload.get("decision_kind") != kind
        or payload.get("complete") is not True
        or research_context_issues(payload, objects=sources)
        or not payload["working_set"]["decision_usable"]
    ):
        raise ResearchGitError("invalid scientific review context")
    targets = set(payload["target_ids"])
    if not targets or not targets <= {
        row["object_id"] for row in payload["source_views"]
    }:
        raise ResearchGitError("review targets were absent from the worker view")
    return targets


def _scope(repo: _Snapshot, observation: dict) -> tuple[list[str], list[str]]:
    plan = repo.get(observation["step_refs"][0])["payload"]
    targets, contexts = set(), set()
    for ref in observation["activation_refs"]:
        step = repo.get(ref)["payload"]
        call = step["agent_call"]
        matches = [
            item
            for key in step["context_refs"]
            if (item := repo.get(key))["payload"].get("protocol_kind")
            == "research_context_snapshot"
            and item["payload"]["context_hash"] == call["context_hash"]
        ]
        if len(matches) != 1:
            raise ResearchGitError("ambiguous activated worker context")
        contexts.add(matches[0]["object_id"])
        targets.update(_context_targets(repo, matches[0], "workflow_" + call["role"]))
    if not 1 <= len(targets) <= 8 or not targets <= set(plan["context_refs"]):
        raise ResearchGitError("skill reflection targets are outside the original plan")
    return sorted(targets), sorted(contexts)


def _negative(repo, head, attempt, subject, gates):
    """Reuse the host's confirmatory gate checks, including rehashing local bytes."""
    ref = attempt["object_id"]
    unverified = _finding("negative_result_unverified", subject, [ref])
    protocols = [
        edge["target"]
        for edge in attempt["relations"]
        if edge["type"] == "depends_on" and edge.get("role") == "protocol"
    ]
    if (
        len(protocols) != 1
        or not head
        or attempt["payload"].get("quarantined")
        or attempt["payload"].get("status") != "failed"
    ):
        return unverified
    protocol = repo.get(protocols[0])
    if protocol["kind"] != "preregistration" or protocol["state"] != "locked":
        return unverified
    lifecycle = ResearchLifecycle(repo)
    records = []
    for kind in (TRAJECTORY_BINDING_PROTOCOL, ATTEMPT_DISPOSITION_PROTOCOL):
        rows = [
            item
            for item in gates
            if item["payload"].get("protocol_kind") == kind
            and item["payload"].get("attempt_id") == ref
        ]
        if len(rows) != 1 or rows[0]["state"] != "verified":
            return unverified
        key = rows[0]["object_id"]
        try:
            origin = repo.blame(key, commit=head).get("origin") or {}
            if not origin.get("commit"):
                return unverified
            lifecycle._validate_confirmatory_gate_path(
                f".xscientist/objects/gate_decision/{key}.json",
                commit=origin["commit"],
                current_head=head,
                preregistration_id=protocols[0],
            )
        except ResearchGitError:
            return unverified
        records.append(rows[0])
    binding, disposition = (item["payload"] for item in records)
    evidence = disposition.get("negative_result_evidence_id")
    if (
        disposition.get("disposition") != "terminal_negative"
        or disposition.get("attempt_record_hash") != binding["registry_row_hash"]
        or disposition.get("attempt_record_id") != binding["record_id"]
        or subject not in (ref, evidence)
    ):
        return unverified
    return _finding(
        "terminal_negative_preserved",
        subject,
        [ref, evidence, protocols[0], *(item["object_id"] for item in records)],
    )


def _experiment_findings(repo, head, item, gates):
    subject = item["object_id"]
    attempts = [item]
    if item["kind"] == "evidence":
        payload = item["payload"]
        attempts = [
            target
            for edge in item["relations"]
            if edge["type"] == "derived_from"
            and (target := repo.get(edge["target"]))["kind"] == "experiment_attempt"
        ]
        if not attempts and payload.get("protocol_kind"):
            return []
        measurement = {
            "result": payload.get("result"),
            "metrics": payload.get("metrics") or {},
        }
        if (
            not attempts
            or item["state"] not in ("completed", "verified", "promoted")
            or not measurement["result"]
            or payload.get("measurement_hash") != content_hash(measurement)
        ):
            return [_finding("measurement_unbound", subject)]
    if len(attempts) > 32:
        raise ResearchGitError("too many originating experiments for one reflection")
    findings = []
    for attempt in attempts:
        if attempt["payload"].get("failure_class") == "scientific_negative_result":
            findings.append(_negative(repo, head, attempt, subject, gates))
        elif attempt["state"] != "completed" or attempt["payload"].get("quarantined"):
            findings.append(
                _finding("attempt_incomplete", subject, [attempt["object_id"]])
            )
    return findings


def _claim_findings(repo, head, targets):
    """Use the per-claim audit, never blockers from a neighboring study."""
    audit = audit_research_closure(repo.path, ref=head, level="verify")
    if not audit["integrity"]["ok"] or not audit["trajectory"]["ok"]:
        raise ResearchGitError("cannot verify the scientific checkpoint")
    claims = {row["claim_id"]: row for row in audit["claims"]}
    findings = []
    for ref in sorted(targets):
        row = claims.get(ref)
        if row is None:
            findings.append(_finding("claim_outside_checkpoint", ref))
            continue
        missing = set(row["missing"])
        if missing & _METHOD_CODES:
            findings.append(_finding("method_gap", ref, row["plan_ids"]))
        if missing & _REPLAY_CODES:
            findings.append(_finding("missing_replay_inputs", ref, row["attempt_ids"]))
        if missing & {
            "active_claim_challenge",
            "missing_evidence_hash_anchor",
            "claim_evidence_from_noncompleted_attempt",
            "claim_without_evidence",
            "claim_evidence_not_active",
            "evidence_without_attempt",
            "inference_without_premise",
            "study_evidence_not_active",
            "completed_study_attempt_without_evidence",
            "study_evidence_without_disposition",
            "study_evidence_outside_claim_closure",
            "literature_without_source",
            "passage_without_source",
            "source_invalidated",
        }:
            findings.append(_finding("evidence_gap", ref, row["evidence_ids"]))
        if "missing_passing_gate" in missing:
            findings.append(_finding("missing_passing_gate", ref, row["gate_ids"]))
        if "missing_verified_reproduction" in missing:
            findings.append(
                _finding("missing_verified_reproduction", ref, row["reproduction_ids"])
            )
    return findings, audit["content_hash"]


def _refs(item, relation):
    return {edge["target"] for edge in item["relations"] if edge["type"] == relation}


def _check_review(repo, review, target, gate):
    """Recheck the local review's bindings without upgrading its authority."""
    payload = review["payload"]
    decision = gate["payload"]
    context_ids = _refs(review, "depends_on")
    if len(context_ids) != 1 or context_ids != _refs(gate, "depends_on"):
        return False
    if any(
        edge.get("role") != "decision_context"
        for item in (review, gate)
        for edge in item["relations"]
        if edge["type"] == "depends_on"
    ):
        return False
    context = repo.get(next(iter(context_ids)))
    try:
        if _context_targets(repo, context, "independent_evidence_review") != {target}:
            return False
        expected = require_independent_evaluator(
            repo,
            evaluator_id=review["actor"]["actor_id"],
            target_ids=[target],
            label="independent review",
        )
    except ResearchGitError:
        return False
    status = payload.get("requested_status")
    passed = status == "verified"
    failures = payload.get("required_failures")
    original = {
        "summary": payload.get("summary"),
        "status": status,
        "claim_promotion_allowed": passed,
        "required_failures": [] if passed else failures,
    }
    return (
        status in ("verified", "rejected")
        and payload.get("requested_claim_promotion_allowed") is passed
        and isinstance(failures, list)
        and context["payload"].get("rationale") == [original["summary"]]
        and context["payload"].get("constraints") == failures
        and (not passed or failures == ["external_authority_missing"])
        and review["state"] == payload.get("status") == "completed"
        and review["actor"]["authority"] == "recorder"
        and gate["actor"]["authority"] == "deterministic_gate"
        and payload.get("external_authority_required") is True
        and payload.get("independence") == expected
        and gate["state"] == "rejected"
        and decision.get("decision") == context["payload"].get("selected") == "hold"
        and decision.get("required_failures") == failures
        and all(
            data.get("context_required") is True
            and data.get("context_hash") == context["payload"]["context_hash"]
            and data.get("claim_promotion_allowed") is False
            and data.get("report_hash") == content_hash(original)
            for data in (payload, decision)
        )
    )


def _review_findings(repo, targets, gates):
    findings = []
    by_target = {}
    for gate in gates:
        evaluated = _refs(gate, "evaluates")
        if len(evaluated) == 1:
            by_target.setdefault(next(iter(evaluated)), []).append(gate)
    for review in repo.objects(kind="review"):
        evaluated = _refs(review, "evaluates")
        # Joint criticisms cannot be attributed to a particular worker target.
        if (
            len(evaluated) != 1
            or not evaluated <= targets
            or review["payload"].get("authority_scope") != "local_advisory"
        ):
            continue
        target = next(iter(evaluated))
        key = review["object_id"]
        if len(findings) >= 64:
            raise ResearchGitError("too many local reviews for one skill reflection")
        matched = by_target.get(key, [])
        if len(matched) != 1 or not _check_review(repo, review, target, matched[0]):
            findings.append(_finding("review_binding_unverified", target, [key]))
            continue
        code = (
            "local_review_objection"
            if review["payload"]["requested_status"] == "rejected"
            else "local_review_advisory"
        )
        findings.append(_finding(code, target, [key, matched[0]["object_id"]]))
    return findings


def reflect_skill(
    repository: ResearchRepository, version_ref: str, *, run_id: str
) -> dict:
    """Recheck the skill use and its assigned science, without updating either."""
    root = _repository_root(repository.path)
    with _repository_read_lock(root):
        repo = _Snapshot(ResearchRepository(root))
        skill_id = repo.version(version_ref)["payload"]["skill_id"]
        state = repo.verify(skill_id)
        repo.read(version_ref, state)
        version = next(v for v in state["versions"] if v["version_ref"] == version_ref)
        observed = next(
            (item for item in version["observations"] if item["run_id"] == run_id),
            None,
        )
        if observed is None:
            raise ResearchGitError(
                "reflection requires an observed run of this version"
            )
        targets, contexts = _scope(repo, observed)
        head = _head(root)
        gates = repo.objects(kind="gate_decision")
        findings = []
        claims = set()
        for target in targets:
            item = repo.get(target)
            if item["kind"] in {"experiment_attempt", "evidence"}:
                findings.extend(_experiment_findings(repo, head, item, gates))
            elif item["kind"] == "claim":
                claims.add(target)
        audit_hash = None
        if claims:
            checks, audit_hash = _claim_findings(repo, head, claims)
            findings.extend(checks)
        findings.extend(_review_findings(repo, set(targets), gates))
        if len(findings) > 64 or any(len(row["source_refs"]) > 128 for row in findings):
            raise ResearchGitError("scientific reflection exceeds the citation budget")
        findings.sort(
            key=lambda row: (row["subject_ref"], row["code"], row["source_refs"])
        )
        report = {
            "protocol_kind": "xscientist.skill-reflection.v1",
            "skill_id": skill_id,
            "version_ref": version_ref,
            "run_id": run_id,
            "observation_ref": observed["observation_ref"],
            "activation_refs": observed["activation_refs"],
            "context_refs": contexts,
            "target_refs": targets,
            "checkpoint_commit": head,
            "closure_hash": audit_hash,
            "workflow_outcome": observed["outcome"],
            "workflow_reason_code": observed["reason_code"],
            "findings": findings,
            "revision_suggestion": (
                "review_worker_contract"
                if observed["outcome"] == "failure"
                and observed["reason_code"] == "invalid_worker_response"
                else None
            ),
            "health_update_allowed": False,
            "automatic_revision_allowed": False,
            "scientific_conclusion_changed": False,
            "limitations": [
                "Activation alone cannot establish responsibility for the scientific outcome.",
                "Checks concern current evidence. Claim audits use the named checkpoint.",
                "Single-target local reviews establish declared identity separation only.",
                "An empty finding list cannot establish scientific validity.",
                "Negative results require retained measurements. No automatic scientific verdict follows.",
            ],
        }
        return {**report, "reflection_hash": canonical_content_hash(report)}
