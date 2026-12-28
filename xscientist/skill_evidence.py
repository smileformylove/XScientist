"""Audit evidence and independent reruns for directly targeted, committed claims.

Each metric counts distinct source units with a determinate status. Reproduction
uses verified + failed. Evidence uses verified + deficient. A completed review
does not establish rerun success. An absent rerun supplies no negative signal.
Independence means declared producer and evaluator identities are disjoint.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from ai_scientist.protocol.schemas import schema_validator
from ai_scientist.utils.principal_identity import canonical_principal

from .research_authority import require_independent_evaluator
from .research_closure import (
    _claim_reproduction_binding,
    _effective_superseded_ids,
    _failed_computational_rerun,
    _receipt_integrity_issues,
    _targets,
    audit_research_closure,
    build_reproduction_target_binding,
)
from .research_git import (
    ResearchGitError,
    _run_git,
    list_research_objects_at_ref,
    show_checkpoint,
)
from .research_vcs import ResearchRepository

_REPRODUCTION_CODES = {
    "missing_verified_reproduction",
    "inactive_reproduction",
    "invalid_reproduction_receipt",
}


class _Committed:
    """Keep the authority traversal on the same immutable DAG as the audit."""

    def __init__(self, repo, head):
        self.path = repo.path
        self.head = head
        self.objects = {
            item["object_id"]: item
            for item in list_research_objects_at_ref(repo.path, head)
        }
        self.inactive = _effective_superseded_ids(self.objects)
        self._bindings = {}

    def get(self, ref):
        if ref not in self.objects:
            raise ResearchGitError("missing committed scientific provenance")
        return self.objects[ref]

    def binding(self, commit, targets):
        key = (commit, tuple(sorted(targets)))
        if key not in self._bindings:
            if (
                not re.fullmatch(r"[0-9a-f]{40,64}", commit)
                or _run_git(
                    self.path,
                    ["merge-base", "--is-ancestor", commit, self.head],
                    check=False,
                ).returncode
            ):
                raise ResearchGitError("reproduction is outside the audited history")
            source = show_checkpoint(self.path, commit)
            if not source["checkpoint_hash_valid"]:
                raise ResearchGitError("invalid reproduction source checkpoint")
            environment = (
                source["checkpoint"].get("reproduce", {}).get("environment") or {}
            )
            self._bindings[key] = (
                build_reproduction_target_binding(self.path, targets, ref=commit),
                environment.get("content_hash"),
            )
        return self._bindings[key]


def _independent(graph, item, targets, producers):
    actor = item["actor"]
    if actor["authority"] != "independent_evaluator":
        return False
    try:
        receipt = require_independent_evaluator(
            graph,
            evaluator_id=actor["actor_id"],
            target_ids=sorted(targets),
            label="skill evidence",
        )
        return item["payload"].get("independence") == receipt and all(
            canonical_principal(producer) != receipt["evaluator_principal"]
            for producer in producers
        )
    except (ResearchGitError, ValueError):
        return False


def _evidence(graph, row, producers):
    missing = set(row["missing"]) - _REPRODUCTION_CODES
    subjects = set(row["evidence_ids"]) | set(row["argument_ids"])
    refs = set(row["reproduction_closure_ids"])
    checks = {
        "trace_complete": row["trace_complete"],
        "replay_ready": row["replay_ready"],
        "blocker_codes": sorted(missing),
    }
    if missing - {"claim_not_verified", "missing_passing_gate"}:
        return "deficient", "evidence_closure_blocked", refs, checks
    if missing:
        return "unverified", "review_pending", refs, checks
    for gate_id in row["gate_ids"]:
        gate = graph.get(gate_id)
        if (
            gate_id in graph.inactive
            or gate["state"] != "verified"
            or gate["actor"]["authority"] != "deterministic_gate"
            or gate["payload"].get("claim_promotion_allowed") is not True
            or gate["payload"].get("decision") != "promote"
            or gate["payload"].get("required_failures")
        ):
            continue
        for ref in _targets(gate, relation_types=("evaluates",)):
            review = graph.get(ref)
            targets = set(_targets(review, relation_types=("evaluates",)))
            if review["kind"] != "review":
                continue
            refs.add(ref)
            if (
                ref not in graph.inactive
                and review["state"] == "verified"
                and review["payload"].get("status") == "verified"
                and review["payload"].get("claim_promotion_allowed", True) is True
                and not review["payload"].get("required_failures")
                and subjects <= targets
                and _independent(graph, review, targets, producers)
            ):
                return "verified", "independently_reviewed_closure", refs, checks
    return "unverified", "review_independence_unverified", refs, checks


def _rerun(graph, item, row, producers):
    """Check the state against the command result, then rebind both checkpoints."""
    payload = item["payload"]
    receipt = payload.get("receipt")
    if not schema_validator("reproduction_receipt").is_valid(receipt):
        return None
    if (
        receipt["schema_version"] != "xscientist.reproduction-receipt.v2"
        or receipt["reproduction_level"] != "computational_rerun"
        or not receipt["executed"]
        or type(receipt["returncode"]) is not int
        or receipt["timed_out"]
        or not receipt["objects_complete"]
        or not receipt["stdout_hash"]
        or not receipt["stderr_hash"]
        or receipt["environment"]["recorded"] is not True
        or receipt["environment"]["matches"] is not True
        or receipt["environment"]["mismatch_fields"]
    ):
        return None
    if item["state"] == "failed":
        if not _failed_computational_rerun(receipt):
            return None
    elif (
        item["state"] != "verified"
        or receipt["verdict"] != "passed"
        or receipt["returncode"] != 0
    ):
        return None
    # Native objects also project fields from the embedded receipt. Older
    # records can omit some projections but cannot contradict the receipt.
    if any(
        key in payload
        and (
            type(payload[key]) is not type(receipt[key]) or payload[key] != receipt[key]
        )
        for key in (
            "receipt_id",
            "checkpoint_hash",
            "commit",
            "reproduction_level",
            "verdict",
            "objects_complete",
            "executed",
            "returncode",
            "timed_out",
        )
    ):
        return None
    targets = set(_targets(item, relation_types=("reproduces",)))
    claim = row["claim_id"]
    closure = row["reproduction_closure_ids"]
    if (
        claim not in targets
        or not targets <= {claim, *closure}
        or not _independent(graph, item, targets, producers)
    ):
        return None
    if _receipt_integrity_issues(
        item,
        repo=graph.path,
        objects=graph.objects,
        reproduction_target_ids=targets,
        expected_claim_binding=_claim_reproduction_binding(
            claim, closure, graph.objects
        ),
        producer_ids=producers,
        allow_failed=True,
    ):
        return None
    try:
        binding, environment = graph.binding(receipt["commit"], targets)
        if (
            not environment
            or environment != receipt["environment"]["recorded_content_hash"]
            or binding != receipt["target_binding"]
        ):
            return None
    except ResearchGitError:
        return None
    return item["state"]


def _reproduction(graph, row, producers):
    refs = set(row["reproduction_ids"]) - graph.inactive
    if not refs:
        return "unverified", "no_active_receipt", refs
    if not row["replay_ready"]:
        return "unverified", "missing_replay_inputs", refs
    statuses = {
        _rerun(graph, graph.get(ref), row, producers)
        for ref in refs
        if graph.get(ref)["actor"]["authority"] == "independent_evaluator"
        or graph.get(ref)["state"] == "verified"
    }
    if not statuses or None in statuses:
        return "unverified", "unverified_receipt", refs
    if len(statuses) > 1:
        return "unverified", "conflicting_reruns", refs
    status = statuses.pop()
    return status, "independent_rerun_" + status, refs


def evaluate_skill_evidence(
    repo: ResearchRepository, *, head: str, target_refs: Sequence[str]
) -> dict:
    """Evaluate each direct claim at one committed head under the caller's read lock."""
    if (
        not isinstance(target_refs, Sequence)
        or isinstance(target_refs, (str, bytes))
        or any(
            not isinstance(ref, str) or not re.fullmatch(r"rso-[0-9a-f]{16}", ref)
            for ref in target_refs
        )
    ):
        raise ResearchGitError("expected exact scientific target IDs")
    result = {"reproductions": [], "evidence": []}
    if not target_refs or not head:
        return result
    graph = _Committed(repo, repo.show(head)["commit"])
    claims = sorted(
        ref
        for ref in set(target_refs)
        if graph.objects.get(ref, {}).get("kind") == "claim"
    )
    if not claims:
        return result
    audit = audit_research_closure(repo.path, ref=graph.head, level="verify")
    if not audit["integrity"]["ok"] or not audit["trajectory"]["ok"]:
        raise ResearchGitError("cannot verify scientific checkpoint integrity")
    rows = {row["claim_id"]: row for row in audit["claims"]}
    for claim in claims:
        row = rows.get(claim)
        if not row or claim in graph.inactive:
            for metric in result:
                result[metric].append(
                    {
                        "subject_ref": claim,
                        "unit_hash": digest([metric, claim]),
                        "status": "unverified",
                        "reason_code": "inactive_claim",
                        "source_refs": [],
                    }
                )
            continue
        # Two claims citing the same experiment or literature source do not
        # establish two independent observations of scientific quality.
        origins = sorted(
            set(row["claim_attempt_ids"]) | set(row["source_snapshot_ids"])
        )
        origins = origins or row["evidence_ids"] or [claim]
        producers = {
            graph.get(ref)["actor"]["actor_id"]
            for ref in (
                claim,
                *row["evidence_ids"],
                *row["attempt_ids"],
                *row["argument_ids"],
            )
        }
        status, reason, refs, checks = _evidence(graph, row, producers)
        result["evidence"].append(
            {
                "subject_ref": claim,
                "unit_hash": digest(["evidence", origins]),
                "status": status,
                "reason_code": reason,
                "source_refs": sorted(refs),
                **checks,
            }
        )
        status, reason, refs = _reproduction(graph, row, producers)
        result["reproductions"].append(
            {
                "subject_ref": claim,
                "unit_hash": digest(["reproductions", origins]),
                "status": status,
                "reason_code": reason,
                "source_refs": sorted(refs),
            }
        )
    return result
