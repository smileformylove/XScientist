"""Derive bounded advisory revisions from reviewed scientific or worker signals."""

from __future__ import annotations

from ai_scientist.protocol.canonical_json import canonical_content_hash
from ai_scientist.utils.semantic_memory import estimate_text_tokens

from .research_git import ResearchGitError

REVISER = "agent:skill-reviser"
SCIENCE_REVISION = "scientific_outcomes.v1"
AUDIT_REVISION = "metric_audit.v1"
_AUDIT_CHECKS = {
    "false_alarms": (
        "Avoid false alarms. Accept a clean draft when both values, the signed "
        "difference and its direction agree with the evidence. A positive gain "
        "supports improved, zero supports unchanged, a loss supports regressed. "
        'When all checks pass return {"issue":"none"}.'
    ),
    "missed_defects": (
        "Before accepting a draft, check candidate and baseline separately "
        "against their own evidence. Recompute improvement in the stated "
        "direction and check the conclusion even when the numbers look plausible."
    ),
    "wrong_field": (
        "Locate the first actual discrepancy. Compare draft.candidate to "
        "evidence.candidate, then draft.baseline to evidence.baseline. If one "
        "differs, name that field. Check improvement and conclusion against "
        "the evidence independently of any mistaken draft value."
    ),
}


def audit_change(report, *, fixes=None):
    """Record a reproducible recipe without publishing the private trial."""
    from .skill_metric_audit import PROTOCOL, ERRORS

    if report["protocol_kind"] != PROTOCOL or report["status"] != "completed":
        raise ResearchGitError("revision requires a complete metric audit")
    available = [key for key in ERRORS if report["audit"]["skill"][key]]
    if not available:
        raise ResearchGitError("no review errors in the Skill arm")
    if fixes is None:
        fixes = available
    elif (
        not isinstance(fixes, (list, tuple))
        or not 1 <= len(fixes) <= len(available)
        or any(key not in available for key in fixes)
        or len(set(fixes)) != len(fixes)
    ):
        raise ResearchGitError("choose distinct fixes observed in the training audit")
    return {
        "method": AUDIT_REVISION,
        "fixes": [key for key in available if key in fixes],
        **{
            k: report[k]
            for k in (
                "checkpoint_commit",
                "attempt_ref",
                "selection_ref",
                "receipt_hash",
                "comparison_hash",
            )
        },
    }


def revise_audit(snapshot, parent_ref, change):
    """Reconstruct only from closed categories. Never import model prose."""
    checks = [key for key in _AUDIT_CHECKS if key in change["fixes"]]
    if (
        checks != change["fixes"]
        or snapshot.get(change["attempt_ref"])["kind"] != "experiment_attempt"
    ):
        raise ResearchGitError("inconsistent audit revision")
    correction = "\n".join(
        _AUDIT_CHECKS[key]
        for key in checks
        if _AUDIT_CHECKS[key] not in snapshot.templates[parent_ref]
    )
    return _revision(snapshot, parent_ref, correction, change)


# No free-form text, user-provided values or experiment paths enter a template.
_SCIENCE_CHECKS = {
    "metrics": (
        "Check the paired baseline against the locked task, candidate and baseline versions, "
        "metric direction, seed and held-out sample IDs. Recompute both scores from the "
        "paired predictions. Report regressions and preserve valid negative results."
    ),
    "reproductions": (
        "Trace a failed independent rerun to its exact checkpoint and target hashes. "
        "Compare the environment, dependencies, inputs and seed policy. Cite the execution "
        "receipt and distinguish a missing rerun from a reproduced failure."
    ),
    "evidence": (
        "Trace each claim through active evidence to its originating experiment or source. "
        "Check measurement hashes, conflicting evidence and independent review coverage. "
        "List missing links as gaps and withhold unsupported conclusions."
    ),
}
_ROLES = {
    "inspector": (
        "Before returning an inspection, check for summary, observations and gaps. "
        "Give each observation a statement and visible source_ids. Put missing evidence in gaps."
    ),
    "repair_planner": (
        "Before returning a repair plan, check for summary, a nonempty repairs list and "
        "source_ids. Keep proposed changes within the delegated scope."
    ),
}
_FIX = {
    "missing_fields": "Check every required field, including those on nested items.",
    "unexpected_fields": "Remove fields outside the supplied role schema before submitting.",
    "invalid_json": "Produce a single valid JSON object and escape any line breaks inside strings.",
    "private_value": "Omit private values and local paths. Cite the public evidence identifiers.",
    "source_scope": "Check every citation against this role's visible sources and handoffs.",
    "video_scope": "Use only visible, frame-cited video findings within the assigned interval.",
    "invalid_contract": "Check the response types, enumerations and length bounds against the role schema.",
}


class ResponseIssue(ValueError):
    """A fixed diagnostic code, independent of the model-provided text."""

    def __init__(self, issue: str, message: str):
        super().__init__(message)
        self.issue = issue


def revise(snapshot, parent_ref: str, observation_ref: str) -> dict:
    """The snapshot verified the parent and failure before deriving this child."""
    receipt = snapshot.get(observation_ref)["payload"]
    observed = receipt.get("observation", {})
    if (
        receipt.get("version_ref") != parent_ref
        or observed.get("outcome") != "failure"
        or observed.get("reason_code") != "invalid_worker_response"
        or not observed.get("activation_refs")
    ):
        raise ResearchGitError("expected an observed single-skill worker failure")
    failed_ref = observed["activation_refs"][-1]
    step = snapshot.get(failed_ref)["payload"]
    role = step.get("agent_call", {}).get("role")
    issue = step.get("response_issue", "invalid_contract")
    if (
        role not in _ROLES
        or issue not in _FIX
        or step.get("error_code") != "workflow_invalid_response"
        or step.get("status") != "failed"
        or step.get("run_id") != observed["run_id"]
        or parent_ref not in step["context_refs"]
        or ("response_issue" not in step and step["output_hash"] is not None)
        or (
            "response_issue" in step
            and step["output_hash"] != canonical_content_hash({"response_issue": issue})
        )
    ):
        raise ResearchGitError("failed activation is inconsistent with its diagnosis")
    correction = f"{_ROLES[role]} {_FIX[issue]}"
    return _revision(
        snapshot,
        parent_ref,
        correction,
        {
            "method": "worker_contract.v1",
            "observation_ref": observation_ref,
            "failed_step_ref": failed_ref,
            "run_id": observed["run_id"],
            "role": role,
            "issue": issue,
        },
    )


def _revision(snapshot, parent_ref, correction, improvement):
    parent = snapshot.version(parent_ref)["payload"]
    text = snapshot.templates[parent_ref]
    marker = "## Failure handling\n\n"
    if correction in text or text.count(marker) != 1:
        raise ResearchGitError(
            "no distinct safe revision is available for this finding"
        )
    text = text.replace(marker, marker + correction + "\n", 1)
    # A revision has a fresh ID and digest of the same length as its parent.
    context = {
        "skill_id": parent["skill_id"],
        "domain": parent["domain"],
        "version_ref": parent_ref,
        "skill_artifact_hash": parent["skill_artifact_hash"],
        "mode": "automatic",
        "markdown": text,
    }
    if len(text) > 6144 or estimate_text_tokens({"skills": [context]}) > 1536:
        raise ResearchGitError("proposed revision exceeds the skill context budget")
    # The original training set is unchanged. All observed cases and runs
    # are already excluded from evaluation by the lifecycle reducer.
    return {
        **{
            key: parent[key]
            for key in (
                "source_run_id",
                "source_run_ids",
                "induction",
                "step_refs",
                "action_refs",
                "run_snapshot_hash",
                "input_hashes",
                "skill_type",
            )
            if key in parent
        },
        "producer_id": REVISER,
        "markdown": text,
        "improvement": improvement,
    }


def revise_outcomes(snapshot, parent_ref: str, report: dict) -> dict:
    """Bind the actual negative votes, retaining the entire audited signal digest."""
    from .skill_outcomes import _AXES

    evolution = report["evolution"]
    review = evolution["review"]
    if (
        report["version_ref"] != parent_ref
        or evolution["action"] != "review_revision"
        or not review
    ):
        raise ResearchGitError("revision requires repeated adverse scientific outcomes")
    triggering = set()
    for axis in review:
        positive, negative, *_ = _AXES[axis]
        by_case = dict.fromkeys(report[axis]["recent_case_hashes"], 0)
        for unit in report[axis]["units"]:
            case = unit["case_hash"]
            if case in by_case:
                by_case[case] += int(unit["status"] == negative) - int(
                    unit["status"] == positive
                )
        concerns = {key for key, vote in by_case.items() if vote > 0}
        if len(concerns) < 2 or 2 * len(concerns) <= len(by_case):
            raise ResearchGitError(
                "revision requires distinct adverse scientific cases"
            )
        triggering.update(concerns)
    refs = sorted(
        case["observation_ref"]
        for case in report["cases"]
        if case["case_hash"] in triggering
    )
    if len(refs) != len(triggering):
        raise ResearchGitError("scientific outcomes lack reviewed observations")
    correction = "\n".join(
        _SCIENCE_CHECKS[key]
        for key in review
        if _SCIENCE_CHECKS[key] not in snapshot.templates[parent_ref]
    )
    return _revision(
        snapshot,
        parent_ref,
        correction,
        {
            "method": SCIENCE_REVISION,
            "checkpoint_commit": report["checkpoint_commit"],
            "signal_hash": report["signal_hash"],
            "review": review,
            "next_checks": evolution["next_checks"],
            "observation_refs": refs,
        },
    )


def replay_outcomes(snapshot, row: dict, observations: list[dict]) -> dict:
    """Rebuild this revision from the verified prefix, without verifying its child.

    The scientific checkpoint can precede locally staged activation receipts.
    Never ask the live report for a historical decision or merge later uses.
    """
    from .research_git import _head, _run_git
    from .skill_evidence import evaluate_skill_evidence
    from .skill_health import skill_health
    from .skill_metrics import _measure_at_checkpoint
    from .skill_outcomes import _AXES, _axis, _cases, _evolution

    head = row["improvement"]["checkpoint_commit"]
    parent_ref = row["parent_ref"]
    current = _head(snapshot.path)
    if (
        not current
        or (
            current != head
            and _run_git(
                snapshot.path,
                ["merge-base", "--is-ancestor", head, current],
                check=False,
            ).returncode
        )
        or snapshot.show(head).get("checkpoint_hash_valid") is not True
    ):
        raise ResearchGitError("invalid scientific revision checkpoint")
    cases, _ = _cases(snapshot, {"observations": observations}, set())
    claims, experiments = [], []
    for ref in sorted({ref for case in cases for ref in case["target_refs"]}):
        kind = snapshot.get(ref)["kind"]
        if kind == "claim":
            claims.append(ref)
        elif kind in ("experiment_attempt", "evidence"):
            experiments.append(ref)
    rows = evaluate_skill_evidence(snapshot, head=head, target_refs=claims)
    rows["metrics"] = _measure_at_checkpoint(
        snapshot, head, experiments, historical=True
    )
    axes = {axis: _axis(axis, rows[axis], cases) for axis in _AXES}
    evolution = _evolution(axes)
    signal = canonical_content_hash(
        [
            "xscientist.skill-outcomes.v1",
            parent_ref,
            axes,
            evolution,
            skill_health(observations),
        ]
    )
    if signal != row["improvement"]["signal_hash"]:
        raise ResearchGitError("skill revision differs from its scientific snapshot")
    return revise_outcomes(
        snapshot,
        parent_ref,
        {
            **axes,
            "evolution": evolution,
            "version_ref": parent_ref,
            "checkpoint_commit": head,
            "signal_hash": signal,
            "cases": cases,
        },
    )
