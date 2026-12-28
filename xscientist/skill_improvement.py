"""Derive bounded, non-executable revisions from verified worker failures."""

from __future__ import annotations

from ai_scientist.protocol.canonical_json import canonical_content_hash
from ai_scientist.utils.semantic_memory import estimate_text_tokens

from .research_git import ResearchGitError

REVISER = "agent:skill-reviser"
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
    parent = snapshot.version(parent_ref)["payload"]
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
    text = snapshot.templates[parent_ref]
    correction = f"{_ROLES[role]} {_FIX[issue]}"
    marker = "## Failure handling\n\n"
    if correction in text or text.count(marker) != 1:
        raise ResearchGitError(
            "no distinct safe revision is available for this failure"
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
    # The reviewed training set and type remain unchanged. The failing case
    # is separately bound as an observation and excluded from evaluations.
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
        "improvement": {
            "method": "worker_contract.v1",
            "observation_ref": observation_ref,
            "failed_step_ref": failed_ref,
            "run_id": observed["run_id"],
            "role": role,
            "issue": issue,
        },
    }
