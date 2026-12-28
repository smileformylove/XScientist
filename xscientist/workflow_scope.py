"""Check explicit specialist assertions against a single host-pinned comparison."""

from __future__ import annotations

import re
from decimal import Decimal

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest

CLAIM_ROLES = ("planner", "inspector", "repair_planner")
CLAIM_INSTRUCTION = (
    "If stating a measured fact, include accuracy_claim with task_scope.source_id "
    "and only the fields you can substantiate. Use percentages, a signed gap in "
    "percentage points, and direction for candidate relative to baseline. "
    "Omit accuracy_claim for proposals or questions. For descriptive_only, omit "
    "p_value entirely. Do not use a placeholder or request a test in the handoff."
)
CONFLICT_INSTRUCTION = (
    "If scope_conflicts appears, the host withheld unsupported specialist claims. "
    "Seek an independent judge or wait. Never cite the withheld steps as evidence."
)


def comparison_scope(repository, task, targets, measurement):
    source = measurement["source_id"]
    return {
        "task_hash": digest(task),
        "target_ids_hash": digest(targets),
        "source_content_hash": repository.get(source)["content_hash"],
        "measurement_hash": digest(measurement),
        **{
            k: measurement[k]
            for k in ("source_id", "candidate_metric", "baseline_metric", "inference")
        },
    }


# Whole assertions only. A question, caveat, plan or negation does not match.
_NUMBER = r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)"
_PAIR = re.compile(
    rf"Candidate ({_NUMBER})%, baseline ({_NUMBER})%, difference ({_NUMBER}) percentage points",
    re.I,
)
_PERCENT = re.compile(
    rf"(?:the )?(candidate|baseline)(?: accuracy)?(?: is| was|:| =)? ({_NUMBER})\s*%",
    re.I,
)
_GAP = re.compile(
    rf"(?:the )?(?:difference|gap)(?: is| was|:| =)? ({_NUMBER}) percentage points",
    re.I,
)
_DIRECTION = re.compile(
    r"(?:the )?(candidate|baseline)(?: accuracy)? (?:is|was) (higher than|lower than|equal to) (?:the )?(candidate|baseline)(?: accuracy)?",
    re.I,
)
_P_VALUE = re.compile(
    rf"(?:p|p_value|p-value)\s*=\s*({_NUMBER}(?:[eE][+-]?\d{{1,4}})?)", re.I
)
_INFERENCE = re.compile(
    r"inference\s*[:=]\s*(descriptive_only|mcnemar_exact_two_sided)", re.I
)


def _assertions(text):
    text = " ".join(text.split()).removesuffix(".")
    if match := _PAIR.fullmatch(text):
        yield from zip(
            ("candidate", "baseline", "difference"), map(Decimal, match.groups())
        )
    elif match := _PERCENT.fullmatch(text):
        yield match[1].lower(), Decimal(match[2])
    elif match := _GAP.fullmatch(text):
        yield "difference", Decimal(match[1])
    elif match := _DIRECTION.fullmatch(text):
        subject, relation, other = (part.lower() for part in match.groups())
        if subject != other:
            direction = relation.split()[0]
            if subject == "baseline":
                direction = {"higher": "lower", "lower": "higher", "equal": "equal"}[
                    direction
                ]
            yield "direction", direction
    elif match := _P_VALUE.fullmatch(text):
        yield "p_value", Decimal(match[1])
    elif match := _INFERENCE.fullmatch(text):
        yield "inference", match[1].lower()


def _facts(output, source):
    claim = output.get("accuracy_claim", {})
    for key, value in claim.items():
        if key != "source_id":
            yield key, value
    # An assertion with mixed or missing provenance cannot be assigned to this source.
    observations = output.get("observations", [])
    for observation in observations:
        if observation["source_ids"] == [source]:
            yield from _assertions(observation["statement"])
    if (
        output.get("source_ids") == [source]
        or claim.get("source_id") == source
        or (observations and all(o["source_ids"] == [source] for o in observations))
    ):
        yield from _assertions(output["summary"])


def check_scope(role, scope, measurement, output, pending):
    """Record only field names in the step, never the disputed text."""
    if role not in CLAIM_ROLES and not (
        role == "judge" and output["verdict"] == "sufficient"
    ):
        return None
    delta = measurement["difference"]
    expected = {
        **measurement,
        "direction": "higher" if delta > 0 else "lower" if delta < 0 else "equal",
    }
    verified = role == "judge"
    if verified:
        # The caller already validated comparison, citations and live measurement.
        facts = (
            (k, v)
            for k, v in output["comparison"].items()
            if k not in {"source_id", "unit", "difference_unit"}
        )
    else:
        facts = _facts(output, scope["source_id"])
    checked, conflicts = set(), set()
    for key, actual in facts:
        checked.add(key)
        wanted = expected.get(key)
        if isinstance(actual, Decimal) and wanted is not None:
            wanted = Decimal(str(wanted))
        if wanted != actual:
            conflicts.add(key)
    if verified:
        decision = "verified"
    elif conflicts:
        decision = "quarantined"
    else:
        decision = "consistent" if checked else "unassessed"
    return {
        "scope_hash": digest(scope),
        "source_id": scope["source_id"],
        "decision": decision,
        "checked_fields": sorted(checked),
        "conflict_fields": sorted(conflicts),
        "resolved_step_refs": [row["step_ref"] for row in pending] if verified else [],
    }
