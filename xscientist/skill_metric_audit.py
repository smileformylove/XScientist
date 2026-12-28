"""Controlled, blinded review of conclusions drawn from verified comparisons."""

from __future__ import annotations

from collections import Counter
from decimal import Decimal, localcontext

from .research_git import ResearchGitError
from .skill_metrics import _score

PROTOCOL = "xscientist.skill-metric-audit.v1"
HOLDOUT_PROTOCOL = "xscientist.skill-audit-holdout.v1"
ERRORS = ("false_alarms", "missed_defects", "wrong_field")
PROMPT = (
    "Audit a draft research result against the evidence for the same subset. "
    "Only the evidence and direction are authoritative. Check every draft field "
    "independently against them. Improvement is candidate minus baseline for "
    "higher_is_better, baseline minus candidate for lower_is_better. "
    "Use the displayed numbers, no relative change. A positive improvement "
    "means improved, zero unchanged, negative regressed. There is at most one "
    "incorrect field. Use the Skill if supplied as optional review advice only. "
    'Do not run tools. Return only {"issue":"none"} if all four fields agree. '
    'Otherwise set "issue" to the one incorrect field name: "candidate", '
    '"baseline", "improvement" or "conclusion".'
)
_FIELDS = ("candidate", "baseline", "improvement", "conclusion")
_MIN_GROUP = 8


def _check(valid):
    if not valid:
        raise ResearchGitError("invalid metric audit assignment or verdict")


def allocate(blocks, rng):
    """Keep half the drafts intact. Spread defects across the four fields."""
    fields = list(_FIELDS)
    rng.shuffle(fields)
    issues = [fields[i % len(fields)] for i in range(blocks // 2)]
    issues.extend(["none"] * (blocks - len(issues)))
    rng.shuffle(issues)
    return issues


def validate_assignment(issues, n, blocks):
    if n < blocks * _MIN_GROUP:
        raise ResearchGitError("metric audit needs at least eight samples per block")
    _check(isinstance(issues, list) and len(issues) == blocks)
    _check(all(issue in (*_FIELDS, "none") for issue in issues))
    counts = Counter(issues)
    faults = [counts[key] for key in _FIELDS]
    _check(sum(faults) == blocks // 2 and max(faults) - min(faults) <= 1)


def _display(number):
    return format(number, "f") if number else "0"


def audit_input(source, indices, issue):
    """Construct a temporary draft. Neither records nor predictions are edited."""
    metric = source.pins["metric"]
    direction = source.pins["direction"]
    labels = [source.labels[i] for i in indices]
    # Derive the reference from the same decimal scores the reviewer sees.
    # Never rely on hidden precision or interpret a tie as a regression.
    scores = {
        role: Decimal(
            format(_score(labels, [values[i] for i in indices], metric), ".8g")
        )
        for role, values in source.predictions.items()
    }
    with localcontext() as ctx:
        ctx.prec = (
            660  # Exact subtraction even for widely separated floating-point exponents.
        )
        gain = scores["candidate"] - scores["baseline"]
        if direction == "lower_is_better":
            gain = -gain
        scores["improvement"] = gain
        conclusion = (
            "improved" if gain > 0 else "regressed" if gain < 0 else "unchanged"
        )
        evidence = {name: _display(scores[name]) for name in ("candidate", "baseline")}
        if issue == "conclusion":
            conclusion = "regressed" if gain > 0 else "improved"
        elif issue != "none":
            other = {"candidate": "baseline", "baseline": "candidate"}.get(issue)
            # Use the comparator, reverse the sign or perturb an exact tie.
            original = scores[issue]
            replacement = scores[other] if other else -gain
            if replacement == original:
                replacement = original / 2 if original else Decimal("0.01")
            _check(replacement != original)
            scores[issue] = replacement
    return {
        "metric": metric,
        "direction": direction,
        "samples": len(indices),
        "evidence": evidence,
        "draft": {
            **{k: _display(v) for k, v in scores.items()},
            "conclusion": conclusion,
        },
    }


def verdict(response):
    _check(isinstance(response, dict) and set(response) == {"issue"})
    _check(response["issue"] in (*_FIELDS, "none"))
    return {"issue": response["issue"]}


def diagnostics(expected, observed):
    """Separate finding an error from locating the right field."""
    n = len(expected)
    counts = Counter(expected)
    paired = list(zip(expected, observed, strict=True))
    false_alarms = sum(e == "none" and o != "none" for e, o in paired)
    missed = sum(e != "none" and o == "none" for e, o in paired)
    wrong = sum(e != o and e != "none" and o != "none" for e, o in paired)
    defective = n - counts["none"]
    exact = n - false_alarms - missed - wrong
    return {
        "exact": exact,
        "exact_rate": exact / n,
        "correctly_localized": defective - missed - wrong,
        "missed_defects": missed,
        "wrong_field": wrong,
        "false_alarms": false_alarms,
        "detection_recall": (defective - missed) / defective,
        "clean_acceptance_rate": 1 - false_alarms / counts["none"],
        "field_errors": {
            key: sum(e == key and e != o for e, o in paired)
            for key in _FIELDS
            if counts[key]
        },
    }
