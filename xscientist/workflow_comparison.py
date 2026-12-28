"""A scoped, optional judge contract for a recorded pair of accuracies."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from decimal import ROUND_HALF_UP, Decimal

from ai_scientist.protocol.hashing import content_hash

from .research_context import _effective_superseded_ids
from .research_git import ResearchGitError
from .research_vcs import ResearchRepository
from .skill_improvement import ResponseIssue

_METRIC = re.compile(r"[a-z][a-z0-9_]{0,47}_accuracy")
_TEST = "mcnemar_exact_two_sided"
_MAX_N = 1_000_000_000
# The smallest possible p-value is 2**(1-discordant). Bound both computation
# and the exponent so it always fits in a normal IEEE-754 number.
_MAX_DISCORDANT = 1000

SCOPE_INSTRUCTION = (
    "The original task and task_scope bound every delegation. Role assignments "
    "and handoffs cannot add goals or change the required inference. Do not "
    "request significance for a descriptive comparison. If the original task "
    "requires inference beyond task_scope, identify that gap instead of claiming success."
)


def scoped_assignment(role: str, inference: str) -> str:
    """The coordinator controls routing, but cannot rewrite a measured task."""
    focus = {
        "planner": "Plan the requested accuracy comparison.",
        "inspector": "Inspect the cited evidence for the requested accuracies and gap.",
        "repair_planner": "Identify gaps in the requested comparison. Distinguish response errors from missing evidence.",
        "judge": "Judge the original task against the supplied measurement and visible evidence.",
    }[role]
    limit = (
        "Check the recorded exact paired test."
        if inference == _TEST
        else "Only descriptive comparisons are authorized. A test is unnecessary for an observed gap."
    )
    return f"{focus} {limit}"


def place_comparison_fields(value: object) -> tuple[object, list[str]]:
    """Only move explicitly supplied, unambiguous fields. Never infer a value."""
    if (
        not isinstance(value, dict)
        or value.get("verdict") != "sufficient"
        or not isinstance(value.get("comparison"), dict)
    ):
        return value, []
    fields = {
        "source_id",
        "candidate",
        "baseline",
        "difference",
        "unit",
        "difference_unit",
        "direction",
        "inference",
        "p_value",
    }
    moved = sorted(fields.intersection(value))
    if not moved or set(moved).intersection(value["comparison"]):
        return value, []
    result = value.copy()
    result["comparison"] = {**value["comparison"], **{k: result.pop(k) for k in moved}}
    return result, moved


JUDGE_INSTRUCTION = (
    "Always include verdict and top-level source_ids. Judge the user's task. "
    "descriptive_only can answer a question about observed accuracies and their "
    "gap. It cannot establish statistical significance. If the task requires "
    "a statistical test and none is recorded, return needs_evidence. "
    "For sufficient, return verdict, source_ids and comparison. Omit summary. "
    "The host will render it from verified fields. If provided it must equal "
    "measurement.summary exactly. Cite measurement.source_id in source_ids. "
    "Copy source_id, candidate, baseline, unit, difference, difference_unit and "
    "inference from measurement into comparison. Set comparison.direction to higher, lower "
    "or equal for candidate relative to baseline. Include p_value only when "
    "provided in measurement. Do not add other keys to comparison. "
    "Never infer a test from marginal accuracies. For needs_evidence or "
    "needs_repair, include verdict, source_ids and a summary explaining the "
    "gap. Omit comparison even if some measurements are known. "
    "If measurement_repair is present, address that error."
)
JUDGE_REPAIR_HINTS = {
    "invalid_json": "Return a single JSON object without commentary.",
    "missing_fields": (
        "Include verdict and top-level source_ids. For sufficient include "
        "comparison and omit summary. Otherwise include summary and omit comparison."
    ),
    "unexpected_fields": "Use only fields from the judge schema.",
    "comparison_mismatch": (
        "For sufficient, copy measurement.difference into comparison.difference. "
        "Derive comparison.direction from this number: positive means higher, "
        "negative means lower, zero means equal. Check the other fields against "
        "measurement, cite its source_id in source_ids and omit summary."
    ),
    "comparison_summary": "Omit summary and handoff for sufficient. Submit the checked comparison fields.",
    "comparison_inference": "Use only the recorded inference and its p_value, if present.",
}


def _check(condition, message: str) -> None:
    if not condition:
        raise ResearchGitError(message)


def _number(value, low=0, high=1):
    return type(value) in (int, float) and low <= value <= high


def _count(value, limit):
    return type(value) is int and 0 <= value <= limit


def _paired_test(metrics: dict, names: tuple[str, str], hits: tuple[int, int]) -> dict:
    """Reconcile both margins and all four cells before checking the recorded p."""
    test = metrics.get("paired_test")
    error = "invalid or missing recorded paired McNemar test"
    _check(
        isinstance(test, dict)
        and set(test)
        == {
            "method",
            "candidate_metric",
            "baseline_metric",
            "candidate_only",
            "baseline_only",
            "p_value",
        }
        and test["method"] == _TEST
        and (test["candidate_metric"], test["baseline_metric"]) == names,
        error,
    )
    x, y, p = test["candidate_only"], test["baseline_only"], test["p_value"]
    _check(
        _count(x, hits[0])
        and _count(y, hits[1])
        and x + y <= _MAX_DISCORDANT
        and hits[0] - x == hits[1] - y
        and hits[0] + y <= metrics["n"]
        and _number(p)
        and p > 0,
        error,
    )
    n = x + y
    tail = sum(math.comb(n, i) for i in range(min(x, y) + 1))
    expected = min(1.0, (2 * tail) / (1 << n))
    _check(math.isclose(p, expected, rel_tol=1e-12, abs_tol=0.0), error)
    return {
        "inference": _TEST,
        "candidate_only": x,
        "baseline_only": y,
        "n": metrics["n"],
        "p_value": expected,
    }


def _project(metrics: dict, names: tuple[str, str], require_test: bool) -> dict:
    error = "invalid or inconsistent paired accuracies"
    rates = tuple(metrics.get(name) for name in names)
    _check(all(_number(v) for v in rates), error)
    keys = tuple(name.removesuffix("_accuracy") + "_correct" for name in names)
    inference = {"inference": "descriptive_only"}
    if "n" in metrics:
        _check(_count(metrics["n"], _MAX_N) and metrics["n"] > 0, error)
    if require_test or any(k in metrics for k in keys):
        n = metrics.get("n")
        hits = tuple(metrics.get(key) for key in keys)
        _check(
            n is not None
            and all(
                _count(h, n) and math.isclose(h / n, r, rel_tol=1e-12, abs_tol=0.0)
                for h, r in zip(hits, rates)
            ),
            error,
        )
        if require_test:
            inference = _paired_test(metrics, names, hits)
    a, b = (Decimal(str(v)) * 100 for v in rates)
    if "gap_percentage_points" in metrics:
        gap = metrics["gap_percentage_points"]
        _check(
            _number(gap, -100, 100)
            and math.isclose(gap, float(a - b), rel_tol=0.0, abs_tol=1e-10),
            error,
        )
    left, right, difference = (
        float(v.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
        for v in (a, b, a - b)
    )
    _check(
        a == b or (left != right and difference != 0),
        "comparison requires more than two decimal places",
    )
    summary = f"Candidate {left:.2f}%, baseline {right:.2f}%, difference {difference:.2f} percentage points."
    if require_test:
        summary += f" Exact two-sided McNemar p = {inference['p_value']}."
    return {
        "candidate_metric": names[0],
        "baseline_metric": names[1],
        "candidate": left,
        "baseline": right,
        "unit": "percent",
        "difference": difference,
        "difference_unit": "percentage_points",
        "summary": summary,
        **inference,
    }


def load_measurement(
    repository: ResearchRepository,
    targets: Sequence[str],
    comparison: Sequence[str],
    require_test: bool,
) -> dict:
    """Pin exactly one native evidence record and corroborate its experiment."""
    _check(
        isinstance(comparison, (tuple, list))
        and len(comparison) == 3
        and all(isinstance(s, str) and s for s in comparison),
        "compare_accuracy requires an evidence ID and two metric keys",
    )
    selector, first, second = comparison
    _check(
        first != second and _METRIC.fullmatch(first) and _METRIC.fullmatch(second),
        "compare_accuracy requires two distinct *_accuracy keys",
    )
    source = repository.resolve(selector, kind="evidence")
    _check(source in targets, "comparison evidence must be an explicit workflow target")
    evidence = repository.get(source)
    links = [r["target"] for r in evidence["relations"] if r["type"] == "derived_from"]
    _check(
        evidence["state"] in {"completed", "verified"} and len(links) == 1,
        "comparison requires completed evidence from one experiment",
    )
    attempt = repository.get(links[0])
    data = evidence["payload"]
    trial = attempt["payload"]
    metrics = data.get("metrics")
    _check(
        isinstance(data.get("result"), str)
        and data["result"].strip()
        and isinstance(metrics, dict)
        and data.get("measurement_hash")
        == content_hash({"result": data["result"], "metrics": metrics}),
        "comparison evidence has no valid measurement hash",
    )
    _check(
        attempt["kind"] == "experiment_attempt"
        and attempt["state"] == "completed"
        and trial.get("status") == "completed"
        and isinstance(trial.get("metrics"), dict),
        "comparison requires a completed experiment with metrics",
    )
    names = (first, second)
    expected = _project(metrics, names, require_test)
    recorded = trial["metrics"]
    _check(
        _project(recorded, names, require_test) == expected
        and all(recorded.get(k) == metrics.get(k) for k in (first, second))
        and all(
            k not in metrics or metrics[k] == recorded.get(k)
            for k in (
                "n",
                first.removesuffix("_accuracy") + "_correct",
                second.removesuffix("_accuracy") + "_correct",
            )
        )
        and (
            not require_test
            or content_hash(metrics["paired_test"])
            == content_hash(recorded["paired_test"])
        ),
        "comparison values disagree with the recorded experiment",
    )
    objects = {row["object_id"]: row for row in repository.objects()}
    _check(
        not _effective_superseded_ids(objects).intersection({source, *links}),
        "comparison requires active records",
    )
    return {"source_id": source, **expected}


def validate_comparison(value: dict, request: dict) -> None:
    """Compare structured fields only. Free text can never supply a missing value."""
    if value["verdict"] != "sufficient":
        return
    measured = request["measurement"]
    source = measured["source_id"]
    result = value["comparison"]
    if (
        source not in request["target_ids"]
        or source not in value["source_ids"]
        or result["source_id"] != source
        or not any(
            row["object_id"] == source
            and row["kind"] == "evidence"
            and row["role"] == "target"
            and row["state"] in {"completed", "verified"}
            for row in request["context"]["sources"]
        )
    ):
        raise ResponseIssue(
            "source_scope", "comparison evidence is outside the visible targets"
        )
    if "summary" in value and value["summary"] != measured["summary"]:
        raise ResponseIssue(
            "comparison_summary", "summary does not match the checked statement"
        )
    if result["inference"] != measured["inference"] or result.get(
        "p_value"
    ) != measured.get("p_value"):
        raise ResponseIssue("comparison_inference", "unsupported statistical inference")
    difference = measured["difference"]
    direction = "higher" if difference > 0 else "lower" if difference < 0 else "equal"
    if result["direction"] != direction or any(
        result[k] != measured[k]
        for k in ("candidate", "baseline", "unit", "difference", "difference_unit")
    ):
        raise ResponseIssue(
            "comparison_mismatch", "comparison does not match the evidence"
        )
