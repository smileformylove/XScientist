"""Paired evaluation of a frozen learning trajectory on unseen sources.

Commit every checkpoint together before opening any holdout scores. Keep the
returned protocol hash separately. The hash detects edits, but cannot prove
chronology, dataset identity, split independence or the cost of running a method.
The unit of comparison is one source, never a method, seed or checkpoint.
"""

from __future__ import annotations

import math
import re
from copy import deepcopy

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest

from .research_git import ResearchGitError

_PROTOCOL = "xscientist.research-transfer-protocol.v1"
_POLICY = {
    "aggregate": "mean_of_source_means",
    "contrast": "conditional_vs_none_and_global",
    "metrics": ["accuracy", "replication_accuracy"],
    "delta_decimals": 12,
    "test": "exact_two_sided_sign_excluding_ties",
    "decision_step": "final",
    "rollback": "negative_macro_vs_either_or_negative_modality_vs_none",
    "review": "positive_loo_vs_both_and_all_modalities_positive_without_losses_vs_none",
    "max_sign_p": 0.05,
    "min_modalities": 2,
}
_ARMS = ("none", "global", "conditional")
_METRICS = tuple(_POLICY["metrics"])
_HASH = re.compile(r"sha256:[0-9a-f]{64}")
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/+-]{0,95}")


def _valid(value, pattern):
    return type(value) is str and pattern.fullmatch(value) is not None


def _fields(row, *keys):
    if type(row) is not dict or set(row) != set(keys):
        raise ResearchGitError(f"expected exactly the fields {', '.join(keys)}")


def _distinct(items, pattern):
    return (
        type(items) is list
        and all(_valid(item, pattern) for item in items)
        and len(items) == len(set(items))
    )


def _cohort(tasks, budget, cold_start):
    if type(tasks) is not list or not tasks:
        raise ResearchGitError("expected a nonempty holdout list")
    cohort = {}
    for task in tasks:
        _fields(task, "source_hash", "modality", "choices")
        source, choices = task["source_hash"], task["choices"]
        if (
            not _valid(source, _HASH)
            or source in cohort
            or not _valid(task["modality"], _NAME)
        ):
            raise ResearchGitError("invalid or duplicate holdout source or modality")
        _fields(choices, *_ARMS)
        for picks in choices.values():
            if not _distinct(picks, _NAME) or len(picks) != budget:
                raise ResearchGitError(
                    "each arm must use its budget on distinct methods"
                )
            if cold_start and picks != choices["none"]:
                raise ResearchGitError("all arms must agree before learning")
        cohort[source] = (task["modality"], choices["none"])
    return cohort


def lock_transfer_protocol(checkpoints, *, budget=1):
    """Validate and freeze a JSON plan. Supply steps 0..N with cumulative
    learning_sources (ordered hashes) and tasks (source_hash, modality, choices).
    Each task's choices map none/global/conditional to equal-length method lists.
    """
    if type(budget) is not int or budget < 1:
        raise ResearchGitError("budget must be a positive integer")
    if type(checkpoints) is not list or len(checkpoints) < 2:
        raise ResearchGitError(
            "expected a cold start and at least one learning checkpoint"
        )
    previous = []
    for step, checkpoint in enumerate(checkpoints):
        _fields(checkpoint, "step", "learning_sources", "tasks")
        if type(checkpoint["step"]) is not int or checkpoint["step"] != step:
            raise ResearchGitError("expected consecutive steps from zero")
        history = checkpoint["learning_sources"]
        if (
            not _distinct(history, _HASH)
            or (step == 0 and history)
            or (step > 0 and len(history) <= len(previous))
            or history[: len(previous)] != previous
        ):
            raise ResearchGitError(
                "expected distinct cumulative learning sources from empty"
            )
        cohort = _cohort(checkpoint["tasks"], budget, step == 0)
        if step == 0:
            reference = cohort
        elif cohort != reference:
            raise ResearchGitError(
                "holdouts, modalities and no-memory choices must be fixed"
            )
        if not cohort.keys().isdisjoint(history):
            raise ResearchGitError("holdout source used for learning")
        previous = history
    plan = {
        "protocol_kind": _PROTOCOL,
        "budget": budget,
        "policy": deepcopy(_POLICY),
        "checkpoints": deepcopy(checkpoints),
    }
    return {**plan, "protocol_hash": digest(plan)}


def _verified_scores(checkpoints, scores):
    required = {
        (task["source_hash"], method)
        for checkpoint in checkpoints
        for task in checkpoint["tasks"]
        for choices in task["choices"].values()
        for method in choices
    }
    if type(scores) is not list or len(scores) != len(required):
        raise ResearchGitError("expected one score per selected source and method")
    index = {}
    for score in scores:
        _fields(score, "source_hash", "method", *_METRICS)
        if (
            not _valid(score["source_hash"], _HASH)
            or not _valid(score["method"], _NAME)
            or any(
                type(score[k]) not in (int, float) or not 0 <= score[k] <= 1
                for k in _METRICS
            )
        ):
            raise ResearchGitError("invalid score, expected accuracies in [0, 1]")
        key = score["source_hash"], score["method"]
        if key not in required or key in index:
            raise ResearchGitError("unexpected or duplicate source and method")
        index[key] = score.copy()
    return index


def _sign_p(wins, losses):
    # Exact two-sided binomial test on non-ties. Sum one tail by recurrence.
    n = wins + losses
    tail = term = 1
    for k in range(1, min(wins, losses) + 1):
        term = term * (n - k + 1) // k
        tail += term
    return min(1.0, (2 * tail) / (1 << n))


def _paired(rows, control, metric):
    # Use integer units so exactly offsetting changes cannot trigger rollback.
    scale = 10 ** _POLICY["delta_decimals"]
    deltas = {
        source: round((arms["conditional"][metric] - arms[control][metric]) * scale)
        for source, arms in rows.items()
    }
    values = deltas.values()
    wins = sum(d > 0 for d in values)
    losses = sum(d < 0 for d in values)
    total, n = sum(values), len(deltas)
    worst = min(deltas, key=deltas.get)
    return {
        "macro_delta": total / (n * scale),
        "wins": wins,
        "ties": n - wins - losses,
        "losses": losses,
        "sign_p": _sign_p(wins, losses),
        "worst_source_hash": worst,
        "worst_delta": deltas[worst] / scale,
        "loo_min": (total - max(values)) / ((n - 1) * scale) if n > 1 else None,
        "loo_max": (total - min(values)) / ((n - 1) * scale) if n > 1 else None,
    }


def _summary(rows):
    return {
        "sources": len(rows),
        "means": {
            arm: {
                k: math.fsum(row[arm][k] for row in rows.values()) / len(rows)
                for k in _METRICS
            }
            for arm in _ARMS
        },
        **{
            f"vs_{control}": {k: _paired(rows, control, k) for k in _METRICS}
            for control in ("none", "global")
        },
    }


def _checkpoint(checkpoint, scores):
    rows, groups = {}, {}
    for task in checkpoint["tasks"]:
        source = task["source_hash"]
        rows[source] = {
            arm: {
                k: math.fsum(scores[source, m][k] for m in picks) / len(picks)
                for k in _METRICS
            }
            for arm, picks in task["choices"].items()
        }
        groups.setdefault(task["modality"], {})[source] = rows[source]
    return {
        "step": checkpoint["step"],
        "learning_sources": len(checkpoint["learning_sources"]),
        **_summary(rows),
        "by_modality": {name: _summary(group) for name, group in groups.items()},
    }


def _recommend(final):
    # Only the predeclared last checkpoint informs the decision. Earlier
    # checkpoints describe the curve and cannot serve as independent samples.
    groups = final["by_modality"]
    comparisons = [
        final[control][k] for control in ("vs_none", "vs_global") for k in _METRICS
    ]
    gains = [
        group["vs_none"][k]["macro_delta"]
        for group in groups.values()
        for k in _METRICS
    ]
    if min(gains) < 0 or any(c["macro_delta"] < 0 for c in comparisons):
        return "rollback"
    if (
        len(groups) < _POLICY["min_modalities"]
        or min(gains) <= 0
        or any(final["vs_none"][k]["losses"] for k in _METRICS)
        or any(
            c["sign_p"] > _POLICY["max_sign_p"]
            or c["loo_min"] is None
            or c["loo_min"] <= 0
            for c in comparisons
        )
    ):
        return "insufficient_evidence"
    return "candidate_for_review"


def evaluate_transfer(protocol, scores, *, expected_protocol_hash):
    """Replay an externally pinned plan against exactly one score per chosen
    (source_hash, method), with accuracy and replication_accuracy in [0, 1].
    Multiple methods are averaged within source, never selected by best score.
    """
    _fields(
        protocol, "protocol_kind", "policy", "budget", "checkpoints", "protocol_hash"
    )
    if (
        protocol["protocol_kind"] != _PROTOCOL
        or protocol["policy"] != _POLICY
        or not _valid(expected_protocol_hash, _HASH)
        or protocol["protocol_hash"] != expected_protocol_hash
    ):
        raise ResearchGitError("expected a pinned transfer protocol hash")
    locked = lock_transfer_protocol(protocol["checkpoints"], budget=protocol["budget"])
    if locked["protocol_hash"] != expected_protocol_hash:
        raise ResearchGitError("transfer protocol hash mismatch")
    index = _verified_scores(locked["checkpoints"], scores)
    curve = [_checkpoint(step, index) for step in locked["checkpoints"]]
    report = {
        "protocol_kind": "xscientist.research-transfer-evaluation.v1",
        "protocol_hash": expected_protocol_hash,
        "scores_hash": digest([index[key] for key in sorted(index)]),
        "budget": locked["budget"],
        "checkpoints": curve,
        "recommendation": _recommend(curve[-1]),
    }
    return {**report, "report_hash": digest(report)}
