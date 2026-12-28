"""Read-only, equal-study review of a candidate's pinned parent comparisons."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from contextlib import ExitStack
from pathlib import Path

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest

from .research_git import (
    ResearchGitError,
    _repository_common_git_dir,
    _repository_read_lock,
)
from .research_vcs import ResearchRepository
from .skill_audit_holdout import _holdout_source, _revision_inputs
from .skill_causal import _replay, _require
from .skill_metric_audit import ERRORS, HOLDOUT_PROTOCOL

PROTOCOL = "xscientist.skill-audit-rounds.v1"
_REF = re.compile(r"rso-[0-9a-f]{16}")
_HASH = re.compile(r"sha256:[a-f0-9]{64}")


def _check_rounds(repo, version_ref, rounds, minimum):
    _require(
        isinstance(version_ref, str) and _REF.fullmatch(version_ref),
        "provide the exact candidate version",
    )
    _require(
        type(minimum) is int
        and isinstance(rounds, Sequence)
        and not isinstance(rounds, (bytes, str))
        and 2 <= minimum <= len(rounds) <= 16,
        "provide at least the minimum number of independent rounds (2 to 16)",
    )
    pins = set()
    repositories = [repo]
    for entry in rounds:
        _require(
            isinstance(entry, (list, tuple)) and len(entry) == 3,
            "each round needs a study, receipt and trusted receipt hash",
        )
        study, receipt, pin = entry
        _require(
            isinstance(study, ResearchRepository)
            and isinstance(receipt, (str, Path))
            and isinstance(pin, str)
            and _HASH.fullmatch(pin),
            "invalid study or pinned holdout receipt",
        )
        _require(pin not in pins, "duplicate holdout receipt")
        pins.add(pin)
        repositories.append(study)
    # Detect aliases and linked Git worktrees, and lock in a stable order.
    roots = {}
    for repository in repositories:
        stat = _repository_common_git_dir(repository.path).stat()
        identity = stat.st_dev, stat.st_ino
        _require(identity not in roots, "each audit requires a separate study")
        roots[identity] = repository.path
    return [roots[k] for k in sorted(roots)]


def _replay_round(revision, study, receipt, pin, used_samples, bind=None):
    def load(plan):
        _require(
            plan["protocol_kind"] == HOLDOUT_PROTOCOL
            and plan["version_ref"] == revision[0]["version_ref"]
            and _REF.fullmatch(plan["attempt_ref"]),
            "expected holdouts for the same audit candidate",
        )
        source, ids = _holdout_source(revision, study, plan["attempt_ref"])
        _require(
            used_samples.isdisjoint(ids),
            "holdout studies must have disjoint sample IDs",
        )
        used_samples.update(ids)
        if bind:
            bind(study, plan, revision[4]["model_hash"])
        return source

    result = _replay(receipt, pin, load)
    _require(result["status"] == "completed", "all audit rounds must be complete")
    return result


def _round_summary(report):
    gain = report["effect"]["mean_block_improvement"]
    return {
        **{
            key: report[key]
            for key in (
                "holdout_checkpoint",
                "attempt_ref",
                "comparison_hash",
                "plan_hash",
                "receipt_hash",
                "sample_count",
                "sampled_count",
                "blocks",
                "error_delta",
            )
        },
        "parent_accuracy": report["audit"]["control"]["exact_rate"],
        "candidate_accuracy": report["audit"]["skill"]["exact_rate"],
        "accuracy_delta": gain,
        "outcome": "win" if gain > 0 else "loss" if gain < 0 else "tie",
    }


def _summary(pins, reports, minimum):
    rows = [_round_summary(report) for report in reports]
    n = len(rows)
    wins = sum(row["outcome"] == "win" for row in rows)
    losses = sum(row["outcome"] == "loss" for row in rows)
    macro = {
        key: math.fsum(row[key] for row in rows) / n
        for key in ("parent_accuracy", "candidate_accuracy", "accuracy_delta")
    }
    macro["error_rate_delta"] = {
        key: math.fsum(row["error_delta"][key] / row["blocks"] for row in rows) / n
        for key in ERRORS
    }
    if losses:
        reason = "round_regression"
    elif any(delta > 0 for row in rows for delta in row["error_delta"].values()):
        reason = "error_regression"
    elif any(row["blocks"] < 8 for row in rows):
        # Eight blocks ensure at least one seeded defect for each draft field.
        reason = "insufficient_field_coverage"
    elif wins != n:
        reason = "no_consistent_improvement"
    else:
        reason = "consistent_improvement"
    report = {
        "protocol_kind": PROTOCOL,
        "status": "completed",
        **pins,
        **{
            key: reports[0][key]
            for key in ("model_hash", "metric", "direction", "estimand")
        },
        "disjoint_sample_ids": True,
        "min_rounds": minimum,
        "round_count": n,
        "wins": wins,
        "losses": losses,
        "ties": n - wins - losses,
        "rounds": rows,
        "macro": macro,
        "decision": (
            "review_candidate" if reason == "consistent_improvement" else "keep_parent"
        ),
        "reason_code": reason,
        "automatic_promotion_allowed": False,
        "limitations": (
            "Equal weight per supplied study. Disjoint IDs cannot rule out renamed samples "
            "or omitted studies. Results concern draft review accuracy only and do not "
            "establish significance, training gains or permission to select a Skill."
        ),
    }
    return {**report, "report_hash": digest(report)}


def review(repo, version_ref, training_receipt, rounds, minimum, *, bind=None):
    """Verify the pinned recipe once and reconstruct every round under read leases."""
    try:
        roots = _check_rounds(repo, version_ref, rounds, minimum)
        with ExitStack() as stack:
            for path in roots:
                stack.enter_context(_repository_read_lock(path))
            revision = _revision_inputs(repo, version_ref, training_receipt)
            pins, _, _, _, train = revision
            checkpoints = {pins["checkpoint_commit"], train["checkpoint_commit"]}
            comparisons = {pins["training_comparison_hash"]}
            used_samples = set()
            reports = []
            for study, receipt, pin in rounds:
                report = _replay_round(
                    revision, study, receipt, pin, used_samples, bind
                )
                _require(
                    report["holdout_checkpoint"] not in checkpoints
                    and report["comparison_hash"] not in comparisons,
                    "duplicate holdout checkpoint or comparison",
                )
                _require(
                    not reports or report["model_hash"] == reports[0]["model_hash"],
                    "all audit rounds must use the same model",
                )
                checkpoints.add(report["holdout_checkpoint"])
                comparisons.add(report["comparison_hash"])
                reports.append(report)
            return _summary(pins, reports, minimum)
    except (KeyError, OSError, TypeError, ValueError, ArithmeticError, RecursionError):
        raise ResearchGitError("invalid study or audit round") from None
