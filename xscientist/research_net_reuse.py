"""Learn from delivered results and audit a sequence of committed ARA choices.

A method here includes its acceptance, repair and fallback policy. Measure the
artifact actually delivered, charge for all attempts, and keep every failure in
the paired table. Use the same units, detector versions, evaluation protocol and
budget for the reference and every alternative. The host binds those choices in
context_hash and is responsible for the measurements and source independence.
"""

from __future__ import annotations

import math
from copy import deepcopy
from fractions import Fraction

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest

from .research_asset_reuse import (
    _design,
    _growth_routes,
    _number,
    _validate_rows,
    _validate_settings,
)
from .research_git import ResearchGitError
from .research_transfer_evaluation import _HASH, _fields, _paired, _valid

_DEFAULTS = dict(psnr=1, ssim=10, bytes=2, code=1, visual=1, cost=0.1, failed=0.05)
_PENALTIES = {"bytes", "cost", "failed"}
_TASK = ("source_hash", "domain", "features")


def lock_net_objective(*, byte_cap, cost_cap, context_hash, weights=None):
    """Freeze a single maximization objective before scoring any method.

    PSNR is in dB, SSIM in [-1, 1], and code and visual retention in [0, 1].
    Account for the complete code, including semantic metadata, in bytes.
    Charge bytes and total execution cost as fractions of the two hard caps.
    Failed is a boolean penalty for a failed or withdrawn attempt, even when
    fallback yields a useful artifact. All weights are nonnegative magnitudes.
    """
    if weights is None:
        weights = _DEFAULTS
    _fields(weights, *_DEFAULTS)
    if not (
        type(byte_cap) is int
        and _number(byte_cap)
        and byte_cap > 0
        and _number(cost_cap)
        and cost_cap > 0
        and _valid(context_hash, _HASH)
        and all(_number(w) and w >= 0 for w in weights.values())
        and any(weights.values())
    ):
        raise ResearchGitError("invalid net objective caps, context or weights")
    spec = dict(
        protocol_kind="xscientist.research-net-objective.v1",
        byte_cap=byte_cap,
        cost_cap=cost_cap,
        context_hash=context_hash,
        weights=weights.copy(),
    )
    return {**spec, "objective_hash": digest(spec)}


def _metric(obj):
    keys = ("byte_cap", "cost_cap", "context_hash", "weights")
    _fields(obj, *keys, "protocol_kind", "objective_hash")
    if type(obj["weights"]) is not dict or obj != lock_net_objective(
        **{k: obj[k] for k in keys}
    ):
        raise ResearchGitError("net objective hash mismatch")
    # Reuse's metric name is part of the committed evidence and every route.
    return "net_" + obj["objective_hash"].removeprefix("sha256:")


def _score(obj, outcome):
    _fields(outcome, *_DEFAULTS)
    if not (
        all(_number(outcome[k]) for k in _DEFAULTS if k != "failed")
        and outcome["psnr"] >= 0
        and -1 <= outcome["ssim"] <= 1
        and type(outcome["bytes"]) is int
        and 0 < outcome["bytes"] <= obj["byte_cap"]
        and 0 <= outcome["code"] <= 1
        and 0 <= outcome["visual"] <= 1
        and 0 <= outcome["cost"] <= obj["cost_cap"]
        and type(outcome["failed"]) is bool
    ):
        raise ResearchGitError("invalid final outcome or hard budget exceeded")

    # Combine declared decimals before conversion so offsetting charges tie.
    total = Fraction()
    for k, w in obj["weights"].items():
        x = Fraction(int(outcome[k])) if k == "failed" else Fraction(str(outcome[k]))
        if k in ("bytes", "cost"):
            x /= Fraction(str(obj["byte_cap" if k == "bytes" else "cost_cap"]))
        total += Fraction(str(w)) * (-x if k in _PENALTIES else x)
    if not _number(float(total)):
        raise ResearchGitError("net score outside the supported numeric range")
    return float(total)


def net_score(obj, outcome):
    """Compute the same delivered utility for one training or evaluation row."""
    _metric(obj)
    return _score(obj, outcome)


def _tasks(rows):
    if type(rows) is not list or not rows:
        raise ResearchGitError("expected nonempty paired outcomes")
    tasks = []
    for row in rows:
        _fields(row, *_TASK, "outcomes")
        tasks.append({k: deepcopy(row[k]) for k in _TASK})
    return tasks


def net_reuse_batch(obj, *, baseline, programs, feature_names, examples):
    """Project paired outcomes to a record_reuse_evidence development batch.

    Each example has source_hash, domain, features and outcomes keyed by every
    method name. Pass each committed batch's ID to snapshot_asset_reuse, e.g.
    with adaptive_risk=True. Keep the unprojected outcomes for trajectory audit.
    """
    settings = dict(
        metric=_metric(obj),
        direction="maximize",
        baseline=baseline,
        programs=deepcopy(programs),
        feature_names=deepcopy(feature_names),
    )
    _validate_settings(settings)
    tasks = _tasks(examples)
    _validate_rows(tasks, settings, training=False, seen=set())
    for task, row in zip(tasks, examples):
        _fields(row["outcomes"], *programs)
        task["scores"] = {m: _score(obj, row["outcomes"][m]) for m in programs}
    return dict(settings, examples=tasks)


def lock_net_trajectory(obj, snapshots, *, expected_hashes, examples, tasks):
    """Replay committed policies on input features only; pin before evaluation.

    Supply ordered ARA snapshots and their independent protocol hashes, all
    development examples with outcomes for the largest catalog, and the exact
    ordered, unlabeled task table. History must grow strictly. New programs
    require paired measurements on earlier development sources as well.
    """
    if not (
        type(snapshots) is list
        and len(snapshots) >= 2
        and type(expected_hashes) is list
        and len(expected_hashes) == len(snapshots)
    ):
        raise ResearchGitError("expected at least two pinned net checkpoints")
    for snap, pin in zip(snapshots, expected_hashes):
        _growth_routes(snap, pin)

    final = snapshots[-1]
    settings = final["settings"]
    full = net_reuse_batch(
        obj,
        examples=examples,
        **{k: settings[k] for k in ("programs", "baseline", "feature_names")},
    )
    development = sorted(full["examples"], key=lambda r: r["source_hash"])
    if {r["source_hash"] for r in development} != set(
        final["protocol"]["learning_sources"]
    ):
        raise ResearchGitError("expected exactly the expanded development cohort")
    policy = final["policy"]
    history, programs = set(), {}
    for snap in snapshots:
        versions = snap["settings"]["programs"]
        sources = set(snap["protocol"]["learning_sources"])
        if not (
            history < sources
            and programs.items() <= versions.items() <= settings["programs"].items()
            and snap["policy"] == policy
            and snap["settings"] == dict(settings, programs=versions)
            and settings["metric"] == full["metric"]
            and settings["direction"] == "maximize"
        ):
            raise ResearchGitError(
                "expected growing history, stable versions, policy and objective"
            )
        subset = [
            dict(row, scores={m: row["scores"][m] for m in versions})
            for row in development
            if row["source_hash"] in sources
        ]
        # A matching hash alone cannot establish that selections came from
        # the stated learning rule. Replay the same design used by ARA.
        replay = _design(
            dict(snap["settings"], examples=subset),
            tasks,
            min_gain=policy["min_gain"],
            provenance=snap["provenance"],
            guard_negative_transfer=policy.get("guard_negative_transfer", False),
            risk_policy=policy.get("risk_policy", False),
            adaptive_risk=policy.get("adaptive_risk", False),
        )
        if replay["protocol"]["protocol_hash"] != snap["protocol"]["protocol_hash"]:
            raise ResearchGitError("net checkpoint replay mismatch")
        history, programs = sources, versions

    plan = dict(
        protocol_kind="xscientist.research-net-trajectory.v1",
        objective_hash=obj["objective_hash"],
        protocol_hashes=expected_hashes.copy(),
        examples_hash=digest(sorted(examples, key=lambda r: r["source_hash"])),
        tasks_hash=digest(tasks),
    )
    return {**plan, "trajectory_hash": digest(plan)}


def _paired_net(selected, control):
    rows = {
        s: {"conditional": {"net": y["net"]}, "control": {"net": control[s]["net"]}}
        for s, y in selected.items()
    }
    return dict(sources=len(rows), **_paired(rows, "control", "net"))


def _means(panel):
    return {
        k: math.fsum(r[k] for r in panel.values()) / len(panel)
        for k in (*_DEFAULTS, "net")
    }


def _components(selected, control):
    # Positive deltas indicate improvement, including for lower-is-better costs.
    return {
        k: _paired(
            {
                s: {
                    arm: {"value": (-1 if k in _PENALTIES else 1) * panel[s][k]}
                    for arm, panel in (("conditional", selected), ("control", control))
                }
                for s in selected
            },
            "control",
            "value",
        )
        for k in _DEFAULTS
    }


def _supported(pair):
    return (
        pair["wins"] > pair["losses"]
        and pair["sign_p"] <= 0.025
        and pair["loo_min"] is not None
        and pair["loo_min"] > 0
    )


def evaluate_net_trajectory(
    obj,
    snapshots,
    *,
    expected_hashes,
    examples,
    holdouts,
    expected_trajectory_hash=None,
):
    """Audit successive policies once on a common, unseen paired outcome table.

    Holdouts use the same row schema as examples and the original task order.
    Pin the trajectory hash separately before opening outcomes to also bind raw
    development components that could cancel in the net score. Without this pin
    return diagnostics only. The final round is fixed, never chosen by scores.
    Component deltas are positive for improvement. Means retain physical units.
    """
    tasks = _tasks(holdouts)
    plan = lock_net_trajectory(
        obj, snapshots, expected_hashes=expected_hashes, examples=examples, tasks=tasks
    )
    pinned = expected_trajectory_hash is not None
    if pinned and plan["trajectory_hash"] != expected_trajectory_hash:
        raise ResearchGitError("raw trajectory hash mismatch")
    final = snapshots[-1]
    for row in holdouts:
        _fields(row["outcomes"], *final["settings"]["programs"])
    outcomes = {
        r["source_hash"]: {
            m: dict(y, net=_score(obj, y)) for m, y in r["outcomes"].items()
        }
        for r in holdouts
    }
    baseline = {s: y[final["settings"]["baseline"]] for s, y in outcomes.items()}
    rounds = []
    previous = None
    for snap in snapshots:
        routes = snap["protocol"]["tasks"]
        selected = {
            r["source_hash"]: outcomes[r["source_hash"]][r["selected"]] for r in routes
        }
        if previous is None:
            first = selected
        rounds.append(
            dict(
                learning_sources=len(snap["protocol"]["learning_sources"]),
                methods=len(snap["settings"]["programs"]),
                means=_means(selected),
                vs_baseline=_paired_net(selected, baseline),
                vs_previous=(
                    None if previous is None else _paired_net(selected, previous)
                ),
            )
        )
        previous = selected

    vs_first = _paired_net(selected, first)
    vs_baseline = rounds[-1]["vs_baseline"]
    components = _components(selected, baseline)
    monotone = all(r["vs_previous"]["macro_delta"] > 0 for r in rounds[1:])
    regressions = [k for k, pair in components.items() if pair["macro_delta"] < 0]
    review = (
        pinned
        and monotone
        and not regressions
        and _supported(vs_first)
        and _supported(vs_baseline)
    )
    report = dict(
        protocol_kind="xscientist.research-net-evaluation.v1",
        trajectory_hash=plan["trajectory_hash"],
        trajectory_pinned=pinned,
        holdouts_hash=digest(holdouts),
        baseline=final["settings"]["baseline"],
        baseline_means=_means(baseline),
        sources=len(holdouts),
        rounds=rounds,
        vs_first=vs_first,
        vs_baseline=vs_baseline,
        components=components,
        regressions=regressions,
        monotone=monotone,
        recommendation="candidate_for_review" if review else "retain_incumbent",
        scientific_promotion_allowed=False,
    )
    return {**report, "report_hash": digest(report)}
