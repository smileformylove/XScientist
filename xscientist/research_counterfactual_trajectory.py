"""Audit growing counterfactual ARA plans over one independent source panel.

Lock the sequence before seeing any holdout outcomes. The ARA snapshots are
replayed from the full development table. The counterfactual fits themselves
are trusted only via independent plan pins, so retain those at fit time. The
caller owns source independence, comparable costs and actual chronology.
"""

from __future__ import annotations

from copy import deepcopy
from fractions import Fraction

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest

from .research_asset_reuse import _number
from .research_counterfactual_reuse import (
    _KIND as _PLAN,
    _QUALITY,
    audit_counterfactual_reuse,
)
from .research_git import ResearchGitError
from .research_incremental_reuse import _project
from .research_net_reuse import (
    _components,
    _paired_net,
    _supported,
    _tasks,
    lock_net_trajectory,
)
from .research_semantic_audit import SEMANTIC_POLICY, semantic_audit
from .research_transfer_evaluation import _HASH, _fields, _sign_p, _valid

_KIND = "xscientist.counterfactual-trajectory.v1"


def _subset(rows, programs):
    return [
        dict(row, outcomes={m: row["outcomes"][m] for m in programs}) for row in rows
    ]


def _pinned(record, field, expected, kind):
    if type(record) is not dict or not _valid(expected, _HASH):
        return False
    body = record.copy()
    try:
        return (
            body.pop(field, None) == expected
            and body.get("protocol_kind") == kind
            and digest(body) == expected
        )
    except (ValueError, TypeError, RecursionError, OverflowError):
        return False


def _bind(plan, pin, snap, net, development):
    """Validate provenance and alignment without fitting the policy again."""
    if not _pinned(plan, "plan_hash", pin, _PLAN):
        raise ResearchGitError("counterfactual checkpoint pin mismatch")
    _fields(
        plan,
        "protocol_kind",
        "objective_hash",
        "protocol_hash",
        "incremental_hash",
        "examples_hash",
        "tasks_hash",
        "settings",
        "min_gain",
        "calibration",
        "decisions",
        "plan_hash",
    )
    protocol = snap["protocol"]
    sources = set(protocol["learning_sources"])
    settings = snap["settings"]
    programs = settings["programs"]
    historical = _subset(
        (row for row in development if row["source_hash"] in sources),
        programs,
    )
    if not (
        plan["protocol_hash"] == protocol["protocol_hash"]
        and plan["objective_hash"] == net["objective_hash"]
        and plan["tasks_hash"] == net["tasks_hash"]
        and plan["settings"] == settings
        and plan["examples_hash"] == digest(historical)
        and _number(plan["min_gain"])
        and plan["min_gain"] == snap["policy"]["min_gain"]
        and _valid(plan["incremental_hash"], _HASH)
    ):
        raise ResearchGitError(
            "counterfactual checkpoint disagrees with development evidence"
        )
    routes = plan["decisions"]
    _fields(routes, *snap["decisions"])
    for s, decision in routes.items():
        if not (
            type(decision) is dict
            and decision.get("incumbent") == snap["decisions"][s]["selected"]
            and all(
                type(decision.get(k)) is str and decision[k] in programs
                for k in ("selected", "incremental")
            )
        ):
            raise ResearchGitError("invalid counterfactual checkpoint route")
        _fields(decision.get("candidates"), *(programs.keys() - {settings["baseline"]}))
    return len(sources)


def lock_counterfactual_trajectory(
    obj, snapshots, *, expected_hashes, examples, tasks, plans, expected_plan_hashes
):
    """Bind trusted plans to a growing history of paired development outcomes.

    Pass one plan and one independently stored plan hash per snapshot, in
    chronological order. Supply full raw examples for the final catalog and
    ordered unscored task profiles. Keep trajectory_hash outside the result.
    """
    if not (
        type(plans) is list
        and type(expected_plan_hashes) is list
        and type(snapshots) is list
        and len(plans) == len(snapshots) == len(expected_plan_hashes)
    ):
        raise ResearchGitError("expected one independently pinned plan per checkpoint")
    net = lock_net_trajectory(
        obj, snapshots, expected_hashes=expected_hashes, examples=examples, tasks=tasks
    )
    ordered = sorted(examples, key=lambda row: row["source_hash"])
    counts = [
        _bind(plan, pin, snap, net, ordered)
        for plan, pin, snap in zip(plans, expected_plan_hashes, snapshots)
    ]
    trajectory = dict(
        protocol_kind=_KIND,
        net_trajectory=net,
        learning_sources=counts,
        plan_hashes=expected_plan_hashes.copy(),
        plans=deepcopy(plans),
    )
    return {**trajectory, "trajectory_hash": digest(trajectory)}


def _directional(pair):
    """Exact upper tail P(W >= wins) under the sign null, excluding ties."""
    w, l = pair["wins"], pair["losses"]
    if w > l:
        p = pair["sign_p"] / 2
    elif w:
        p = 1 - _sign_p(w - 1, l + 1) / 2
    else:
        p = 1.0
    return dict(pair, sign_p_greater=p)


def _joint(selected, control, margin):
    """Count actual same-source improvements under the original joint rule."""

    def success(y, x):
        return (
            y["bytes"] < x["bytes"]
            and all(y[k] >= x[k] for k in _QUALITY)
            and Fraction(str(y["net"])) - Fraction(str(x["net"])) > margin
        )

    return sum(success(y, control[s]) for s, y in selected.items())


def evaluate_counterfactual_trajectory(
    obj, trajectory, *, expected_trajectory_hash, holdouts
):
    """Audit all rounds on one ordered panel. Never choose a winner by round.

    Raw means retain original units. Positive component deltas indicate
    improvement. Joint wins require shorter files, gain over the locked
    margin and nondecreasing PSNR, SSIM, code and visual on the same source.
    sign_p is two-sided, sign_p_greater is the one-sided probability of at
    least as many wins. The separate support flags follow the net audit rule
    (more wins, two-sided p <= 0.025, positive leave-one-source-out minimum).
    Rounds on the same photos are paired diagnostics, not independent trials.
    """
    if not _pinned(trajectory, "trajectory_hash", expected_trajectory_hash, _KIND):
        raise ResearchGitError("counterfactual trajectory pin mismatch")
    _fields(
        trajectory,
        "protocol_kind",
        "net_trajectory",
        "learning_sources",
        "plan_hashes",
        "plans",
        "trajectory_hash",
    )
    net = trajectory["net_trajectory"]
    plans = trajectory["plans"]
    counts = trajectory["learning_sources"]
    if not (
        type(net) is dict
        and type(net.get("protocol_hashes")) is list
        and type(plans) is list
        and type(counts) is list
        and type(trajectory["plan_hashes"]) is list
        and 2
        <= len(plans)
        == len(counts)
        == len(trajectory["plan_hashes"])
        == len(net["protocol_hashes"])
        and all(type(n) is int and n > 0 for n in counts)
        and all(b > a for a, b in zip(counts, counts[1:]))
        and all(
            type(p) is dict and p.get("protocol_hash") == h
            for p, h in zip(plans, net["protocol_hashes"])
        )
    ):
        raise ResearchGitError("invalid counterfactual trajectory sequence")
    # Validate the full delivered catalog before projecting it onto any
    # earlier checkpoint, so unknown outcomes cannot quietly disappear.
    batch = _project(obj, plans[-1]["settings"], holdouts)
    if net["objective_hash"] != obj["objective_hash"] or net["tasks_hash"] != digest(
        _tasks(holdouts)
    ):
        raise ResearchGitError("counterfactual trajectory objective or task mismatch")
    table = {
        row["source_hash"]: {
            m: dict(raw["outcomes"][m], net=value) for m, value in row["scores"].items()
        }
        for row, raw in zip(batch["examples"], holdouts)
    }
    rounds = []
    previous = None
    for plan, pin, count in zip(
        plans, trajectory["plan_hashes"], trajectory["learning_sources"], strict=True
    ):
        programs = plan["settings"]["programs"]
        audit = audit_counterfactual_reuse(
            obj, plan, expected_plan_hash=pin, holdouts=_subset(holdouts, programs)
        )
        selected = {
            s: row[plan["decisions"][s]["selected"]] for s, row in table.items()
        }
        if previous is None:
            first = selected
        margin = Fraction(str(plan["min_gain"]))
        rounds.append(
            dict(
                learning_sources=count,
                methods=len(programs),
                plan_hash=pin,
                audit_hash=audit["report_hash"],
                means=audit["means"],
                routing=audit["routing"],
                vs_baseline=_directional(audit["vs_baseline"]),
                vs_first=_directional(_paired_net(selected, first)),
                vs_previous=(
                    _directional(_paired_net(selected, previous)) if previous else None
                ),
                components=audit["components"],
                components_vs_first=_components(selected, first),
                components_vs_previous=(
                    _components(selected, previous) if previous else None
                ),
                joint_vs_baseline=audit["routing"]["selected"]["joint_wins"],
                joint_vs_first=_joint(selected, first, margin),
                joint_vs_previous=(
                    _joint(selected, previous, margin) if previous else None
                ),
            )
        )
        # Reuse the already verified full-outcome audit. Keep the generic
        # audit pin and avoid copying every source into every round.
        calibration = plan["calibration"]
        if (
            isinstance(calibration, dict)
            and calibration.get("policy_kind") == SEMANTIC_POLICY
        ):
            semantic = semantic_audit(plan, audit)
            del semantic["by_source"]
            strict = {
                s: row[plan["decisions"][s]["strict"]] for s, row in table.items()
            }
            rounds[-1].update(
                semantic_policy=deepcopy(calibration["chosen"]),
                semantic_audit=semantic,
                vs_strict=_directional(_paired_net(selected, strict)),
            )
        previous = selected

    final = rounds[-1]
    report = dict(
        protocol_kind="xscientist.counterfactual-trajectory-evaluation.v1",
        trajectory_hash=expected_trajectory_hash,
        holdouts_hash=digest(holdouts),
        baseline=batch["baseline"],
        baseline_means=audit["baseline_means"],
        sources=len(holdouts),
        rounds=rounds,
        vs_first=final["vs_first"],
        vs_baseline=final["vs_baseline"],
        joint_vs_first=final["joint_vs_first"],
        joint_vs_baseline=final["joint_vs_baseline"],
        monotone=all(r["vs_previous"]["macro_delta"] > 0 for r in rounds[1:]),
        supported_vs_first=_supported(final["vs_first"]),
        supported_vs_baseline=_supported(final["vs_baseline"]),
        scientific_promotion_allowed=False,
    )
    return {**report, "report_hash": digest(report)}
