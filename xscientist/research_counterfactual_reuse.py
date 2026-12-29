"""Forecast paired potential outcomes for all programs, then audit on fresh sources.

Every alternative, including its repair and fallback, must be measured on every
source under the same objective. This is a full-information experiment. It
cannot infer unlogged actions from a history of selected methods alone.
Keep task features, asset versions, chronology and evaluation budgets fixed.
"""

from __future__ import annotations

import math
from fractions import Fraction

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest

from .research_asset_reuse import _neighborhood
from .research_git import ResearchGitError
from .research_incremental_reuse import (
    _error,
    _forecast,
    _gains,
    _project,
    lock_incremental_reuse,
)
from .research_net_reuse import (
    _DEFAULTS,
    _PENALTIES,
    _components,
    _means,
    _paired_net,
    _tasks,
)
from .research_reuse_risk import _local_weights
from .research_transfer_evaluation import _HASH, _fields, _valid

_KIND = "xscientist.counterfactual-reuse.v1"
_QUALITY = ("psnr", "ssim", "code", "visual")
_ARMS = ("incumbent", "incremental", "selected")


def _shorter_with_retention(components):
    return components["bytes"] > 0 and all(components[k] >= 0 for k in _QUALITY)


def _effects(batch, rows, threshold):
    """Pair within a source *before* averaging. Positive always means better."""
    gains = _gains(batch)
    effects = {}
    for r in rows:
        source = r["source_hash"]
        ref = r["outcomes"][batch["baseline"]]
        effects[source] = {}
        for method in gains:
            y = r["outcomes"][method]
            delta = {
                k: (ref[k] - y[k]) if k in _PENALTIES else (y[k] - ref[k])
                for k in _DEFAULTS
            }
            net = gains[method][source]
            effects[source][method] = dict(
                gain=float(net),
                components=delta,
                joint=net > threshold and _shorter_with_retention(delta),
            )
    return effects, gains


def _predict(weights, effects, gains, threshold):
    """Keep the empirical co-occurrence of gains, not a product of marginals."""
    estimates = {}
    mass = sum(weights.values())
    local = {s: float(w) for s, w in weights.items()}
    for m, values in gains.items():
        e = _forecast(weights, values)
        if e is None:
            estimates[m] = dict(
                mean_gain=None,
                components=None,
                joint_probability=None,
                reason="insufficient_neighbors",
            )
            continue
        components = {
            k: math.fsum(w * effects[s][m]["components"][k] for s, w in local.items())
            / float(mass)
            for k in _DEFAULTS
        }
        successes = [s for s in local if effects[s][m]["joint"]]
        if e.mean <= threshold:
            reason = "below_margin"
        elif e.floor <= threshold:
            reason = "unstable_gain"
        elif not _shorter_with_retention(components):
            reason = "predicted_tradeoff"
        elif len(successes) < 2:
            reason = "insufficient_joint_support"
        else:
            reason = "eligible"
        estimates[m] = dict(
            mean_gain=float(e.mean),
            components=components,
            expected_loss=float(e.loss),
            loss_probability=float(e.loss_probability),
            uncertainty=float(e.uncertainty),
            joint_support=len(successes),
            joint_probability=float(sum(weights[s] for s in successes) / mass),
            reason=reason,
        )
    return estimates


def _pick(estimates, policy, baseline, margin):
    candidates = {}
    eligible = {}
    for method, pred in estimates.items():
        reason = pred["reason"]
        score = None
        if reason == "eligible":
            if policy is None:
                reason = "unsupported_calibration"
            else:
                score = pred["mean_gain"] - policy["premium"] * (
                    pred["expected_loss"] + pred["uncertainty"]
                )
                if score <= margin:
                    reason = "downside_risk"
                elif pred["joint_probability"] < policy["min_joint_probability"]:
                    reason = "joint_risk"
                else:
                    eligible[method] = (score, pred["joint_probability"])
        candidates[method] = dict(pred, reason=reason, score=score)
    # Methods enter in sorted order for a deterministic final tie break.
    return max(eligible, key=eligible.get, default=baseline), candidates


def _calibrate(rows, effects, gains, baseline, threshold):
    """Fit a policy for the full catalog, accounting for selection among rivals.

    Each forecast excludes its source from both feature scaling and all outcome
    estimates. Each source votes once per policy, including abstentions. Count
    gains only when the delivered file meets the joint goal, charge all net
    losses, and remove the best activation before comparing to abstention.
    These are tuning diagnostics. Reserve a separate panel for evaluation.
    """
    forecasts = {}
    for i, held in enumerate(rows):
        train = rows[:i] + rows[i + 1 :]
        local = _neighborhood(train, include_ties=True)(held) if train else []
        forecasts[held["source_hash"]] = _predict(
            _local_weights(local), effects, gains, threshold
        )

    trials, supported = [], []
    for premium in (0.0, 0.5, 1.0):
        for joint in (0.0, 0.5):
            policy = dict(premium=premium, min_joint_probability=joint)
            returns = []
            losses = wins = 0
            for s, estimates in forecasts.items():
                selected, _ = _pick(estimates, policy, baseline, float(threshold))
                if selected == baseline:
                    continue
                gain = gains[selected][s]
                success = effects[s][selected]["joint"]
                wins += success
                losses += gain < 0
                returns.append(gain - threshold if success else min(gain, 0))
            total = sum(returns)
            robust = total - max(returns, default=0)
            trials.append(
                dict(
                    **policy,
                    accepted=len(returns),
                    joint_wins=wins,
                    losses=losses,
                    total=float(total),
                    worst_deleted=float(robust),
                )
            )
            if robust > 0:
                supported.append(
                    (robust, total, wins, -losses, -len(returns), joint, premium)
                )
    chosen = None
    if supported:
        *_, joint, premium = max(supported)
        chosen = dict(premium=premium, min_joint_probability=joint)
    return dict(
        chosen=chosen,
        trials=trials,
        sources=len(rows),
        development_error={
            m: _error(
                {s: estimates[m]["mean_gain"] for s, estimates in forecasts.items()},
                values,
            )
            for m, values in gains.items()
        },
    )


def lock_counterfactual_reuse(obj, snapshot, *, expected_hash, examples, tasks):
    """Replay one committed net snapshot and pin a new policy on unscored tasks.

    Supply every raw development outcome. Keep the returned plan_hash separately
    before measuring the holdouts. The ARA snapshot binds the net scores, this
    additional pin also binds the raw outcomes and the alternative forecasts.
    The baseline has zero gain and is always available.
    """
    prior = lock_incremental_reuse(
        obj, snapshot, expected_hash=expected_hash, examples=examples, tasks=tasks
    )
    settings = prior["settings"]
    baseline = settings["baseline"]
    threshold = Fraction(str(prior["min_gain"]))
    batch = _project(obj, settings, examples)
    rows = sorted(batch["examples"], key=lambda row: row["source_hash"])
    effects, gains = _effects(batch, examples, threshold)
    calibration = _calibrate(rows, effects, gains, baseline, threshold)
    find = _neighborhood(rows, include_ties=True)
    decisions = {}
    for task in tasks:
        s = task["source_hash"]
        ref = prior["decisions"][s]
        estimates = _predict(_local_weights(find(task)), effects, gains, threshold)
        selected, candidates = _pick(
            estimates, calibration["chosen"], baseline, float(threshold)
        )
        decisions[s] = dict(
            selected=selected,
            incumbent=ref["incumbent"],
            incremental=ref["selected"],
            reason="predicted_joint_gain" if selected != baseline else "abstain",
            neighbors=ref["neighbors"],
            candidates=candidates,
        )
    plan = dict(
        protocol_kind=_KIND,
        objective_hash=prior["objective_hash"],
        protocol_hash=expected_hash,
        incremental_hash=prior["plan_hash"],
        examples_hash=prior["examples_hash"],
        tasks_hash=prior["tasks_hash"],
        settings=settings,
        min_gain=prior["min_gain"],
        calibration=calibration,
        decisions=decisions,
    )
    return {**plan, "plan_hash": digest(plan)}


def _routing(decisions, effects, gains, baseline, threshold):
    """Separate profitable abstentions, lost opportunities and wrong choices."""
    best = {s: max(values[s] for values in gains.values()) for s in decisions}
    feasible = {s: any(x["joint"] for x in row.values()) for s, row in effects.items()}

    def realized(s, arm):
        m = decisions[s][arm]
        return gains[m][s] if m != baseline else 0

    def summary(arm):
        active = [s for s, row in decisions.items() if row[arm] != baseline]
        abstain = [s for s, row in decisions.items() if row[arm] == baseline]
        chosen = [realized(s, arm) for s in active]
        missed = [best[s] for s in abstain if best[s] > threshold]
        return dict(
            abstentions=len(abstain),
            effective_reuse=sum(x > threshold for x in chosen),
            harmful_reuse=sum(x < 0 for x in chosen),
            total_loss=float(sum(max(0, -x) for x in chosen)),
            blocked_losses=sum(best[s] < 0 for s in abstain),
            false_rejections=len(missed),
            missed_gain=float(sum(missed)),
            joint_false_rejections=sum(feasible[s] for s in abstain),
            joint_wins=sum(effects[s][decisions[s][arm]]["joint"] for s in active),
            mean_regret=float(
                sum(max(0, best[s]) - realized(s, arm) for s in decisions)
                / len(decisions)
            ),
        )

    def changes(control):
        pairs = [
            (realized(s, control), realized(s, "selected"))
            for s, row in decisions.items()
            if row[control] != row["selected"]
        ]
        return dict(
            changed=len(pairs),
            recovered=sum(y > threshold >= x for x, y in pairs),
            introduced_harm=sum(y < 0 <= x for x, y in pairs),
            prevented_harm=sum(x < 0 <= y for x, y in pairs),
            worsened=sum(y < x for x, y in pairs),
        )

    return dict(
        opportunities=sum(x > threshold for x in best.values()),
        joint_opportunities=sum(feasible.values()),
        **{arm: summary(arm) for arm in _ARMS},
        **changes("incumbent"),
        vs_incremental=changes("incremental"),
    )


def audit_counterfactual_reuse(obj, plan, *, expected_plan_hash, holdouts):
    """Score every alternative and the frozen choices on the original task order.

    All signed outcome deltas favor improvement, including saved bytes. A joint
    win requires net gain above min_gain, strictly fewer bytes and no decrease
    in PSNR, SSIM, code or visual. Regret is relative to the hindsight maximum
    over all measured methods, including the baseline. Never deploy this oracle.
    """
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
    body = plan.copy()
    pin = body.pop("plan_hash")
    try:
        intact = (
            plan["protocol_kind"] == _KIND
            and _valid(expected_plan_hash, _HASH)
            and pin == expected_plan_hash
            and pin == digest(body)
        )
    except (ValueError, RecursionError):
        intact = False
    if not intact:
        raise ResearchGitError("counterfactual plan hash mismatch")
    settings = plan["settings"]
    batch = _project(obj, settings, holdouts)
    if (
        obj["objective_hash"] != plan["objective_hash"]
        or digest(_tasks(holdouts)) != plan["tasks_hash"]
    ):
        raise ResearchGitError("counterfactual objective or task mismatch")

    baseline = settings["baseline"]
    threshold = Fraction(str(plan["min_gain"]))
    effects, gains = _effects(batch, holdouts, threshold)
    decisions = plan["decisions"]
    table = {
        row["source_hash"]: {
            m: dict(raw["outcomes"][m], net=v) for m, v in row["scores"].items()
        }
        for row, raw in zip(batch["examples"], holdouts)
    }
    reference = {s: y[baseline] for s, y in table.items()}
    panels = {arm: {s: y[decisions[s][arm]] for s, y in table.items()} for arm in _ARMS}
    selected = panels["selected"]
    errors = {}
    for m, values in gains.items():
        preds = {
            s: d["candidates"][m]
            for s, d in decisions.items()
            if d["candidates"][m]["mean_gain"] is not None
        }
        errors[m] = dict(
            **_error({s: p["mean_gain"] for s, p in preds.items()}, values),
            components={
                k: _error(
                    {s: p["components"][k] for s, p in preds.items()},
                    {s: row[m]["components"][k] for s, row in effects.items()},
                )
                for k in _DEFAULTS
            },
            joint_brier=(
                math.fsum(
                    (p["joint_probability"] - effects[s][m]["joint"]) ** 2
                    for s, p in preds.items()
                )
                / len(preds)
                if preds
                else None
            ),
        )
    report = dict(
        protocol_kind="xscientist.counterfactual-reuse-evaluation.v1",
        plan_hash=pin,
        holdouts_hash=digest(holdouts),
        sources=len(table),
        baseline=baseline,
        means=_means(selected),
        baseline_means=_means(reference),
        incumbent_means=_means(panels["incumbent"]),
        incremental_means=_means(panels["incremental"]),
        vs_baseline=_paired_net(selected, reference),
        vs_incumbent=_paired_net(selected, panels["incumbent"]),
        vs_incremental=_paired_net(selected, panels["incremental"]),
        components=_components(selected, reference),
        routing=_routing(decisions, effects, gains, baseline, threshold),
        by_source={
            s: dict(
                **{arm: d[arm] for arm in _ARMS},
                alternatives=effects[s],
                selected_gain=effects[s].get(d["selected"], {}).get("gain", 0),
                best_alternative_gain=max(v["gain"] for v in effects[s].values()),
            )
            for s, d in decisions.items()
        },
        forecast_error=errors,
        scientific_promotion_allowed=False,
    )
    return {**report, "report_hash": digest(report)}
