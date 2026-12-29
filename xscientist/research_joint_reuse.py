"""Calibrate the cost of declining and transferring assets together.

Learn on delivered, fully paired outcomes. Keep the counterfactual transport
format so that a separately pinned series can be replayed on one unseen panel.
Every policy faces the same development loss, including foregone gains when it
abstains and the cost of choosing the wrong alternative when it acts.
"""

from __future__ import annotations

import math
from fractions import Fraction
from itertools import product

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest

from .research_asset_reuse import _neighborhood
from .research_counterfactual_reuse import (
    _ARMS,
    _KIND,
    _QUALITY,
    _effects,
    _predict,
    audit_counterfactual_reuse,
)
from .research_git import ResearchGitError
from .research_incremental_reuse import _error, _project, lock_incremental_reuse
from .research_reuse_risk import _local_weights

_POLICY = "xscientist.joint-reuse-cost.v1"


def _costs(obj, effects, margin):
    """Charge regressions in objective units, before any cross-source averaging.

    A same-source joint win earns its excess a second time. A tradeoff still
    earns its net benefit, with the measured size/quality loss charged back.
    This is a training preference. Held-out net and components stay unchanged.
    """
    weights = dict(obj["weights"])
    weights["bytes"] /= obj["byte_cap"]
    costs = {}
    for s, alternatives in effects.items():
        costs[s] = {}
        for m, row in alternatives.items():
            g = row["gain"]
            credit = max(0.0, g - margin) * (1 + int(row["joint"]))
            degradation = math.fsum(
                weights[k] * max(0, -row["components"][k]) for k in (*_QUALITY, "bytes")
            )
            costs[s][m] = dict(
                credit=credit,
                harm=max(0.0, -g),
                shortfall=max(0.0, margin - max(0.0, g)),
                degradation=degradation,
            )
    return costs


def _loss(costs, choices, baseline):
    """Charge a single opportunity per source, including selection mistakes."""
    items = []
    for s, selected in choices.items():
        methods = costs[s]
        best = max(row["credit"] for row in methods.values())
        if selected == baseline:
            items.append(
                dict(
                    false_rejection=best,
                    wrong_choice=0.0,
                    harm=0.0,
                    shortfall=0.0,
                    degradation=0.0,
                    avoided=0.0,
                )
            )
            continue
        c = methods[selected]
        penalty = c["harm"] + c["shortfall"] + c["degradation"]
        items.append(
            dict(
                false_rejection=0.0,
                wrong_choice=best - c["credit"],
                harm=c["harm"],
                shortfall=c["shortfall"],
                degradation=c["degradation"],
                avoided=c["credit"] - penalty,
            )
        )
    totals = {k: math.fsum(r[k] for r in items) for k in items[0]}
    return dict(
        **totals,
        loss=math.fsum(v for k, v in totals.items() if k != "avoided"),
        worst_deleted=totals["avoided"] - max(c["avoided"] for c in items),
    )


def _weights(local, rows, pool):
    """Optional empirical prior with the mass of one exact neighbor."""
    if not pool or len(local) < 2:
        return local
    others = [r["source_hash"] for r in rows if r["source_hash"] not in local]
    if not others:
        return local
    return {**local, **dict.fromkeys(others, Fraction(1, len(others)))}


def _estimates(local, rows, pool, effects, gains, threshold, costs):
    weights = _weights(local, rows, pool)
    forecasts = _predict(weights, effects, gains, threshold)
    mass = float(sum(weights.values()))
    for m, f in forecasts.items():
        if f["mean_gain"] is None:
            continue
        # Discount the opportunity to act by uncertainty. A fitted price
        # must never buy permission to rely on a single positive source.
        c = {
            k: math.fsum(float(w) * costs[s][m][k] for s, w in weights.items()) / mass
            for k in ("credit", "shortfall", "degradation")
        }
        f.update(
            expected_rejection_cost=c["credit"],
            expected_shortfall=c["shortfall"],
            expected_degradation=c["degradation"],
        )
        if f["reason"] in ("below_margin", "unstable_gain"):
            continue
        if not any(gains[m][s] > threshold for s in local):
            f["reason"] = "no_local_gain"
        elif any(
            f["components"][k] < 0
            or math.fsum(
                float(w) * effects[s][m]["components"][k] for s, w in local.items()
            )
            < 0
            for k in ("code", "visual")
        ):
            f["reason"] = "semantic_risk"
        else:
            f["reason"] = "eligible"
    return forecasts


def _price(policy, f):
    return (
        policy["rejection_weight"] * f["expected_rejection_cost"]
        - policy["transfer_weight"] * f["expected_loss"]
        - f["expected_shortfall"]
        - f["expected_degradation"]
        - f["uncertainty"]
    )


def _pick(estimates, policy, baseline):
    candidates, eligible = {}, {}
    for m, f in estimates.items():
        reason, score = f["reason"], None
        if reason == "eligible":
            if policy is None:
                reason = "unsupported_calibration"
            else:
                score = _price(policy, f)
                if score > 0:
                    eligible[m] = (score, f["joint_probability"], f["mean_gain"])
                else:
                    reason = "transfer_risk"
        candidates[m] = dict(f, reason=reason, score=score)
    return max(eligible, key=eligible.get, default=baseline), candidates


def _forecasts(rows, effects, gains, threshold, costs):
    # Exclude the held source from the local kernel, scales and any pooled
    # prior. Its labels enter only after each policy has selected one route.
    for j, row in enumerate(rows):
        training = rows[:j] + rows[j + 1 :]
        nearby = _neighborhood(training, include_ties=True)(row) if training else []
        local = _local_weights(nearby)
        plain = _estimates(local, training, False, effects, gains, threshold, costs)
        pooled = (
            _estimates(local, training, True, effects, gains, threshold, costs)
            if 2 <= len(local) < len(training)
            else plain
        )
        yield row["source_hash"], (local, {False: plain, True: pooled})


def _calibrate(rows, effects, gains, baseline, threshold, costs, *, forecasts=None):
    if forecasts is None:
        forecasts = dict(_forecasts(rows, effects, gains, threshold, costs))
    folds = {s: pair for s, (_, pair) in forecasts.items()}
    trials, best, chosen = [], None, None
    for reject, transfer, pool in product((0.5, 1.0, 2.0), (1.0, 2.0), (False, True)):
        policy = dict(rejection_weight=reject, transfer_weight=transfer, pool=pool)
        routes = {
            s: _pick(pair[pool], policy, baseline)[0] for s, pair in folds.items()
        }
        loss = _loss(costs, routes, baseline)
        active = [(s, m) for s, m in routes.items() if m != baseline]
        net = [gains[m][s] - threshold for s, m in active]
        stable = sum(net) - max(net, default=0)
        harm = sum(gains[m][s] < 0 for s, m in active)
        joint = sum(effects[s][m]["joint"] for s, m in active)
        trials.append(
            dict(
                **policy,
                **loss,
                accepted=len(active),
                harmful_reuse=harm,
                joint_wins=joint,
                net_excess=float(sum(net)),
                worst_deleted_net=float(stable),
            )
        )
        # Identical scoring for every price pair. Both the base objective and
        # the cost savings have to survive deletion of the best activation.
        rank = (
            loss["worst_deleted"],
            -loss["loss"],
            stable,
            joint,
            -harm,
            -len(active),
            -abs(reject - 1),
            transfer,
            not pool,
        )
        if stable > 0 and loss["worst_deleted"] > 0 and (best is None or rank > best):
            chosen, best = policy, rank
    pool = chosen["pool"] if chosen else False
    return dict(
        policy_kind=_POLICY,
        sources=len(folds),
        chosen=chosen,
        trials=trials,
        development_error={
            m: _error(
                {s: pair[pool][m]["mean_gain"] for s, pair in folds.items()}, values
            )
            for m, values in gains.items()
        },
    )


def lock_joint_reuse(obj, snapshot, *, expected_hash, examples, tasks):
    """Fit joint costs from a verified snapshot and lock unscored tasks.

    Input schemas match lock_counterfactual_reuse. Every method includes
    its delivery policy. Save plan_hash independently before observing test
    outcomes. Calibration trials are development diagnostics only.
    """
    return _fit_joint(
        obj, snapshot, expected_hash=expected_hash, examples=examples, tasks=tasks
    )[0]


def _fit_joint(obj, snapshot, *, expected_hash, examples, tasks):
    """Share held-source-out forecasts without replaying the ARA fit twice."""
    prior = lock_incremental_reuse(
        obj, snapshot, expected_hash=expected_hash, examples=examples, tasks=tasks
    )
    settings = prior["settings"]
    baseline = settings["baseline"]
    threshold = Fraction(str(prior["min_gain"]))
    batch = _project(obj, settings, examples)
    rows = sorted(batch["examples"], key=lambda r: r["source_hash"])
    effects, gains = _effects(batch, examples, threshold)
    costs = _costs(obj, effects, float(threshold))
    folds = dict(_forecasts(rows, effects, gains, threshold, costs))
    calibration = _calibrate(
        rows, effects, gains, baseline, threshold, costs, forecasts=folds
    )
    policy = calibration["chosen"]
    pool = policy["pool"] if policy else False
    find = _neighborhood(rows, include_ties=True)
    decisions = {}
    for task in tasks:
        source = task["source_hash"]
        ref = prior["decisions"][source]
        local = _local_weights(find(task))
        forecasts = _estimates(local, rows, pool, effects, gains, threshold, costs)
        selected, candidates = _pick(forecasts, policy, baseline)
        decisions[source] = dict(
            incumbent=ref["incumbent"],
            incremental=ref["selected"],
            selected=selected,
            reason="avoid_rejection_cost" if selected != baseline else "abstain",
            neighbors=ref["neighbors"],
            prior_sources=len(rows) - len(local) if pool and len(local) >= 2 else 0,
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
    return dict(plan, plan_hash=digest(plan)), folds, effects, gains, costs


def audit_joint_reuse(obj, plan, *, expected_plan_hash, holdouts):
    """Replay frozen routes with all paired holdouts and decompose surplus loss.

    The generic counterfactual report underlies the trajectory audit. Its
    original hash is retained separately. Cost totals use the common loss
    scale applied in development, never the selected prediction coefficients.
    """
    report, _ = _audit_costs(obj, plan, expected_plan_hash, holdouts, _POLICY)
    return dict(report, report_hash=digest(report))


def _audit_costs(obj, plan, expected_plan_hash, holdouts, policy_kind):
    report = audit_counterfactual_reuse(
        obj, plan, expected_plan_hash=expected_plan_hash, holdouts=holdouts
    )
    if (
        type(plan["calibration"]) is not dict
        or plan["calibration"].get("policy_kind") != policy_kind
    ):
        name = "joint" if policy_kind == _POLICY else "semantic"
        raise ResearchGitError(f"expected a {name} reuse cost plan")
    rows = report["by_source"]
    costs = _costs(
        obj, {s: r["alternatives"] for s, r in rows.items()}, plan["min_gain"]
    )
    report["counterfactual_hash"] = report.pop("report_hash")
    report["costs"] = {
        arm: _loss(costs, {s: r[arm] for s, r in rows.items()}, report["baseline"])
        for arm in _ARMS
    }
    report["costs"]["baseline"] = _loss(
        costs, dict.fromkeys(rows, report["baseline"]), report["baseline"]
    )
    report["policy_kind"] = policy_kind
    return report, costs
