"""Calibrate the semantic veto using paired, final ARA deliveries.

The strict joint-cost policy is a frozen comparator. Reconsider its vetoes
only when the changes improve paired development returns, reduce opportunity
loss and pass both semantic checks. Held-out deliveries never
feed back into these decisions. All state is scoped to the supplied snapshot.
"""

from __future__ import annotations

import math
from fractions import Fraction

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest

from . import research_joint_reuse as joint
from .research_incremental_reuse import _forecast
from .research_semantic_audit import SEMANTIC_POLICY, semantic_audit

_CHANNELS = ("code", "visual")


def _risk(local, effects, method, weights, margin):
    """Estimate downside before averaging, without diluting it with a pooled prior."""
    if len(local) < 2:
        return None
    mass = math.fsum(local.values())
    rows = [(float(w), effects[s][method]) for s, w in local.items()]
    downside = {}
    for k in _CHANNELS:
        drops = [(w, -r["components"][k]) for w, r in rows if r["components"][k] < 0]
        downside[k] = dict(
            probability=math.fsum(w for w, _ in drops) / mass,
            expected_drop=math.fsum(w * d for w, d in drops) / mass,
        )
    safe = [
        w
        for w, row in rows
        if row["gain"] > margin and all(row["components"][k] >= 0 for k in _CHANNELS)
    ]
    # This is a sensitivity check at fixed distances. One large success
    # cannot license accepting a vetoed asset on its own.
    forecast = _forecast(
        {s: Fraction(str(float(w))) for s, w in local.items()},
        {s: Fraction(str(effects[s][method]["gain"])) for s in local},
    )
    return dict(
        **downside,
        clean_wins=len(safe),
        clean_win_mass=math.fsum(safe) / mass,
        local_gain_floor=float(forecast.floor),
        clears_margin=forecast.floor > Fraction(str(margin)),
        expected_drop_cost=math.fsum(
            weights[k] * downside[k]["expected_drop"] for k in _CHANNELS
        ),
    )


def _annotate(candidates, local, effects, weights, margin):
    return {
        m: dict(
            p,
            strict_reason=p["reason"],
            strict_score=p["score"],
            semantic_risk=_risk(local, effects, m, weights, margin),
        )
        for m, p in candidates.items()
    }


def _route(candidates, policy, baseline, premium, allowed):
    """Leave all other joint eligibility tests intact, including support."""
    ranked, result = {}, {}
    for m, p in candidates.items():
        reason, score = p["strict_reason"], p["strict_score"]
        risk = p["semantic_risk"]
        if premium is not None and reason in ("eligible", "semantic_risk"):
            loss = risk["expected_drop_cost"]
            if reason == "semantic_risk" and m not in allowed:
                reason = "unsupported_release"
            elif reason == "semantic_risk" or any(
                risk[k]["probability"] for k in _CHANNELS
            ):
                if (
                    risk["clean_wins"] < 2
                    or risk["clean_win_mass"] <= 0.5
                    or not risk["clears_margin"]
                ):
                    reason, score = "insufficient_clean_support", None
                else:
                    score = joint._price(policy, p) - premium * loss
                    reason = "eligible" if score > 0 else "semantic_downside"
        if reason == "eligible":
            ranked[m] = (score, p["joint_probability"], p["mean_gain"])
        result[m] = dict(p, reason=reason, score=score)
    return max(ranked, key=ranked.get, default=baseline), result


def _performance(routes, effects, gains, costs, baseline, threshold):
    active = [(s, m) for s, m in routes.items() if m != baseline]
    loss = joint._loss(costs, routes, baseline)
    metrics = dict(
        false_rejections=sum(
            m == baseline and any(v[s] > threshold for v in gains.values())
            for s, m in routes.items()
        ),
        harmful_reuse=sum(gains[m][s] < 0 for s, m in active),
        harm=loss["harm"],
        joint_loss=loss["loss"],
    )
    for k in _CHANNELS:
        values = [effects[s][m]["components"][k] for s, m in active]
        metrics[k + "_regressions"] = sum(x < 0 for x in values)
        metrics[k + "_downside"] = math.fsum(-x for x in values if x < 0)
    return metrics


def _screen(estimates, reference, policy, baseline, premium, gains, threshold):
    """Remove unsupported exceptions and let the remaining candidates compete.

    A released asset has to beat the route it actually displaces as well as
    the margin. Gains elsewhere cannot justify an unrelated exception.
    Every repeat removes at least one method from the finite release set.
    """
    allowed = set(gains)
    excluded = set()
    while True:
        routes = {}
        released = {}
        changes = []
        for s, candidates in estimates.items():
            m, _ = _route(candidates, policy, baseline, premium, allowed)
            routes[s] = m
            old = reference[s]
            if old == m:
                continue
            gain = gains[m][s] if m != baseline else 0
            prior = gains[old][s] if old != baseline else 0
            changes.append(gain - prior)
            if m != baseline and candidates[m]["strict_reason"] == "semantic_risk":
                released.setdefault(m, []).append(gain - max(threshold, prior))
        unsupported = {m for m, v in released.items() if sum(v) <= max(v)}
        if not unsupported:
            return routes, released, changes, sorted(excluded)
        allowed -= unsupported
        excluded.update(unsupported)


def _fit_premium(obj, strict, folds, effects, gains, costs):
    """Compare full candidate sets on source-excluded development forecasts.

    All price trials reuse the same strict operating point. These votes tune
    a policy, so only a separately pinned evaluation measures generalization.
    """
    baseline = strict["settings"]["baseline"]
    policy = strict["calibration"]["chosen"]
    margin = strict["min_gain"]
    threshold = Fraction(str(margin))
    reference, estimates = {}, {}
    for s, (local, pair) in folds.items():
        forecasts = pair[policy["pool"] if policy else False]
        reference[s], candidates = joint._pick(forecasts, policy, baseline)
        estimates[s] = _annotate(candidates, local, effects, obj["weights"], margin)
    control = _performance(reference, effects, gains, costs, baseline, threshold)
    fit = dict(
        policy_kind=SEMANTIC_POLICY,
        sources=len(folds),
        strict_plan_hash=strict["plan_hash"],
        strict_policy=policy,
        strict_metrics=control,
        chosen=None,
        trials=[],
    )
    if policy is None:
        return fit

    best = None
    for premium in (0.5, 1.0, 2.0, 4.0):
        routes, released, changes, excluded = _screen(
            estimates, reference, policy, baseline, premium, gains, threshold
        )
        metrics = _performance(routes, effects, gains, costs, baseline, threshold)
        total = sum(changes)
        stable = total - max(changes, default=0)
        regressions = sorted(k for k in control if metrics[k] > control[k])
        passed = (
            stable > 0
            and metrics["joint_loss"] < control["joint_loss"]
            and not regressions
        )
        trial = dict(
            premium=premium,
            released={m: len(v) for m, v in released.items()},
            changed=len(changes),
            net_delta=float(total),
            worst_deleted_delta=float(stable),
            excluded=excluded,
            regressions=regressions,
            supported=passed,
            **metrics,
        )
        fit["trials"].append(trial)
        rank = (stable, -metrics["joint_loss"], total, premium)
        if passed and (best is None or rank > best):
            fit["chosen"] = dict(premium=premium, allow_release=sorted(released))
            best = rank
    return fit


def lock_semantic_reuse(obj, snapshot, *, expected_hash, examples, tasks):
    """Freeze decisions for unlabeled tasks from one pinned ARA snapshot.

    Supply the final, paired outcomes of every method including fallback,
    cost and failure charges. A new checkpoint recomputes all prices from
    its own history. Save plan_hash separately before scoring holdouts.
    """
    strict, folds, effects, gains, costs = joint._fit_joint(
        obj, snapshot, expected_hash=expected_hash, examples=examples, tasks=tasks
    )
    fit = _fit_premium(obj, strict, folds, effects, gains, costs)
    chosen = fit["chosen"] or {"premium": None, "allow_release": []}
    baseline = strict["settings"]["baseline"]
    decisions = {}
    for s, ref in strict["decisions"].items():
        candidates = _annotate(
            ref["candidates"],
            ref["neighbors"],
            effects,
            obj["weights"],
            strict["min_gain"],
        )
        selected, candidates = _route(
            candidates,
            fit["strict_policy"],
            baseline,
            chosen["premium"],
            chosen["allow_release"],
        )
        if selected == ref["selected"]:
            reason = "retain_strict"
        elif selected == baseline:
            reason = "avoid_semantic_loss"
        elif candidates[selected]["strict_reason"] == "semantic_risk":
            reason = "release_semantic_veto"
        else:
            reason = "rerank_by_downside"
        decisions[s] = dict(
            ref,
            strict=ref["selected"],
            selected=selected,
            reason=reason,
            candidates=candidates,
        )
    plan = dict(strict, calibration=fit, decisions=decisions)
    del plan["plan_hash"]
    return dict(plan, plan_hash=digest(plan))


def audit_semantic_reuse(obj, plan, *, expected_plan_hash, holdouts):
    """Score locked routes and attribute gains and losses without refitting."""
    report, costs = joint._audit_costs(
        obj, plan, expected_plan_hash, holdouts, SEMANTIC_POLICY
    )
    report["semantic_audit"] = semantic_audit(plan, report)
    report["costs"]["strict"] = joint._loss(
        costs,
        {s: d["strict"] for s, d in plan["decisions"].items()},
        report["baseline"],
    )
    return dict(report, report_hash=digest(report))
