"""Development-only, asymmetric loss estimates for paired ARA method selection."""

from __future__ import annotations

from fractions import Fraction

RISK_VERSION = "v1.1"
_LOSS_WEIGHT = Fraction(3, 2)


def _estimate(values, weights, local_count, threshold):
    # Distances, paired deltas and thresholds use the declared decimal values.
    total = sum(weights)
    gains = [w * max(0, x) for x, w in zip(values, weights)]
    losses = [w * max(0, -x) for x, w in zip(values, weights)]
    utilities = [g - _LOSS_WEIGHT * l for g, l in zip(gains, losses)]
    net = sum(utilities)
    local = (
        sum(utilities[:local_count]) / sum(weights[:local_count])
        if local_count
        else None
    )
    # Delete a source's entire contribution. In particular, a local source
    # cannot survive deletion as a second observation in the global estimate.
    score = min(
        ((net - u) / (total - w) for u, w in zip(utilities, weights) if w < total),
        default=None,
    )
    if local_count < 2:
        reason = "insufficient_neighbors"
    elif local <= 0:
        reason = "local_downside"
    elif net / total <= threshold:
        reason = "below_margin"
    elif score <= threshold:
        reason = "unstable_gain"
    else:
        reason = "eligible"
    return score, dict(
        reason=reason,
        mean_gain=float((sum(gains) - sum(losses)) / total),
        rejection_cost=float(sum(gains) / total),
        expected_loss=float(sum(losses) / total),
        local_utility=float(local) if local is not None else None,
        utility=float(net / total),
        score=float(score) if score is not None else None,
    )


def risk_selector(gains, local, baseline, min_gain):
    """Build one query's scorer from development gains indexed by source.

    Every neighbor receives a distance weight. All remaining sources share
    the weight of one exact match. Source weights stay fixed for sensitivity
    analysis. Only the available catalog changes under asset removal.
    """
    neighbors = {r["source_hash"]: 1 / (1 + Fraction(str(d)) ** 2) for d, r in local}
    outside = [s for s in gains if s not in neighbors]
    weights = list(neighbors.values())
    if outside:
        weights.extend([Fraction(1, len(outside))] * len(outside))
    sources = [*neighbors, *outside]
    methods = sorted(gains[sources[0]])
    values = {m: [gains[s][m] for s in sources] for m in methods}
    threshold = Fraction(str(min_gain))
    estimates, scores = {}, {}
    for m in methods:
        scores[m], estimates[m] = _estimate(
            values[m], weights, len(neighbors), threshold
        )
    estimates[baseline]["reason"] = "fixed"

    def select(proposed, pooled, removed):
        available = [m for m in methods if m != removed]
        eligible = [m for m in available if estimates[m]["reason"] == "eligible"]
        selected = max(
            eligible, key=lambda m: (scores[m], m == pooled), default=baseline
        )
        if selected == baseline:
            contenders = [m for m in available if m != baseline]
            best = max(contenders, key=lambda m: estimates[m]["utility"], default=None)
            reason = estimates[best]["reason"] if best else "fixed_only"
        else:
            reason = "prefer_global" if selected == pooled else "prefer_local"
        candidates = {}
        for m in available:
            # What positive gain would be lost by choosing the selected
            # method over this alternative? Recompute after every reroute.
            missed = sum(
                w * max(0, x - y)
                for w, x, y in zip(weights, values[m], values[selected])
            )
            candidates[m] = dict(
                estimates[m], forgone_gain=float(missed / sum(weights))
            )
        return dict(
            proposed=proposed,
            pooled=pooled,
            selected=selected,
            reason=reason,
            local_weight=float(sum(weights[: len(neighbors)])),
            background_sources=len(outside),
            candidates=candidates,
        )

    return select
