"""Development-only, asymmetric loss estimates for paired ARA method selection."""

from __future__ import annotations

from fractions import Fraction

RISK_VERSION = "v1.1"
_LOSS_WEIGHT = Fraction(3, 2)


def _estimate(values, weights, local_count, threshold, calibration=None):
    # Distances, paired deltas and thresholds use the declared decimal values.
    total = sum(weights)
    gains = [w * max(0, x) for x, w in zip(values, weights)]
    losses = [w * max(0, -x) for x, w in zip(values, weights)]
    gain_weight, loss_weight = (
        (1, _LOSS_WEIGHT) if calibration is None else calibration[:2]
    )
    utilities = [gain_weight * g - loss_weight * l for g, l in zip(gains, losses)]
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
    estimate = dict(
        reason=reason,
        mean_gain=float((sum(gains) - sum(losses)) / total),
        rejection_cost=float(sum(gains) / total),
        expected_loss=float(sum(losses) / total),
        local_utility=float(local) if local is not None else None,
        utility=float(net / total),
        score=float(score) if score is not None else None,
    )
    if calibration is not None:
        # A fitted preference must not make an unsupported raw gain eligible.
        raw = sum(gains) - sum(losses)
        raw_score = min(
            (
                (raw - g + l) / (total - w)
                for g, l, w in zip(gains, losses, weights)
                if w < total
            ),
            default=None,
        )
        if reason == "eligible" and raw_score <= threshold:
            estimate["reason"] = "unsupported_raw_gain"
        estimate.update(
            gain_weight=float(gain_weight),
            loss_weight=float(loss_weight),
            raw_score=float(raw_score) if raw_score is not None else None,
            calibration=calibration[2],
        )
    return score, estimate


def _local_weights(local):
    return {r["source_hash"]: 1 / (1 + Fraction(str(d)) ** 2) for d, r in local}


def _source_weights(gains, local):
    neighbors = _local_weights(local)
    outside = [s for s in gains if s not in neighbors]
    weights = list(neighbors.values())
    if outside:
        weights.extend([Fraction(1, len(outside))] * len(outside))
    return [*neighbors, *outside], weights


def risk_selector(gains, local, baseline, min_gain, *, calibration=None):
    """Build one query's scorer from development gains indexed by source.

    Every neighbor receives a distance weight. All remaining sources share
    the weight of one exact match. Source weights stay fixed for sensitivity
    analysis. Only the available catalog changes under asset removal.
    """
    sources, weights = _source_weights(gains, local)
    total = sum(weights)
    methods = sorted(gains[sources[0]])
    values = {m: [gains[s][m] for s in sources] for m in methods}
    threshold = Fraction(str(min_gain))
    estimates, scores = {}, {}
    for m in methods:
        scores[m], estimates[m] = _estimate(
            values[m],
            weights,
            len(local),
            threshold,
            calibration.get(m) if calibration else None,
        )
    estimates[baseline]["reason"] = "fixed"

    missed_by_pair = {}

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
            key = (m, selected)
            if key not in missed_by_pair:
                missed = sum(
                    w * max(0, x - y)
                    for w, x, y in zip(weights, values[m], values[selected])
                )
                missed_by_pair[key] = float(missed / total)
            candidates[m] = dict(estimates[m], forgone_gain=missed_by_pair[key])
            if calibration is not None:
                candidates[m]["calibration"] = estimates[m]["calibration"].copy()
        return dict(
            proposed=proposed,
            pooled=pooled,
            selected=selected,
            reason=reason,
            local_weight=float(sum(weights[: len(local)])),
            background_sources=len(sources) - len(local),
            candidates=candidates,
        )

    return select
