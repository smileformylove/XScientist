"""Local calibration from out-of-fold upside and downside prediction errors.

The paired forecasts for a development source exclude its label, its features
from scale fitting, and its contribution to the background prior. Calibration
uses the task's neighbors only. It is fitted independently for each method so
removing a different asset cannot leave a learned dependency behind.
"""

from __future__ import annotations

from fractions import Fraction

from .research_git import ResearchGitError
from .research_reuse_risk import (
    _LOSS_WEIGHT,
    _estimate,
    _local_weights,
    _source_weights,
)
from .research_transfer_evaluation import _fields

ADAPTIVE_VERSION = "v1"
_MIN_FOLDS = 3
_PRIOR_WEIGHT = 3


def fit_calibration(rows, gains, min_gain, neighborhood):
    """Cache source-disjoint forecasts once per development batch."""
    folds = {}
    for i, held in enumerate(rows):
        train = rows[:i] + rows[i + 1 :]
        if len(train) < 2:
            break
        local = neighborhood(train, include_ties=True)(held)
        if len(local) < 2:
            continue
        source = held["source_hash"]
        others = {s: scores for s, scores in gains.items() if s != source}
        sources, weights = _source_weights(others, local)
        total = sum(weights)
        folds[source] = predictions = {}
        for method in gains[source]:
            values = [others[s][method] for s in sources]
            _, estimate = _estimate(
                values, weights, len(local), Fraction(str(min_gain))
            )
            up = sum(w * max(0, v) for w, v in zip(weights, values)) / total
            down = sum(w * max(0, -v) for w, v in zip(weights, values)) / total
            predictions[method] = (up, down, estimate["reason"] == "eligible")
    return folds


def _correction(observed, predicted, scale):
    # Quantize the bounded residual, never a score or the eligibility margin.
    # Otherwise the exact denominators of independent folds multiply together.
    return round((observed - predicted) / scale, 6) if scale else 0


def calibrate_risk(gains, local, folds):
    """Fit two shrunken local means of bounded forecast errors per method."""
    valid = [(d, row) for d, row in local if row["source_hash"] in folds]
    weights = _local_weights(valid)
    total = sum(weights.values())
    result = {}
    for method in next(iter(gains.values())):
        up_error = down_error = missed = harmful = 0
        informative = 0
        for s, w in weights.items():
            up, down, eligible = folds[s][method]
            actual = gains[s][method]
            gain, loss = max(0, actual), max(0, -actual)
            scale = abs(actual) + up + down
            if scale:
                informative += 1
            up_error += w * _correction(gain, up, scale)
            down_error += w * _correction(loss, down, scale)
            if eligible:
                harmful += w * loss
            else:
                missed += w * gain
        status = "learned"
        if len(weights) < _MIN_FOLDS:
            status = "sparse_folds"
        elif informative < _MIN_FOLDS:
            status = "insufficient_signal"
        # A single prediction can shift a coefficient by at most half its
        # regularized share. Three exact-match prior observations favor the
        # fixed risk policy when local forecasts are poorly supported.
        gain_weight, loss_weight = Fraction(1), _LOSS_WEIGHT
        if status == "learned":
            shrink = 2 * (_PRIOR_WEIGHT + total)
            gain_weight += up_error / shrink
            loss_weight += down_error / shrink
        result[method] = (
            gain_weight,
            loss_weight,
            dict(
                status=status,
                folds=len(weights),
                informative=informative,
                weight=float(total),
                gain_error=float(up_error / total) if total else None,
                loss_error=float(down_error / total) if total else None,
                missed_gain=float(missed / total) if total else None,
                accepted_loss=float(harmful / total) if total else None,
            ),
        )
    return result


def check_calibration(guard, programs):
    """Reject a fixed-risk report relabeled as adaptive, even if re-pinned."""
    candidates = guard.get("candidates")
    _fields(candidates, *programs)
    for row in candidates.values():
        if type(row) is not dict or type(row.get("calibration")) is not dict:
            raise ResearchGitError("missing risk calibration")
        up, down = row.get("gain_weight"), row.get("loss_weight")
        status = row["calibration"].get("status")
        if not (
            type(up) in (int, float)
            and 0.5 <= up <= 1.5
            and type(down) in (int, float)
            and 1 <= down <= 2
            and (
                status == "learned"
                or (
                    status in ("sparse_folds", "insufficient_signal")
                    and up == 1
                    and down == _LOSS_WEIGHT
                )
            )
        ):
            raise ResearchGitError("invalid adaptive risk weights")
    for removed, reroute in guard["without"].items():
        remaining = reroute.get("candidates")
        _fields(remaining, *(programs.keys() - {removed}))
        for method, row in remaining.items():
            if type(row) is not dict or any(
                row.get(k) != candidates[method][k]
                for k in ("gain_weight", "loss_weight", "calibration")
            ):
                raise ResearchGitError(
                    "inconsistent risk calibration after asset removal"
                )
