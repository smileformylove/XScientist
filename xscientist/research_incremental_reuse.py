"""Recover missed ARA transfers using paired gains over a strong baseline.

Every program is measured on each development source under a common delivered
utility. Fit a local prediction of the difference, then calibrate a downside
premium on source-excluded development forecasts. Only revisit abstentions of
the locked policy. The caller owns independent source IDs, input-only features,
comparable resource limits and a plan pin taken before observing evaluation data.
"""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass
from fractions import Fraction

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest

from .research_asset_reuse import _design, _gain, _growth_routes, _neighborhood
from .research_git import ResearchGitError
from .research_net_reuse import (
    _components,
    _means,
    _paired_net,
    _tasks,
    net_reuse_batch,
)
from .research_reuse_risk import _local_weights
from .research_transfer_evaluation import _fields

_KIND = "xscientist.research-incremental-reuse.v1"
_PREMIUMS = (Fraction(0), Fraction(1, 2), Fraction(1))


@dataclass(frozen=True)
class _Estimate:
    upside: Fraction
    loss: Fraction
    floor: Fraction
    loss_probability: Fraction

    @property
    def mean(self):
        return self.upside - self.loss

    @property
    def uncertainty(self):
        # Worst decline when one neighbor is removed, holding distances fixed.
        # This measures sensitivity, not a statistical confidence interval.
        return self.mean - self.floor

    def score(self, premium):
        return self.mean - premium * (self.loss + self.uncertainty)


def _forecast(weights, values):
    if len(weights) < 2:
        return None
    total = sum(weights.values())
    terms = [(w, w * values[s]) for s, w in weights.items()]
    upside = sum(max(0, x) for _, x in terms)
    loss = sum(max(0, -x) for _, x in terms)
    return _Estimate(
        upside / total,
        loss / total,
        min((upside - loss - x) / (total - w) for w, x in terms),
        sum(w for w, x in terms if x < 0) / total,
    )


def _error(predictions, observed):
    residuals = [
        float(value) - float(observed[s])
        for s, value in predictions.items()
        if value is not None
    ]
    n = len(residuals)
    return dict(
        predictions=n,
        sources=len(observed),
        mae=math.fsum(map(abs, residuals)) / n if n else None,
        bias=math.fsum(residuals) / n if n else None,
    )


def _calibrate(folds, values, threshold):
    """Fit against the baseline on development only. Abstaining earns zero."""
    estimates = {s: _forecast(weights, values) for s, weights in folds.items()}
    trials, supported = [], []
    for premium in _PREMIUMS:
        accepted = [
            values[s]
            for s, estimate in estimates.items()
            if estimate
            and estimate.floor > threshold
            and estimate.score(premium) > threshold
        ]
        excess = [x - threshold for x in accepted]
        total = sum(excess)
        # Leave out the most favorable activation to compare to abstention.
        robust = total - max(excess, default=0)
        losses = sum(x < 0 for x in accepted)
        if robust > 0:
            supported.append((robust, total, -losses, premium))
        trials.append(
            dict(
                premium=float(premium),
                accepted=len(accepted),
                losses=losses,
                total_excess=float(total),
                worst_deleted_excess=float(robust),
            )
        )
    premium = max(supported)[-1] if supported else None
    return dict(
        premium=float(premium) if premium is not None else None,
        trials=trials,
        development_error=_error(
            {s: e.mean if e else None for s, e in estimates.items()}, values
        ),
    )


def _candidate(estimate, premium, threshold):
    if estimate is None:
        return None, dict(reason="insufficient_neighbors", mean_gain=None, score=None)
    score = estimate.score(Fraction(str(premium))) if premium is not None else None
    if estimate.mean <= threshold:
        reason = "below_margin"
    elif estimate.floor <= threshold:
        reason = "unstable_gain"
    elif premium is None:
        reason = "unsupported_calibration"
    elif score <= threshold:
        reason = "downside_risk"
    else:
        reason = "eligible"
    return score if reason == "eligible" else None, dict(
        reason=reason,
        mean_gain=float(estimate.mean),
        expected_upside=float(estimate.upside),
        expected_loss=float(estimate.loss),
        loss_probability=float(estimate.loss_probability),
        uncertainty=float(estimate.uncertainty),
        min_leave_one_out_gain=float(estimate.floor),
        score=float(score) if score is not None else None,
    )


def _project(obj, settings, rows):
    return net_reuse_batch(
        obj,
        examples=rows,
        **{k: settings[k] for k in ("baseline", "programs", "feature_names")},
    )


def _gains(batch):
    baseline = batch["baseline"]
    return {
        method: {
            r["source_hash"]: _gain(batch, r, method, baseline)
            for r in batch["examples"]
        }
        for method in sorted(batch["programs"].keys() - {baseline})
    }


def lock_incremental_reuse(obj, snapshot, *, expected_hash, examples, tasks):
    """Freeze task routes before seeing outcomes. Supply all raw development rows.

    Replay a committed net-reuse snapshot with its original policy. Estimate the
    upside and downside locally without pooling across distant sources. Select
    each program's premium by held-source-out development utility vs baseline.
    The calibration trials are tuning diagnostics. Evaluate changes relative to
    both baseline and incumbent on a separate panel with audit_incremental_reuse.
    """
    routes = _growth_routes(snapshot, expected_hash)
    policy = snapshot["policy"]
    settings = snapshot["settings"]
    batch = _project(obj, settings, examples)
    replay = _design(
        batch,
        tasks,
        min_gain=policy["min_gain"],
        provenance=snapshot["provenance"],
        guard_negative_transfer=policy.get("guard_negative_transfer", False),
        risk_policy=policy.get("risk_policy", False),
        adaptive_risk=policy.get("adaptive_risk", False),
    )
    if replay["protocol"]["protocol_hash"] != expected_hash:
        raise ResearchGitError("incremental reuse snapshot replay mismatch")
    rows = sorted(batch["examples"], key=lambda r: r["source_hash"])
    threshold = Fraction(str(policy["min_gain"]))
    gains = _gains(batch)
    # Refit feature scaling in each fold as well as excluding its outcomes.
    folds = {}
    for i, held in enumerate(rows):
        train = rows[:i] + rows[i + 1 :]
        local = _neighborhood(train, include_ties=True)(held) if train else []
        folds[held["source_hash"]] = _local_weights(local)
    calibration = {
        m: _calibrate(folds, values, threshold) for m, values in gains.items()
    }
    baseline = settings["baseline"]
    find = _neighborhood(rows, include_ties=True)
    decisions = {}
    for task in tasks:
        s = task["source_hash"]
        incumbent = routes[s]["selected"]
        weights = _local_weights(find(task))
        candidates, eligible = {}, {}
        for m, values in gains.items():
            score, candidates[m] = _candidate(
                _forecast(weights, values), calibration[m]["premium"], threshold
            )
            if score is not None:
                eligible[m] = score
        if incumbent != baseline:
            selected, reason = incumbent, "retain_incumbent"
        elif eligible:
            selected, reason = max(eligible, key=eligible.get), "recover_abstention"
        else:
            selected, reason = baseline, "retain_baseline"
        decisions[s] = dict(
            incumbent=incumbent,
            selected=selected,
            reason=reason,
            neighbors={k: float(w) for k, w in weights.items()},
            candidates=candidates,
        )

    plan = dict(
        protocol_kind=_KIND,
        objective_hash=obj["objective_hash"],
        protocol_hash=expected_hash,
        settings=deepcopy(settings),
        min_gain=policy["min_gain"],
        examples_hash=digest(sorted(examples, key=lambda r: r["source_hash"])),
        tasks_hash=digest(tasks),
        calibration=calibration,
        decisions=decisions,
    )
    return {**plan, "plan_hash": digest(plan)}


def _routing(decisions, gains, baseline, threshold):
    """Count missed opportunities once per source, even with many good assets."""
    best = {s: max(values[s] for values in gains.values()) for s in decisions}

    def realized(s, method):
        return gains[method][s] if method != baseline else 0

    def counts(arm):
        choices = {s: row[arm] for s, row in decisions.items()}
        abstentions = [s for s, m in choices.items() if m == baseline]
        missed = [best[s] for s in abstentions if best[s] > threshold]
        outcomes = [realized(s, m) for s, m in choices.items() if m != baseline]
        return dict(
            abstentions=len(abstentions),
            false_rejections=len(missed),
            blocked_losses=sum(best[s] < 0 for s in abstentions),
            missed_gain=float(sum(missed)),
            effective_reuse=sum(x > threshold for x in outcomes),
            harmful_reuse=sum(x < 0 for x in outcomes),
            total_loss=float(sum(max(0, -x) for x in outcomes)),
        )

    changed = [
        realized(s, row["selected"])
        for s, row in decisions.items()
        if row["incumbent"] != row["selected"]
    ]
    return dict(
        opportunities=sum(x > threshold for x in best.values()),
        incumbent=counts("incumbent"),
        selected=counts("selected"),
        changed=len(changed),
        recovered=sum(x > threshold for x in changed),
        introduced_harm=sum(x < 0 for x in changed),
        by_source={
            s: dict(
                selected_gain=float(realized(s, row["selected"])),
                incumbent_gain=float(realized(s, row["incumbent"])),
                best_alternative_gain=float(best[s]),
            )
            for s, row in decisions.items()
        },
    )


def audit_incremental_reuse(obj, plan, *, expected_plan_hash, holdouts):
    """Score the prespecified routes on the exact ordered paired holdout panel.

    False rejection means abstaining with an available gain above min_gain.
    Blocked losses count abstentions where every alternative lost. Recovered
    counts actual interventions clearing that margin. Harm means a
    loss relative to the baseline. Component deltas favor improvement, while
    raw means use original units. This report cannot promote an asset.
    """
    _fields(
        plan,
        "protocol_kind",
        "objective_hash",
        "protocol_hash",
        "settings",
        "min_gain",
        "examples_hash",
        "tasks_hash",
        "calibration",
        "decisions",
        "plan_hash",
    )
    body = plan.copy()
    pin = body.pop("plan_hash")
    try:
        fingerprint = digest(body)
    except (ValueError, RecursionError):
        raise ResearchGitError("invalid incremental reuse plan") from None
    if (
        plan["protocol_kind"] != _KIND
        or pin != expected_plan_hash
        or pin != fingerprint
    ):
        raise ResearchGitError("incremental reuse plan hash mismatch")
    settings = plan["settings"]
    batch = _project(obj, settings, holdouts)
    if (
        obj["objective_hash"] != plan["objective_hash"]
        or digest(_tasks(holdouts)) != plan["tasks_hash"]
    ):
        raise ResearchGitError("incremental reuse objective or task mismatch")
    table = {
        r["source_hash"]: {
            m: dict(raw["outcomes"][m], net=v) for m, v in r["scores"].items()
        }
        for r, raw in zip(batch["examples"], holdouts)
    }
    decisions = plan["decisions"]
    baseline = {s: y[settings["baseline"]] for s, y in table.items()}
    selected = {s: y[decisions[s]["selected"]] for s, y in table.items()}
    incumbent = {s: y[decisions[s]["incumbent"]] for s, y in table.items()}
    gains = _gains(batch)
    report = dict(
        protocol_kind="xscientist.research-incremental-reuse-evaluation.v1",
        plan_hash=pin,
        holdouts_hash=digest(holdouts),
        sources=len(table),
        baseline=settings["baseline"],
        means=_means(selected),
        incumbent_means=_means(incumbent),
        baseline_means=_means(baseline),
        vs_baseline=_paired_net(selected, baseline),
        vs_incumbent=_paired_net(selected, incumbent),
        components=_components(selected, baseline),
        components_vs_incumbent=_components(selected, incumbent),
        routing=_routing(
            decisions, gains, settings["baseline"], Fraction(str(plan["min_gain"]))
        ),
        forecast_error={
            m: _error(
                {s: row["candidates"][m]["mean_gain"] for s, row in decisions.items()},
                values,
            )
            for m, values in gains.items()
        },
        scientific_promotion_allowed=False,
    )
    return {**report, "report_hash": digest(report)}
