"""Attribute semantic vetoes to paired, final delivery outcomes."""

from __future__ import annotations

import math

from .research_asset_reuse import _number
from .research_git import ResearchGitError
from .research_transfer_evaluation import _fields

SEMANTIC_POLICY = "xscientist.semantic-reuse-cost.v1"
_ARMS = ("strict", "incremental", "selected")
_SEMANTICS = ("code", "visual")


def _source(decision, observed, methods, baseline):
    candidates = decision["candidates"]
    effects = observed["alternatives"]
    _fields(candidates, *methods)
    _fields(effects, *methods)
    if any(decision[k] != observed[k] for k in ("selected", "incremental")) or any(
        type(candidates[m]["strict_reason"]) is not str
        or not candidates[m]["strict_reason"]
        for m in methods
    ):
        raise ResearchGitError("inconsistent semantic audit references")

    vetoed = sorted(
        m for m in methods if candidates[m]["strict_reason"] == "semantic_risk"
    )
    row = dict(
        semantic_vetoes=vetoed,
        best_vetoed_gain=max((effects[m]["gain"] for m in vetoed), default=None),
        best_gain=max(effects[m]["gain"] for m in methods),
    )
    for arm in _ARMS:
        method = decision[arm]
        if method == baseline:
            # The control has no entry in alternatives.
            row[arm] = dict(method=method, gain=0, code=0, visual=0)
        else:
            effect = effects[method]
            row[arm] = dict(
                method=method,
                gain=effect["gain"],
                **{k: effect["components"][k] for k in _SEMANTICS},
            )
    return row


def _outcomes(choices, margin):
    return dict(
        effective_reuse=sum(y["gain"] > margin for y in choices),
        harmful_reuse=sum(y["gain"] < 0 for y in choices),
        total_gain=math.fsum(y["gain"] for y in choices),
        **{k + "_regressions": sum(y[k] < 0 for y in choices) for k in _SEMANTICS},
    )


def _contrast(rows, arm, margin):
    pairs = [(r[arm], r["selected"]) for r in rows]
    return dict(
        changed=sum(a["method"] != b["method"] for a, b in pairs),
        recovered=sum(b["gain"] > margin >= a["gain"] for a, b in pairs),
        lost_wins=sum(a["gain"] > margin >= b["gain"] for a, b in pairs),
        prevented_harm=sum(a["gain"] < 0 <= b["gain"] for a, b in pairs),
        introduced_harm=sum(b["gain"] < 0 <= a["gain"] for a, b in pairs),
        mean_net_delta=math.fsum(b["gain"] - a["gain"] for a, b in pairs) / len(pairs),
        **{k + "_regressions": sum(b[k] < a[k] for a, b in pairs) for k in _SEMANTICS},
    )


def semantic_audit(plan, report):
    """Add paired diagnostics after the caller verifies the counterfactual report.

    Each source votes once. Gains and code/visual deltas are relative to the
    baseline, except in vs_* where the selected route is compared with the
    named control over all sources. A positive gain at or below the margin is
    neither an effective reuse nor a negative transfer.

    Attribute a recovery to a semantic veto only when strict abstained and
    the new winner was itself vetoed. An alternate winner is counted in the
    route contrast only. Candidate switches never count as false rejections.
    """
    try:
        baseline = report["baseline"]
        margin = plan["min_gain"]
        decisions = plan["decisions"]
        observed = report["by_source"]
        programs = plan["settings"]["programs"]
        if not (
            report["plan_hash"] == plan["plan_hash"]
            and baseline == plan["settings"]["baseline"]
            and baseline in programs
            and len(programs) >= 2
            and _number(margin)
            and margin >= 0
            and len(decisions) == report["sources"] > 0
        ):
            raise ResearchGitError("inconsistent semantic audit inputs")
        _fields(observed, *decisions)
        methods = programs.keys() - {baseline}
        by_source = {
            s: _source(d, observed[s], methods, baseline) for s, d in decisions.items()
        }
    except (KeyError, TypeError, AttributeError) as exc:
        raise ResearchGitError("invalid semantic audit reference") from exc

    rows = by_source.values()
    arms = {
        arm: dict(
            false_rejections=sum(
                r[arm]["method"] == baseline and r["best_gain"] > margin for r in rows
            ),
            **_outcomes([r[arm] for r in rows], margin),
        )
        for arm in _ARMS
    }
    vetoes = [
        r for r in rows if r["strict"]["method"] == baseline and r["semantic_vetoes"]
    ]
    released = [
        r["selected"] for r in vetoes if r["selected"]["method"] in r["semantic_vetoes"]
    ]
    outcomes = _outcomes(released, margin)
    outcomes["recovered"] = outcomes.pop("effective_reuse")
    return dict(
        sources=len(rows),
        min_gain=margin,
        **arms,
        vs_strict=_contrast(rows, "strict", margin),
        vs_incremental=_contrast(rows, "incremental", margin),
        semantic_veto=dict(
            sources=len(vetoes),
            false_rejections=sum(r["best_vetoed_gain"] > margin for r in vetoes),
            released=len(released),
            **outcomes,
        ),
        by_source=by_source,
    )
