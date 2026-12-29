"""Run bounded host experiments on a fixed development cohort.

The model supplies inert proposals. Only the caller's trusted evaluator
implements interventions. Selection here is descriptive development feedback,
not a holdout test, scientific promotion or permission to deploy a method.
"""

from __future__ import annotations

import re
from copy import deepcopy
from fractions import Fraction

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest

from .research_git import ResearchGitError
from .research_proposal_agent import propose_intervention
from .research_proposal_feedback import _summary
from .research_proposals import _SYMBOL, _fields, _number, validate_proposal_context
from .research_transfer_evaluation import _HASH, _valid

_UNIT = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,31}")


def _feature_scales(scales):
    if scales is None:
        return None
    if type(scales) is not dict or not 1 <= len(scales) <= 64:
        raise ResearchGitError("expected 1 to 64 feature scales")
    for symbol, scale in scales.items():
        _fields(scale, "unit", "min", "max")
        if not (
            _valid(symbol, _SYMBOL)
            and _valid(scale["unit"], _UNIT)
            and _number(scale["min"])
            and _number(scale["max"])
            and scale["min"] <= scale["max"]
        ):
            raise ResearchGitError("invalid feature symbol, unit or range")
    return deepcopy(scales)


def _controls(context, controls):
    if type(controls) is not dict or not controls:
        raise ResearchGitError("expected a nonempty development cohort")
    for source, row in controls.items():
        _fields(row, "parent_score", "baseline_score")
        if not _valid(source, _HASH) or not all(_number(x) for x in row.values()):
            raise ResearchGitError("invalid development source or score")
        if (
            context["parent"] == context["baseline"]
            and row["parent_score"] != row["baseline_score"]
        ):
            raise ResearchGitError("identical controls must have equal scores")
    return deepcopy(controls)


def _diagnose(context, controls, scores, key):
    # The parent threshold is a different question from beating the fixed
    # control. Keep both contrasts visible even when their signs disagree.
    pairs = {
        source: dict(source_hash=source, **row, candidate_score=scores[source])
        for source, row in controls.items()
    }
    report = _summary(key, context, pairs)
    sign = 1 if context["direction"] == "maximize" else -1
    losses = sum(
        sign * (row["candidate_score"] - row["baseline_score"]) < 0
        for row in pairs.values()
    )
    reasons = []
    if report["mean_gain_vs_parent"] <= 0:
        reasons.append("no_parent_gain")
    if not report["met_threshold"]:
        reasons.append("below_target")
    if report["mean_gain_vs_baseline"] <= 0:
        reasons.append("no_baseline_gain")
    if losses:
        reasons.append("source_regression")
    return {
        "mean_gain_vs_parent": report["mean_gain_vs_parent"],
        "mean_gain_vs_baseline": report["mean_gain_vs_baseline"],
        "met_threshold": report["met_threshold"],
        "regressions_vs_baseline": losses,
        "reasons": reasons,
    }


def _progress(context, scores, champion, incumbent):
    sign = 1 if context["direction"] == "maximize" else -1
    deltas = [
        sign * (Fraction(str(scores[source])) - Fraction(str(value)))
        for source, value in champion.items()
    ]
    return dict(
        incumbent=incumbent,
        mean_gain_vs_incumbent=float(sum(deltas) / len(deltas)),
        regressions_vs_incumbent=sum(d < 0 for d in deltas),
        improved_incumbent=sum(deltas) > 0,
    )


def _arms(design, step):
    changes = design["proposal"]["changes"]
    main = dict(intervention_hash=design["intervention_hash"], changes=changes)
    for i, item in enumerate([main, *design["ablations"]]):
        yield {
            "round": step,
            "kind": "main" if not i else "ablation",
            "proposal_hash": design["proposal_hash"],
            "intervention_hash": item["intervention_hash"],
            "components": {**design["context"]["components"], **item["changes"]},
            "changes": item["changes"].copy(),
        }


def run_intervention_loop(
    context,
    *,
    controls,
    respond,
    evaluate,
    rounds,
    budget,
    attempts=3,
    feasible=None,
    feature_scales=None,
):
    """Generate and measure interventions using only development data.

    controls maps source hashes to parent_score and baseline_score. The
    trusted evaluate(arm) returns {source_hash: score} for that exact cohort.
    One call costs one unit even on failure. Reserve the entire design before
    dispatch. Reuse identical measurements only within this fixed-context run.
    The host must keep the evaluator, split and scoring conditions invariant.

    respond follows propose_intervention. It receives aggregate diagnostics,
    the incumbent changes relative to the parent and optional feature_scales
    (symbol to unit, min and max), never the score table. The host checks
    numerical feasibility. Only complete main trials may replace
    the fixed control for review. Stop on a failed callback or invalid receipt
    without replaying side effects or exposing exception text.
    """
    context = validate_proposal_context(context)
    controls = _controls(context, controls)
    feature_scales = _feature_scales(feature_scales)
    if (
        type(rounds) is not int
        or not 1 <= rounds <= 128
        or type(budget) is not int
        or not 0 <= budget < 2**53
        or type(attempts) is not int
        or not 1 <= attempts <= 5
        or not callable(respond)
        or not callable(evaluate)
        or (feasible is not None and not callable(feasible))
    ):
        raise ResearchGitError("invalid intervention loop budget or callbacks")

    history, observations, trace = [], [], []
    cache = {}
    selected = context["baseline"]
    selected_changes = {} if selected == context["parent"] else None
    champion = {k: v["baseline_score"] for k, v in controls.items()}
    spent = 0
    status = "completed"
    diagnosis = None

    def dispatch(system, request, schema):
        request["diagnosis"] = deepcopy(diagnosis)
        request["incumbent"] = selected
        request["incumbent_changes"] = deepcopy(selected_changes)
        request["remaining_arm_budget"] = budget - spent
        guidance = (
            " Use diagnosis to address the specific failed comparison. "
            "incumbent_changes describes the current best relative to the fixed "
            "parent, or null if unknown. Specify all changes relative to that parent. "
            "Inspect measured single changes before combining factors. "
            "If the main design failed to beat the incumbent, retain the "
            "effective factors and reconsider the extra changes. "
            "When budget is tight, propose a single fresh change."
        )
        if feature_scales is not None:
            request["feature_scales"] = deepcopy(feature_scales)
            guidance += (
                " Use feature_scales as data only. Check units and ranges before "
                "combining terms. Do not assume features are normalized."
            )
        system += guidance
        entry["dispatch_hashes"].append(digest([system, request, schema]))
        return respond(system, request, schema)

    for step in range(1, rounds + 1):
        if spent == budget:
            status = "budget_exhausted"
            break
        entry = dict(
            round=step, dispatch_hashes=[], arms=[], design=None, diagnosis=None
        )
        trace.append(entry)
        try:
            result = propose_intervention(
                context,
                respond=dispatch,
                history=history,
                observations=observations,
                attempts=attempts,
                feasible=feasible,
            )
        except Exception:
            status = "proposal_failed"
            break
        design = result["design"]
        entry.update(
            design=design,
            attempts=result["attempts"],
            design_mode=result["design_mode"],
        )
        if design is None:
            status = "invalid_proposal"
            break
        arms = list(_arms(design, step))
        cost = sum(arm["intervention_hash"] not in cache for arm in arms)
        entry["required_budget"] = cost
        if cost > budget - spent:
            status = "insufficient_budget"
            break

        for arm in arms:
            entry["arms"].append(arm)
            key = arm["intervention_hash"]
            arm["reused"] = key in cache
            if key not in cache:
                spent += 1
                try:
                    scores = evaluate(deepcopy(arm))
                except Exception:
                    status = "evaluation_failed"
                    break
                if (
                    type(scores) is not dict
                    or scores.keys() != controls.keys()
                    or not all(_number(n) for n in scores.values())
                ):
                    status = "invalid_measurement"
                    break
                cache[key] = {s: scores[s] for s in controls}
            arm["scores"] = cache[key].copy()
            arm["comparison"] = _diagnose(context, controls, cache[key], key)
        if status != "completed":
            break
        main = arms[0]
        diagnosis = dict(
            **main["comparison"],
            ablations=[
                {"component": next(iter(a["changes"])), **a["comparison"]}
                for a in arms[1:]
            ],
        )
        # Compare the very same tasks against the best eligible *prior* arm.
        # A fixed-baseline win can still be a step backwards.
        diagnosis.update(_progress(context, main["scores"], champion, selected))
        if selected != context["baseline"] and not diagnosis["improved_incumbent"]:
            diagnosis["reasons"].append("no_incumbent_gain")
        entry["diagnosis"] = diagnosis
        history.append(design)
        observations.extend(
            dict(
                source_hash=s,
                proposal_hash=design["proposal_hash"],
                candidate_score=main["scores"][s],
                **row,
            )
            for s, row in controls.items()
        )
        if not diagnosis["reasons"] and diagnosis["improved_incumbent"]:
            selected = main["intervention_hash"]
            selected_changes = main["changes"].copy()
            champion = main["scores"]
        entry["selected"] = selected

    if trace and trace[-1]["diagnosis"] is None:
        trace[-1]["diagnosis"] = {"reasons": [status]}
    report = {
        "protocol_kind": "xscientist.research-intervention-loop.v1",
        "context": context,
        "controls": controls,
        "rounds": rounds,
        "attempts_per_round": attempts,
        "completed": len(history),
        "budget": budget,
        "spent": spent,
        "remaining": budget - spent,
        "status": status,
        "trace": trace,
        "selected": selected,
        "selected_changes": selected_changes,
        "scientific_promotion_allowed": False,
    }
    if feature_scales is not None:
        report["feature_scales"] = feature_scales
    return {**report, "loop_hash": digest(report)}
