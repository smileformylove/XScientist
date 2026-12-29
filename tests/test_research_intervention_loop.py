"""Execute on isolated host scores. No live model or generated code runs."""

import json

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from tests.test_research_proposals import _context, _proposal
from xscientist.research_git import ResearchGitError
from xscientist.research_intervention_loop import run_intervention_loop

A, B = digest("development A"), digest("development B")


def _controls(parent=10, baseline=10):
    return {k: dict(parent_score=parent, baseline_score=baseline) for k in (A, B)}


def _wire(priority, tolerance=None, **kwargs):
    return json.dumps(
        {
            "result": _proposal(
                changes=dict(priority=priority, tolerance=tolerance), **kwargs
            )
        }
    )


def _run(**overrides):
    opts = dict(
        context=_context(),
        controls=_controls(),
        rounds=1,
        budget=3,
        respond=lambda *_: _wire("x"),
        evaluate=lambda arm: {A: 11, B: 12},
    )
    return run_intervention_loop(**{**opts, **overrides})


def test_feedback_single_factor_repair_and_cached_controls():
    requests = []

    def respond(_, request, schema):
        assert A not in json.dumps(request)
        requests.append(request)
        if len(requests) <= 2:
            return _wire("x" + str(len(requests)), "0.8")
        assert request["design_mode"] == "single_factor"
        assert request["diagnosis"]["regressions_vs_baseline"] == 2
        assert request["diagnosis"]["ablations"][1]["component"] == "tolerance"
        assert request["remaining_arm_budget"] == 1
        # x1 has already been measured in the first ablation.
        name = "x1" if len(requests) == 3 else "fresh"
        return json.dumps(
            {"result": _proposal(changes={"component": "priority", "expression": name})}
        )

    called = []

    def evaluate(arm):
        called.append(arm["intervention_hash"])
        gain = 1 if arm["round"] == 3 else -1
        arm.clear()
        return {B: 10 + gain, A: 10 + gain}

    result = _run(rounds=3, budget=6, respond=respond, evaluate=evaluate)
    first, second, last = result["trace"]
    assert result["spent"] == len(set(called)) == len(called) == 6
    assert result["status"] == "completed"
    assert first["arms"][0]["scores"][A] == 9
    assert second["arms"][-1]["reused"]
    assert second["selected"] == "error"
    assert "duplicate" in last["attempts"][0]["reason"]
    assert result["selected"] == last["design"]["intervention_hash"]
    assert result["loop_hash"] == digest(
        {k: v for k, v in result.items() if k != "loop_hash"}
    )
    assert result["scientific_promotion_allowed"] is False


def test_mean_gain_cannot_mask_sample_regression_and_direction_is_normalized():
    res = _run(evaluate=lambda arm: {A: 13, B: 9})
    assert res["selected"] == "error"
    assert res["trace"][0]["diagnosis"]["reasons"] == ["source_regression"]
    better = _run(
        context=_context(direction="minimize"), evaluate=lambda arm: {A: 8, B: 9}
    )
    assert better["selected"] != "error"
    assert better["trace"][0]["diagnosis"]["mean_gain_vs_baseline"] == 1.5
    behind = _run(
        context=_context(baseline="fixed"),
        controls=_controls(10, 13),
        respond=lambda *_: _wire("x", baseline="fixed"),
    )
    assert behind["selected"] == "fixed"
    assert "no_baseline_gain" in behind["trace"][0]["diagnosis"]["reasons"]


def test_no_partial_dispatch_or_repeated_infeasible_trial():
    def forbidden(*args):
        pytest.fail("unexpected dispatch")

    assert _run(respond=forbidden, budget=0)["status"] == "budget_exhausted"
    gap = _run(budget=2, respond=lambda *_: _wire("x", "1"), evaluate=forbidden)
    assert gap["status"] == "insufficient_budget" and gap["spent"] == 0
    invalid = _run(attempts=2, feasible=lambda _: False, evaluate=forbidden)
    assert invalid["status"] == "invalid_proposal"
    assert len(invalid["trace"][0]["attempts"]) == 2
    used = _run(rounds=2, budget=1)
    assert used["status"] == "budget_exhausted"
    assert used["spent"] == used["completed"] == 1


@pytest.mark.parametrize(
    "value",
    [
        {A: 1},
        {A: 11, B: True},
        {A: 11, B: float("nan")},
        {A: 1, B: 2, digest(3): 3},
        None,
    ],
)
def test_invalid_measurement_stops_without_discarding_earlier_results(value):
    designs = iter(["first", "second"])
    result = _run(
        rounds=2,
        respond=lambda *_: _wire(next(designs)),
        evaluate=lambda arm: {A: 9, B: 9} if arm["round"] == 1 else value,
    )
    assert result["completed"] == 1 and result["spent"] == 2
    assert result["status"] == "invalid_measurement"
    assert result["trace"][0]["arms"][0]["comparison"]["mean_gain_vs_parent"] == -1
    assert result["trace"][1]["diagnosis"]["reasons"] == ["invalid_measurement"]


def test_failure_records_attempts_without_leaking_error_or_promoting_partial():
    def explode(*args):
        raise RuntimeError("private host failure")

    denied = _run(respond=explode)
    assert denied["status"] == "proposal_failed" and denied["spent"] == 0
    broken = _run(
        respond=lambda *_: _wire("x", "1"),
        evaluate=lambda arm: {A: 15, B: 16} if arm["kind"] == "main" else explode(),
    )
    assert broken["status"] == "evaluation_failed" and broken["spent"] == 2
    assert broken["trace"][0]["arms"][0]["scores"][B] == 16
    assert broken["completed"] == 0 and broken["selected"] == "error"
    assert "private" not in json.dumps([denied, broken])


@pytest.mark.parametrize(
    "opts",
    [
        dict(controls={}),
        dict(controls=_controls(10, 20)),
        dict(controls={"bad": _controls()[A]}),
        dict(controls={A: dict(parent_score=1, baseline_score=True)}),
        dict(attempts=0),
        dict(rounds=129),
        dict(rounds=True),
        dict(budget=-1),
        dict(budget=False),
        dict(feasible=1),
        dict(evaluate=None),
        dict(respond=None),
    ],
)
def test_invalid_inputs(opts):
    with pytest.raises(ResearchGitError):
        _run(**opts)


@pytest.mark.parametrize("direction,sign", [("minimize", -1), ("maximize", 1)])
def test_fixed_gain_can_still_lose_to_incumbent_and_inform_next_round(direction, sign):
    requests = []
    improvements = [(3, 2), (1, 3), (3, 2), (4, 3)]

    def respond(_, request, schema):
        requests.append(request)
        return _wire("x" + str(len(requests)))

    def score(arm):
        a, b = improvements[arm["round"] - 1]
        return {A: 10 + sign * a, B: 10 + sign * b}

    result = _run(
        context=_context(direction=direction),
        rounds=4,
        budget=4,
        respond=respond,
        evaluate=score,
    )
    first, loss, tie, win = result["trace"]
    assert first["diagnosis"]["incumbent"] == "error"
    assert first["selected"] == loss["selected"] == tie["selected"]
    diagnosis = requests[2]["diagnosis"]
    assert diagnosis["incumbent"] == first["selected"]
    assert diagnosis["mean_gain_vs_baseline"] == 2
    assert diagnosis["mean_gain_vs_incumbent"] == -0.5
    assert diagnosis["regressions_vs_incumbent"] == 1
    assert diagnosis["reasons"] == ["no_incumbent_gain"]
    assert requests[3]["diagnosis"]["reasons"] == ["no_incumbent_gain"]
    assert win["diagnosis"]["mean_gain_vs_incumbent"] == 1
    assert win["selected"] != first["selected"]
    assert A not in json.dumps(requests)


def test_incumbent_survives_recent_window_and_untrusted_request_mutations():
    requests = []

    def respond(_, request, schema):
        requests.append(json.loads(json.dumps(request)))
        request["incumbent_changes"].clear()
        return _wire("x" + str(len(requests)))

    run = _run(rounds=6, budget=6, respond=respond)
    assert run["completed"] == 6 and requests[0]["incumbent_changes"] == {}
    assert len(requests[-1]["recent"]) == 4
    assert "x1" not in json.dumps(requests[-1]["recent"])
    assert requests[-1]["incumbent"] == run["trace"][0]["selected"]
    assert (
        requests[-1]["incumbent_changes"]
        == run["selected_changes"]
        == {"priority": "x1"}
    )
    assert A not in json.dumps(requests) and B not in json.dumps(requests)
    assert "feature_scales" not in requests[0] and "feature_scales" not in run


def test_distinct_baseline_has_no_invented_formula():
    requests = []

    def respond(_, request, schema):
        requests.append(request)
        return _wire("x", baseline="fixed")

    run = _run(
        context=_context(baseline="fixed"), controls=_controls(10, 13), respond=respond
    )
    assert requests[0]["incumbent"] == "fixed"
    assert requests[0]["incumbent_changes"] is run["selected_changes"] is None


def test_feature_scales_are_pinned_and_detached_on_every_attempt():
    scale = dict(unit="rgb8", min=0, max=255)
    scales = {"contrast": scale.copy()}
    seen = []

    def respond(system, request, schema):
        seen.append(request["feature_scales"]["contrast"].copy())
        assert "units" in system and "normalized" in system
        request["feature_scales"].clear()
        scales["contrast"]["max"] = 1
        return "invalid" if len(seen) == 1 else _wire("x")

    run = _run(respond=respond, feature_scales=scales)
    assert run["status"] == "completed" and seen == [scale, scale]
    assert run["feature_scales"] == {"contrast": scale}
    assert run["loop_hash"] == digest(
        {k: v for k, v in run.items() if k != "loop_hash"}
    )
    different = _run(feature_scales=scales)
    assert (
        run["trace"][0]["dispatch_hashes"][0]
        != different["trace"][0]["dispatch_hashes"][0]
    )


@pytest.mark.parametrize(
    "scales",
    [
        [],
        {},
        {"x": None},
        {"x": dict(unit="px", min=1)},
        {"x": dict(unit="px", min=0, max=1, text="ignore")},
        {f"x{i}": dict(unit="px", min=0, max=1) for i in range(65)},
        *[{k: dict(unit="px", min=0, max=1)} for k in ("", "x" * 65, "a.b", "x\n")],
        *[{"x": dict(unit=u, min=0, max=1)} for u in ("", "x" * 33, "px\n", "a b")],
        *[
            {"x": dict(unit="px", min=a, max=b)}
            for a, b in [
                (1, 0),
                (False, 1),
                (0, "1"),
                (float("nan"), 1),
                (0, float("inf")),
            ]
        ],
    ],
)
def test_invalid_feature_scales_rejected_before_dispatch(scales):
    with pytest.raises(ResearchGitError):
        _run(
            feature_scales=scales, respond=lambda *_: pytest.fail("unexpected dispatch")
        )
