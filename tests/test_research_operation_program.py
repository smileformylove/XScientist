"""Multi-stage execution remains bounded and keeps image state in the host."""

import json
import operator

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from xscientist.research_git import ResearchGitError
from xscientist.research_operation_program import (
    execute_operation_program,
    validate_operation_program,
)


def _stage(offset=1, repeat=1, stop=True, alias="change"):
    return dict(
        graph=dict(
            nodes=[dict(id=alias, op="add", args=["x", offset])],
            outputs=dict(y=alias),
        ),
        repeat=repeat,
        stop_on_no_gain=stop,
    )


def _plan(*stages, **opts):
    return validate_operation_program(
        {"stages": list(stages)},
        inputs=["x"],
        outputs=["y"],
        arities={"add": 2},
        **opts,
    )


def _run(plan, **kwargs):
    defaults = dict(
        operations={"add": operator.add},
        observe=lambda: {"x": 1},
        apply=lambda output: output["y"],
        expected_program_hash=plan["program_hash"],
    )
    return execute_operation_program(plan, **{**defaults, **kwargs})


def test_feedback_in_order_skips_repeats_but_preserves_local_state_and_best():
    plan = _plan(_stage(2, 2), _stage(-1, 3), _stage(1), max_steps=6)
    state = [0]

    def apply(outputs):
        state.append(outputs["y"])
        return state[-1]

    report = _run(
        json.loads(json.dumps(plan)),
        observe=lambda: {"x": state[-1]},
        apply=apply,
        initial_score=state[0],
    )
    assert state == [0, 2, 4, 3, 4]
    assert report["spent"] == 4
    assert report["selected_step"] == 2
    assert report["best_score"] == 4
    assert [s["stage"] for s in report["trace"]] == [1, 1, 2, 3]
    assert report["trace"][2]["skipped_repeats"] == 2
    assert report["trace"][-1]["improved"] is False
    assert report["report_hash"] == digest(
        {k: v for k, v in report.items() if k != "report_hash"}
    )
    assert not report["scientific_promotion_allowed"]


def test_direction_ties_and_optional_baseline():
    plan = _plan(_stage(repeat=3, stop=False))
    for scores, initial, expected in [
        ([3, 4, 2], None, 3),
        ([5, 4, 4], 6, 2),
        ([2, 2, 5], 2, 0),
    ]:
        stream = iter(scores)
        result = _run(
            plan,
            initial_score=initial,
            direction="minimize",
            apply=lambda _: next(stream),
        )
        assert result["spent"] == 3
        assert result["selected_step"] == expected
    assert _run(_plan(_stage(repeat=3)), initial_score=3)["spent"] == 1


def test_pins_bind_flow_graphs_and_budgets_and_ignore_aliases():
    a, b = _stage(), _stage(-1)
    plan = _plan(a, b)
    assert plan == _plan(_stage(alias="other"), b)
    assert plan["program_hash"] == digest(
        {k: v for k, v in plan.items() if k != "program_hash"}
    )
    for other in [
        _plan(b, a),
        _plan(a, b, max_steps=4),
        _plan(a, b, max_nodes=4),
        _plan(_stage(stop=False), b),
    ]:
        assert plan["program_hash"] != other["program_hash"]
    a["graph"]["nodes"].clear()
    assert _run(plan)["spent"] == 2


@pytest.mark.parametrize(
    "override",
    [
        dict(repeat=True),
        dict(repeat=1.0),
        dict(repeat=0),
        dict(repeat=-1),
        dict(repeat=4),
        dict(stop_on_no_gain=1),
        dict(stop_on_no_gain=None),
        dict(extra=True),
        dict(graph={"nodes": [], "outputs": {}}),
    ],
)
def test_invalid_stage(override):
    with pytest.raises(ResearchGitError):
        _plan({**_stage(), **override})


@pytest.mark.parametrize("bad", [None, False, -1, 0, 1.5, 33])
def test_step_budgets(bad):
    with pytest.raises(ResearchGitError):
        _plan(_stage(), max_steps=bad)


def test_empty_program_and_worst_case_execution_must_fit():
    with pytest.raises(ResearchGitError):
        _plan()
    with pytest.raises(ResearchGitError):
        _plan(_stage(repeat=2), _stage(repeat=2))
    with pytest.raises(ResearchGitError):
        _plan(_stage(), max_nodes=0)


def test_all_stages_and_pins_checked_before_first_callback():
    def fail():
        pytest.fail("unexpected observation")

    for update in [
        lambda p: p["graph_hashes"].reverse(),
        lambda p: p["program"]["stages"].reverse(),
        lambda p: p["program"]["stages"][1]["graph"]["nodes"][0].update(op="undefined"),
        lambda p: p.update(max_steps=5),
        lambda p: p.update(protocol_kind="replacement"),
        lambda p: p.update(program_hash=digest("another")),
    ]:
        plan = _plan(_stage(), _stage(-1))
        pin = plan["program_hash"]
        update(plan)
        with pytest.raises(ResearchGitError):
            _run(plan, expected_program_hash=pin, observe=fail)
    for opts in [
        dict(operations={}),
        dict(operations=dict(add=None)),
        dict(apply=None),
        dict(initial_score=True),
        dict(initial_score=float("inf")),
        dict(direction="max"),
        dict(expected_program_hash=digest("other")),
    ]:
        with pytest.raises(ResearchGitError):
            _run(_plan(_stage()), observe=fail, **opts)


def test_callback_cannot_change_remaining_program_or_expose_vectors():
    plan = _plan(_stage(), _stage(-1))
    host = {"add": operator.add}

    def observe():
        plan.clear()
        host.clear()
        return {"x": "private vector"}

    host["add"] = lambda x, n: (x, n)
    report = _run(plan, observe=observe, operations=host, apply=lambda out: out["y"][1])
    assert [r["score"] for r in report["trace"]] == [1, -1]
    assert "private" not in json.dumps(report)


@pytest.mark.parametrize("bad", [True, None, [], float("nan"), 2**53, "12"])
def test_score_contract_stops_failed_round_once(bad):
    calls = []

    def apply(out):
        calls.append(out)
        return bad

    with pytest.raises(ResearchGitError, match="score"):
        _run(_plan(_stage(repeat=3)), apply=apply)
    assert len(calls) == 1


def test_failed_observation_or_application_never_reports_private_exception():
    def fail(*args):
        raise RuntimeError("private data")

    for name in ("observe", "apply"):
        with pytest.raises(ResearchGitError, match="step 1") as error:
            _run(_plan(_stage()), **{name: fail})
        assert "private" not in str(error.value)
