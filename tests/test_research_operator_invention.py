"""Failure-driven, bounded spatial operations can be replayed without a model."""

import json
from copy import deepcopy

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from xscientist.research_git import ResearchGitError
from xscientist.research_operation_program import (
    execute_operation_program,
    validate_operation_program,
)
from xscientist.research_operator_invention import (
    bind_invented_operators,
    invent_operator,
)


def _program(op, *, arg="image", repeat=1):
    graph = dict(nodes=[dict(id="out", op=op, args=[arg])], outputs={"edge": "out"})
    return dict(stages=[dict(graph=graph, repeat=repeat, stop_on_no_gain=False)])


def _seed():
    return validate_operation_program(
        _program("abs"), inputs=["image"], outputs=["edge"], arities={"abs": 1}
    )


def _tap(x, weight, y=0):
    return dict(dx=x, dy=y, weight=weight)


def _operator(**kwargs):
    op = dict(
        name="east", source="identity", reducer="sum", taps=[_tap(1, 1), _tap(0, -1)]
    )
    return {**op, **kwargs}


def _reply(op, **kwargs):
    props = dict(
        hypothesis="A directional difference should recover narrow contours.",
        operator=op,
        program=_program(op["name"]),
    )
    return json.dumps({"result": {**props, **kwargs}})


def _invent(op=None, **kwargs):
    params = dict(
        incumbent=_seed(),
        prior=[],
        brief="Preserve contours.",
        failures={"lost": 3},
        arities={"abs": 1},
        attempts=1,
        respond=lambda *a: _reply(op or _operator()),
    )
    return invent_operator(**{**params, **kwargs})


def _bind(result, **kwargs):
    opts = dict(
        operations={"abs": abs}, expected_invention_hash=result["invention_hash"]
    )
    return bind_invented_operators(result, **{**opts, **kwargs})


def test_propose_from_failures_retry_with_strict_schema_and_detached_requests():
    requests = []

    def respond(system, req, grammar):
        requests.append(digest([system, req, grammar]))
        assert req["round"] == 1 and req["attempt"] == len(requests)
        assert req["failures"] == {"lost": 3}
        assert req["incumbent"] == _seed()
        req["incumbent"].clear()
        req["failures"].clear()
        grammar.clear()
        if req["attempt"] == 1:
            return _reply(_operator(), program=_program("abs"))
        assert "use the new operator" in req["correction"]
        return _reply(_operator())

    result = _invent(respond=respond, attempts=2)
    assert result["dispatches"] == requests
    assert result["incumbent_hash"] == _seed()["program_hash"]
    assert result["failures_hash"] == digest({"lost": 3})
    assert result["max_taps"] == 2 and not result["scientific_promotion_allowed"]
    assert result["invention_hash"] == digest(
        {k: v for k, v in result.items() if k != "invention_hash"}
    )
    _bind(json.loads(json.dumps(result)))


def test_execute_dependent_operators_then_reuse_seed_with_extended_catalog():
    np = pytest.importorskip("numpy")
    first = _invent()
    op = _operator(name="south", source="east", taps=[_tap(0, -1), _tap(0, 1, 1)])
    second = _invent(op, incumbent=first["plan"], prior=first["operators"])
    assert second["max_taps"] == 4
    assert second["operators"] == _invent(op, prior=first["operators"])["operators"]
    ops = _bind(second)
    # The callable must not read caller-owned mutable taps after validation.
    second["operators"][0]["taps"].clear()
    first["operators"].clear()
    image = np.array([[3, 2, 4], [4, 9, 6]], dtype=np.uint8)
    np.testing.assert_array_equal(ops["east"](image), [[-1, 2, 0], [5, -3, 0]])

    def apply(v):
        np.testing.assert_array_equal(v["edge"], [[6, -5, 0], [0, 0, 0]])
        return float(v["edge"].sum())

    run = execute_operation_program(
        second["plan"],
        operations=ops,
        expected_program_hash=second["plan"]["program_hash"],
        observe=lambda: {"image": image},
        apply=apply,
    )
    assert run["best_score"] == 1


@pytest.mark.parametrize(
    "reducer,expected",
    [
        ("min", [1, 1, 4]),
        ("max", [5, 10, 8]),
        ("median", [2, 4, 5]),
        ("sum", [8, 15, 17]),
    ],
)
def test_weight_before_reduction_with_boundary_replication(reducer, expected):
    np = pytest.importorskip("numpy")
    op = _operator(reducer=reducer, taps=[_tap(-1, 1), _tap(0, 2), _tap(1, 1)])
    result = _bind(_invent(op))["east"](np.array([[1.0, 5.0, 4.0]]))
    np.testing.assert_array_equal(result, [expected])


@pytest.mark.parametrize(
    "op",
    [
        _operator(source="east"),
        _operator(source="future"),
        _operator(name="abs"),
        _operator(name="import"),
        _operator(name="eval"),
        _operator(name="image"),
        _operator(name="edge"),
        _operator(name="identity"),
        _operator(reducer="exec"),
        _operator(code="hidden"),
        _operator(taps=[_tap(0, 1), _tap(0, 3)]),
        _operator(taps=[_tap(0, True), _tap(1, 1)]),
        _operator(taps=[_tap(False, 1), _tap(1, 1)]),
        _operator(taps=[_tap(0, 0), _tap(1, 1)]),
        _operator(taps=[_tap(0, 5), _tap(1, 1)]),
        _operator(taps=[_tap(0, 1), _tap(1, 1, 7)]),
        _operator(taps=[_tap(0, 1)]),
        _operator(taps=[_tap(x, 1) for x in range(-6, 7)]),
        _operator(taps=[_tap(x, 4) for x in range(5)]),
    ],
)
def test_reject_unsafe_or_overbudget_definitions(op):
    with pytest.raises(ResearchGitError):
        _invent(op)


@pytest.mark.parametrize(
    "bad",
    [
        _reply(_operator(), hypothesis=" "),
        _reply(_operator(), program=_program("east", arg=1)),
        _reply(_operator(), program=_program("east", repeat=4)),
        '{"result":{}, "result":{}}',
        "invalid",
        "x" * 20001,
    ],
)
def test_inert_response_and_host_validation(bad):
    with pytest.raises(ResearchGitError):
        _invent(respond=lambda *a: bad)


def test_definition_identity_ignores_order_and_name_and_recognizes_two_tap_median():
    first = _invent()
    second = _invent(_operator(name="other", taps=[_tap(0, -1.0), _tap(1, 1.0)]))
    assert first["operator_hashes"]["east"] == second["operator_hashes"]["other"]
    for op in [
        second["operators"][0],
        _operator(name="mean", reducer="median", taps=[_tap(0, -2), _tap(1, 2)]),
    ]:
        with pytest.raises(ResearchGitError, match="duplicate"):
            _invent(op, prior=first["operators"])


def test_budget_charges_ancestors_and_repeat_even_if_stage_could_stop():
    ops = [
        _operator(
            name=f"f{i}",
            source=f"f{i-1}" if i else "identity",
            taps=[_tap(x, 1) for x in range(-6, 6)],
        )
        for i in range(9)
    ]
    # Five ancestors plus a new 12 tap node, repeated 3 times exceeds 192.
    with pytest.raises(ResearchGitError, match="192"):
        _invent(
            prior=ops[:5],
            respond=lambda *a: _reply(ops[5], program=_program("f5", repeat=3)),
        )
    with pytest.raises(ResearchGitError, match="chain"):
        _invent(ops[8], prior=ops[:8])


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r["operators"][0]["taps"][0].update(weight=2),
        lambda r: r["plan"].update(max_steps=40),
        lambda r: r["operators"][0].update(source="east"),
        lambda r: r.update(max_taps=0),
        lambda r: r.update(scientific_promotion_allowed=True),
        lambda r: r.update(dispatches=[]),
    ],
)
def test_pin_and_structural_revalidation(change):
    result = _invent()
    modified = deepcopy(result)
    change(modified)
    with pytest.raises(ResearchGitError):
        _bind(modified)
    modified["invention_hash"] = digest(
        {k: v for k, v in modified.items() if k != "invention_hash"}
    )
    with pytest.raises(ResearchGitError):
        _bind(modified)


def test_execution_guards_real_fields_and_output_magnitude():
    np = pytest.importorskip("numpy")
    fn = _bind(_invent())["east"]
    for field in [
        0,
        np.ones(4),
        np.ones((2, 1), dtype=complex),
        np.empty((1, 0)),
        np.broadcast_to(1.0, (1024, 1025)),
        np.array([[np.inf]]),
        np.array([[1e6, -1e6]]),
    ]:
        with pytest.raises(ResearchGitError):
            fn(field)


def test_exact_registry_and_different_body_with_same_program_needs_new_pin():
    a, b = _invent(), _invent(_operator(reducer="max"))
    assert a["plan"] == b["plan"]
    assert a["invention_hash"] != b["invention_hash"]
    with pytest.raises(ResearchGitError):
        _bind(b, expected_invention_hash=a["invention_hash"])
    with pytest.raises(ResearchGitError):
        _bind(a, operations={"abs": abs, "east": abs})
    with pytest.raises(ResearchGitError):
        _bind(a, operations={"abs": None})
