"""A host operation catalog supplies every executable step."""

import json

import numpy as np
import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from xscientist.research_git import ResearchGitError
from xscientist.research_operation_graph import (
    execute_operation_graph,
    validate_operation_graph,
)


def _graph(a="avg", b="centered", c="scaled"):
    return {
        "nodes": [
            dict(id=c, op="mul", args=[b, 2]),
            dict(id=b, op="sub", args=["x", a]),
            dict(id=a, op="mean", args=["x"]),
        ],
        "outputs": {"priority": c, "residual": b},
    }


def _plan(graph=None, **overrides):
    settings = dict(
        inputs=["x"],
        outputs=["priority", "residual"],
        arities=dict(mul=2, mean=1, sub=2),
    )
    return validate_operation_graph(
        _graph() if graph is None else graph, **{**settings, **overrides}
    )


def _run(plan, **overrides):
    settings = dict(
        values={"x": np.array([1, 2, 6])},
        operations=dict(mean=np.mean, sub=np.subtract, mul=np.multiply),
        expected_graph_hash=plan["graph_hash"],
    )
    return execute_operation_graph(plan, **{**settings, **overrides})


def test_shared_vector_reduction_multiple_outputs_and_roundtrip():
    graph = _graph()
    plan = _plan(graph)
    graph["nodes"][0]["args"][1] = 9
    calls = []

    def sub(x, avg):
        calls.append(avg)
        return x - avg

    operations = dict(mean=np.mean, sub=sub, mul=np.multiply)
    result = _run(json.loads(json.dumps(plan)), operations=operations)
    assert calls == [3]
    np.testing.assert_array_equal(result["residual"], [-2, -1, 3])
    np.testing.assert_array_equal(result["priority"], [-4, -2, 6])
    assert plan["graph_hash"] == digest(
        {k: v for k, v in plan.items() if k != "graph_hash"}
    )
    assert _plan(plan["graph"]) == plan


def test_alias_declaration_order_and_numeric_spelling_do_not_create_a_new_graph():
    graph = _graph("n1", "n0", "other")
    graph["nodes"][0]["args"][1] = 2.0
    graph["nodes"].reverse()
    graph["outputs"] = dict(reversed(graph["outputs"].items()))
    assert _plan(graph, outputs=["residual", "priority"]) == _plan()
    graph["nodes"][1]["args"].reverse()
    assert _plan(graph)["graph_hash"] != _plan()["graph_hash"]
    assert _plan(max_nodes=3)["graph_hash"] != _plan()["graph_hash"]


def test_repeated_edges_are_linear_and_do_not_shadow_external_names():
    nodes, prev = [], "n0"
    for i in range(128):
        key = f"x{i}"
        nodes.append(dict(id=key, op="add", args=[prev, prev]))
        prev = key
    plan = _plan(
        dict(nodes=nodes, outputs={"n1": prev}),
        inputs=["n0"],
        outputs=["n1"],
        arities=dict(add=2),
        max_nodes=128,
    )
    result = _run(plan, values={"n0": 1}, operations=dict(add=lambda a, b: a + b))
    assert result == {"n1": 2**128}


@pytest.mark.parametrize(
    "patch",
    [
        dict(id="avg"),
        dict(id="x"),
        dict(id="priority"),
        dict(id="_bad"),
        dict(op="unknown"),
        dict(op="os.system"),
        dict(op="eval"),
        dict(args=["scaled", "x"]),
        dict(args=["unknown", "x"]),
        dict(args=["x"]),
        dict(args="xx"),
        dict(extra=0),
        *[
            dict(args=["x", x])
            for x in (True, None, [], {}, "x+1", float("inf"), float("nan"), 2**53)
        ],
    ],
)
def test_invalid_nodes_and_references(patch):
    graph = _graph()
    graph["nodes"][0].update(patch)
    with pytest.raises(ResearchGitError):
        _plan(graph)


def test_indirect_cycle_dead_work_and_invalid_outputs():
    graph = _graph()
    graph["nodes"][2]["args"] = ["scaled"]
    with pytest.raises(ResearchGitError, match="cycle"):
        _plan(graph)
    for root in ["x", None, "unknown"]:
        graph = _graph()
        graph["outputs"]["priority"] = root
        with pytest.raises(ResearchGitError):
            _plan(graph)
    graph = _graph()
    graph["outputs"]["priority"] = "centered"
    with pytest.raises(ResearchGitError, match="unused"):
        _plan(graph)


@pytest.mark.parametrize(
    "bad",
    [
        dict(max_nodes=2),
        dict(max_nodes=True),
        dict(max_nodes=129),
        dict(inputs=["x", "x"]),
        dict(inputs=["x", "priority"]),
        dict(inputs=["x", "a" * 65]),
        dict(outputs=[]),
        dict(outputs=["priority"]),
        dict(outputs=["#bad"]),
        *[
            dict(arities={**_plan()["arities"], k: n})
            for k, n in (
                ("exec", 1),
                ("import", 1),
                ("__import__", 1),
                ("other", 17),
                ("other", True),
            )
        ],
    ],
)
def test_invalid_host_contract(bad):
    with pytest.raises(ResearchGitError):
        _plan(**bad)


def test_only_the_pinned_program_and_bindings_reach_the_host():
    def forbidden(*args):
        pytest.fail("unexpected execution")

    plan = _plan()
    ops = dict(mean=forbidden, sub=forbidden, mul=forbidden)
    for kwargs in [
        dict(expected_graph_hash=digest("different")),
        dict(values={"x": 0, "y": 1}),
        dict(operations=dict(ops, mul=None)),
        dict(operations=dict(ops, other=forbidden)),
    ]:
        with pytest.raises(ResearchGitError):
            _run(plan, **{"operations": ops, **kwargs})
    changed = _plan()
    changed["graph"]["nodes"][-1]["args"][1] += 1
    with pytest.raises(ResearchGitError, match="hash mismatch"):
        _run(changed, operations=ops)
    # Even a self-consistent replacement must match the separately saved pin.
    with pytest.raises(ResearchGitError, match="hash mismatch"):
        _run(
            _plan(changed["graph"]),
            expected_graph_hash=plan["graph_hash"],
            operations=ops,
        )


def test_local_operation_failure_stops_graph_without_exposing_values():
    def fail(*args):
        raise RuntimeError("private input")

    with pytest.raises(ResearchGitError, match="operation failed") as caught:
        _run(_plan(), operations=dict(mean=fail, sub=np.subtract, mul=np.multiply))
    assert "private" not in str(caught.value)
