"""Inert proposal grammar, global variant tradeoffs and replay accounting."""

from copy import deepcopy
from itertools import product
import json
import math
import random

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from xscientist.research_git import ResearchGitError
from xscientist.research_vector_allocation import (
    execute_allocation,
    invent_allocation,
    lock_allocation,
)


def program(text="gain", fraction=1):
    return dict(utility=text, fraction=fraction)


def variant(cost, gain, **values):
    return dict(
        dict(
            bytes=cost,
            gain=gain,
            area=100,
            error=0,
            edge=0,
            focus=0,
            x=0.1,
            y=0.2,
            hidden=0,
            detail=0,
            fidelity=1,
        ),
        **values,
    )


def run(groups, budget, text="gain", fraction=1):
    pytest.importorskip("numpy")
    plan = lock_allocation(program(text, fraction))
    return execute_allocation(
        plan,
        groups=groups,
        byte_budget=budget,
        expected_allocation_hash=plan["allocation_hash"],
    )


def test_agent_corrects_bad_grammar_and_duplicate_allocation():
    prior = [program("gain + 1")]
    failures = {"sparse": {"lost": 2}}
    sent = []

    def respond(system, req, fmt):
        sent.append(digest([system, req, fmt]))
        assert req["prior"] == prior and req["failures"] == failures
        assert req["round"] == 2 and fmt["json_schema"]["strict"]
        req["prior"].clear()
        req["failures"].clear()
        fmt.clear()
        if req["attempt"] == 1:
            return '{"result": {}, "result": {}}'
        assert req["correction"]
        if req["attempt"] == 2:
            rule = program(" (gain+1.0) ", 0.73)
        else:
            assert "new allocation" in req["correction"]
            rule = program("gain*(1+focus)", 0.88)
        return json.dumps(
            dict(result=dict(hypothesis="Recover focused paths.", program=rule))
        )

    result = invent_allocation(
        brief="Fit edges", failures=failures, prior=prior, respond=respond
    )
    assert result["dispatches"] == sent and len(sent) == 3
    assert result["failures_hash"] == digest(failures)
    assert result["program"] == program("gain*(1+focus)", 0.88)
    assert not result["scientific_promotion_allowed"]
    assert result.pop("invention_hash") == digest(result)


@pytest.mark.parametrize(
    "bad",
    [
        "1",
        "gain**2",
        "paths.gain",
        "os(1)",
        "min(gain)",
        "sqrt(gain,1)",
        "unknown",
        "gain/0",
        "-1e309+gain",
        "gain+" * 50 + "0",
    ],
)
def test_illegal_or_constant_utilities(bad):
    with pytest.raises(ResearchGitError):
        lock_allocation(program(bad))


@pytest.mark.parametrize("bad", [0.049, 1.1, None, True, float("nan")])
def test_invalid_fraction(bad):
    with pytest.raises(ResearchGitError):
        lock_allocation(program(fraction=bad))


def test_formula_identity_and_budget_are_pinned():
    original = lock_allocation(program("gain*1"))
    assert (
        lock_allocation(program(" ( gain * 1.0 ) "))["allocation_hash"]
        == original["allocation_hash"]
    )
    assert (
        lock_allocation(program("gain*1", 0.5))["allocation_hash"]
        != original["allocation_hash"]
    )
    pytest.importorskip("numpy")
    for field, new in [("fraction", 0.8), ("utility", "error")]:
        bad = deepcopy(original)
        bad["program"][field] = new
        with pytest.raises(ResearchGitError, match="hash"):
            execute_allocation(
                bad,
                groups=[],
                byte_budget=10,
                expected_allocation_hash=original["allocation_hash"],
            )


def test_discrete_tradeoff_replaces_expensive_shape_and_adds_new_detail():
    choices = [
        [variant(10, 14), variant(5, 12, fidelity=0.8)],
        [variant(5, 8, detail=1, focus=1)],
        [variant(2, 0)],
    ]
    result = run(choices, 10, "gain*fidelity+detail*focus")
    assert result["selected"] == [1, 0, -1]
    assert result["bytes"] == 10 and result["score"] == pytest.approx(18.6)
    assert (
        result["report_hash"]
        == run(deepcopy(choices), 10, "gain*fidelity+detail*focus")["report_hash"]
    )
    assert result.pop("report_hash") == digest(result)
    assert run(choices, 10, "gain*(1-detail)")["selected"] == [0, -1, -1]
    assert run(choices, 10, fraction=0.5)["selected"] == [1, -1, -1]


def test_exact_small_panels_match_exhaustive_search():
    rng = random.Random(7120)
    for _ in range(24):
        groups = [
            [
                variant(rng.randint(1, 10), rng.randint(-4, 20))
                for _ in range(rng.randint(1, 4))
            ]
            for _ in range(5)
        ]
        budget = rng.randint(1, 35)
        best = max(
            (sum(r["gain"] for r in picked), -sum(r["bytes"] for r in picked))
            for picked in product(*([variant(0, 0)] + variants for variants in groups))
            if sum(r["bytes"] for r in picked) <= budget
        )
        result = run(groups, budget)
        assert (result["score"], -result["bytes"]) == best


def test_marginal_allocation_dominated_ties_and_discrete_repair():
    # After a 6-byte purchase the fractional frontier points toward a
    # 5-byte shape. A 4-byte lower alternative must get another chance.
    groups = [[variant(1, -1)] for _ in range(130)]
    groups += [[variant(6, 20), variant(6, 19)], [variant(5, 12), variant(4, 6)]]
    result = run(groups, 10)
    assert result["method"] == "marginal"
    assert result["selected"] == [-1] * 130 + [0, 1]
    assert result["score"] == 26


def test_large_panel_respects_cost_and_keeps_best_representations():
    groups = [[variant(5, 10), variant(1, 9), variant(4, 8)] for _ in range(6000)]
    result = run(groups, 10000, fraction=0.75)
    assert result["bytes"] == result["budget"] == 7500
    assert result["selected"].count(0) == 375 and result["selected"].count(1) == 5625
    assert result["score"] == 6000 * 9 + 375


def test_protected_operators_and_zero_budget():
    one = variant(29, 2)
    expr = "max(0, gain/hidden)+abs(-edge)+sqrt(-error)+min(x,y)+log1p(area)"
    r = run([[one]], 100, expr, 0.29)
    assert r["score"] == pytest.approx(2e12 + 0.1 + math.log1p(100))
    assert r["bytes"] == 29
    assert run([], 4)["selected"] == []
    assert run([[one]], 0)["selected"] == [-1]


@pytest.mark.parametrize(
    "bad",
    [
        dict(focus=1.1),
        dict(bytes=True),
        dict(bytes=0),
        dict(x="0"),
        dict(y=-1),
        dict(gain=float("inf")),
        dict(gain=10**400),
        dict(area=-5),
        dict(hidden=float("nan")),
        dict(extra=2),
    ],
)
def test_bad_features(bad):
    with pytest.raises(ResearchGitError):
        run([[dict(variant(5, 1), **bad)]], 5)


def test_hash_binds_all_inputs_and_group_boundaries():
    np = pytest.importorskip("numpy")
    a, b = variant(5, 1), variant(3, 1)
    h = run([[a, b]], 5)["table_hash"]
    assert run([[a, dict(b, x=np.float64(0.1))]], 5)["table_hash"] == h
    assert run([[a, dict(b, x=0.2)]], 5)["table_hash"] != h
    assert run([[a], [b]], 5)["table_hash"] != h
    assert run([[b, a]], 5)["table_hash"] != h


def test_attempts_limited_and_malformed_diagnostics_never_dispatched():
    calls = []

    def respond(*args):
        calls.append(args)
        return "garbage"

    with pytest.raises(ResearchGitError, match="attempts exhausted"):
        invent_allocation(
            brief="compact", failures={"loss": 1}, prior=[], respond=respond, attempts=2
        )
    assert len(calls) == 2
    with pytest.raises(ResearchGitError):
        invent_allocation(
            brief="compact", failures={"loss": float("nan")}, prior=[], respond=respond
        )
    assert len(calls) == 2
