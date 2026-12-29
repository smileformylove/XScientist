"""Forced performance, policy effects and realized use on matched holdouts."""

import json

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from xscientist.research_asset_contribution import (
    evaluate_asset_contribution,
    lock_asset_contribution,
)
from xscientist.research_git import ResearchGitError


def _trial():
    spec = {
        "metric": "psnr_db",
        "direction": "maximize",
        "learning_sources": [digest("train")],
        "assets": ["specialist", "unused"],
        "tasks": [],
    }
    scores = []
    for i, (chosen, specialist_score) in enumerate(
        [("specialist", 22.0), ("baseline", 19.0), ("baseline", 20.0)]
    ):
        source = digest(i)
        spec["tasks"].append(
            {
                "source_hash": source,
                "fixed": "baseline",
                "global": "specialist",
                "selected": chosen,
                "without": {"specialist": "baseline", "unused": chosen},
            }
        )
        for method, value in (
            ("baseline", 20),
            ("specialist", specialist_score),
            ("unused", 17),
        ):
            scores.append({"source_hash": source, "method": method, "score": value})
    return spec, scores


def _evaluate(spec, scores):
    plan = lock_asset_contribution(spec)
    return evaluate_asset_contribution(
        plan, scores, expected_protocol_hash=plan["protocol_hash"]
    )


def test_paired_effects_keep_distinct_denominators_and_forced_harm():
    result = _evaluate(*_trial())
    assert result["vs_fixed"]["macro_delta"] == pytest.approx(2 / 3)
    assert result["vs_global"]["macro_delta"] == pytest.approx(1 / 3)
    used, unused = result["assets"]["specialist"], result["assets"]["unused"]
    assert used["selected_count"] == 1 and used["selected_sources"] == [digest(0)]
    assert used["realized"] == used["removal"]
    assert used["removal"]["macro_delta"] == pytest.approx(2 / 3)
    assert used["on_selected"]["macro_delta"] == 2
    assert used["on_selected"]["loo_min"] is None
    forced = used["forced_vs_fixed"]
    assert (forced["wins"], forced["ties"], forced["losses"]) == (1, 1, 1)
    assert forced["worst_source_hash"] == digest(1)
    assert unused["selected_count"] == 0
    assert unused["on_selected"] is None
    assert unused["forced_vs_fixed"]["macro_delta"] == -3
    assert unused["realized"]["macro_delta"] == 0
    assert unused["removal"]["ties"] == 3


def test_lower_is_better_and_indirect_reroutes_are_separate():
    spec, scores = _trial()
    spec.update(metric="loss", direction="minimize")
    spec["tasks"][1]["without"]["unused"] = "specialist"
    result = _evaluate(spec, scores)
    assert result["vs_fixed"]["macro_delta"] == pytest.approx(-2 / 3)
    unused = result["assets"]["unused"]
    assert unused["indirect_reroutes"] == [digest(1)]
    assert unused["realized"]["ties"] == 3
    assert unused["removal"]["macro_delta"] == pytest.approx(-1 / 3)
    assert unused["forced_vs_fixed"]["wins"] == 3


def test_baseline_can_be_an_asset_without_double_counting():
    spec, scores = _trial()
    spec["assets"].append("baseline")
    for task in spec["tasks"]:
        task["without"]["baseline"] = "specialist"
    baseline = _evaluate(spec, scores)["assets"]["baseline"]
    assert baseline["selected_count"] == 2
    assert baseline["forced_vs_fixed"]["ties"] == 3
    assert baseline["removal"]["macro_delta"] == pytest.approx(1 / 3)
    assert baseline["on_selected"]["macro_delta"] == 0.5


def test_external_pin_and_order_independent_score_replay():
    spec, scores = _trial()
    spec["context_hash"] = digest("history-and-policy")
    plan = lock_asset_contribution(spec)
    pinned = plan["protocol_hash"]
    assert pinned == digest({k: v for k, v in plan.items() if k != "protocol_hash"})
    spec["tasks"][0]["selected"] = "baseline"
    result = evaluate_asset_contribution(plan, scores, expected_protocol_hash=pinned)
    assert result == evaluate_asset_contribution(
        json.loads(json.dumps(plan)), scores[::-1], expected_protocol_hash=pinned
    )
    assert result["report_hash"] == digest(
        {k: v for k, v in result.items() if k != "report_hash"}
    )
    relocked = lock_asset_contribution(spec)
    for changed in (
        relocked,
        dict(plan, direction="minimize"),
        dict(plan, context_hash=digest("different")),
        dict(plan, protocol_kind="wrong"),
        dict(plan, protocol_hash=digest("other")),
    ):
        with pytest.raises(ResearchGitError):
            evaluate_asset_contribution(changed, scores, expected_protocol_hash=pinned)


@pytest.mark.parametrize(
    "change",
    [
        lambda p: p.update(tasks=[]),
        lambda p: p["tasks"].append(p["tasks"][0]),
        lambda p: p["tasks"][0].update(score=1),
        lambda p: p["tasks"][0].update(source_hash=[]),
        lambda p: p["tasks"][0].update(fixed=0),
        lambda p: p["tasks"][0].update(selected="unknown"),
        lambda p: p["tasks"][0].update({"global": "unknown"}),
        lambda p: p["tasks"][0]["without"].update(specialist="specialist"),
        lambda p: p["tasks"][0]["without"].update(unused="unknown"),
        lambda p: p["tasks"][0]["without"].pop("unused"),
        lambda p: p["tasks"][0]["without"].update(extra="baseline"),
        lambda p: p.update(assets=[]),
        lambda p: p["assets"].append("specialist"),
        lambda p: p.update(direction="higher"),
        lambda p: p.update(metric="accuracy\n"),
        lambda p: p.update(context_hash="stale"),
        lambda p: p["learning_sources"].append(digest(1)),
        lambda p: p["learning_sources"].append(digest("train")),
    ],
)
def test_invalid_routes_or_learning_exposure(change):
    spec, _ = _trial()
    change(spec)
    with pytest.raises(ResearchGitError):
        lock_asset_contribution(spec)


@pytest.mark.parametrize(
    "change",
    [
        lambda s: s.pop(),
        lambda s: s.append(s[0]),
        lambda s: s[1].update(s[0]),
        lambda s: s[1].update(method="unknown"),
        lambda s: s[1].update(method=[]),
        lambda s: s[1].update(source_hash=digest("train")),
        lambda s: s[1].update(score=True),
        lambda s: s[1].update(score=float("inf")),
        lambda s: s[1].update(score=float("nan")),
        lambda s: s[1].update(score=2**53),
        lambda s: s[1].update(secondary_score=0),
    ],
)
def test_require_exact_score_matrix(change):
    spec, scores = _trial()
    change(scores)
    with pytest.raises(ResearchGitError):
        _evaluate(spec, scores)
