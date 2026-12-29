"""Paired full-catalog calibration, safety vetoes and frozen holdout replay."""

from copy import deepcopy
import json

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from tests.test_research_asset_reuse import _task
from tests.test_research_incremental_reuse import _prepare
from tests.test_research_net_reuse import _delivery, _objective
from xscientist.research_counterfactual_reuse import (
    audit_counterfactual_reuse,
    lock_counterfactual_reuse,
)
from xscientist.research_git import ResearchGitError
from xscientist.research_incremental_reuse import lock_incremental_reuse


def _row(i, x=0, **changes):
    # The expensive catalog leader has higher net but worse semantics. Vary
    # absolute difficulty to distinguish within-source gains from raw scores.
    ref = _delivery(psnr=10 + i)
    compact = dict(ref, bytes=75, psnr=10 + i + (1 if x == 0 else -1))
    return dict(
        _task(i, x),
        outcomes=dict(
            n1=ref,
            compact=dict(compact, **changes),
            leader=dict(ref, psnr=15 + i, visual=0),
        ),
    )


@pytest.fixture(scope="module")
def panel(tmp_path_factory):
    examples = [_row(i, i // 6) for i in range(12)]
    tasks = [_task(20), _task(21), _task(22, 1), _task(23, 100)]
    ctx = _prepare(tmp_path_factory.mktemp("paired"), examples, tasks)
    plan = lock_counterfactual_reuse(**ctx)
    held = [_row(20), _row(21, psnr=30), _row(22, 1, psnr=33), _row(23, 100)]
    held[0]["outcomes"]["leader"].update(psnr=31)
    audit = dict(
        obj=ctx["obj"], plan=plan, expected_plan_hash=plan["plan_hash"], holdouts=held
    )
    return json.loads(json.dumps([ctx, audit]))


def test_route_can_replace_higher_net_asset_when_quality_would_fall(panel):
    ctx, audit = panel
    plan = audit["plan"]
    assert lock_incremental_reuse(**ctx)["plan_hash"] == plan["incremental_hash"]
    assert plan == lock_counterfactual_reuse(
        **dict(ctx, examples=ctx["examples"][::-1])
    )
    d = plan["decisions"]
    q = d[digest(20)]
    assert q["selected"] == "compact"
    assert q["incumbent"] == q["incremental"] == "leader"
    leader = q["candidates"]["leader"]
    assert leader["mean_gain"] == 4.25
    assert leader["components"]["visual"] == -0.75
    assert leader["reason"] == "predicted_tradeoff"
    compact = q["candidates"]["compact"]
    assert compact["mean_gain"] == 1.5
    assert compact["components"]["psnr"] == 1
    assert compact["components"]["bytes"] == 25
    assert compact["joint_probability"] == 1
    assert len(q["neighbors"]) == 6
    assert d[digest(22)]["selected"] == "n1"
    distant = d[digest(23)]
    assert distant["selected"] == "n1"
    assert all(
        c["reason"] == "insufficient_neighbors" for c in distant["candidates"].values()
    )
    assert plan["calibration"]["development_error"]["compact"]["mae"] == 0


def test_counterfactuals_include_never_selected_actions_and_forecast_error(panel):
    _, audit = panel
    result = audit_counterfactual_reuse(**audit)
    assert result["vs_baseline"]["macro_delta"] == 0.25
    assert result["components"]["bytes"]["macro_delta"] == 12.5
    routing = result["routing"]
    assert routing["joint_opportunities"] == 2
    assert routing["selected"]["joint_wins"] == 1
    assert routing["selected"]["joint_false_rejections"] == 1
    assert routing["selected"]["false_rejections"] == 2
    assert routing["selected"]["harmful_reuse"] == 1
    assert routing["introduced_harm"] == 1
    assert routing["incremental"]["joint_wins"] == 0
    assert routing["selected"]["mean_regret"] > 0
    assert result["vs_incremental"] == result["vs_incumbent"]
    assert result["forecast_error"]["leader"]["predictions"] == 3
    assert result["forecast_error"]["leader"]["mae"] == pytest.approx(4 / 3)
    assert result["forecast_error"]["compact"]["joint_brier"] == pytest.approx(2 / 3)
    row = result["by_source"][digest(22)]
    assert row["selected_gain"] == 0
    assert row["best_alternative_gain"] == 4.25
    assert row["alternatives"]["compact"]["joint"]
    assert not row["alternatives"]["leader"]["joint"]
    assert not result["scientific_promotion_allowed"]
    assert result.pop("report_hash") == digest(result)


def test_controls_replay_and_bind_even_canceling_components(panel):
    ctx, audit = deepcopy(panel)
    # Same net, but a newly impaired subject should trigger the quality veto.
    for r in ctx["examples"]:
        r["outcomes"]["compact"].update(visual=0.5, code=1)
    changed = lock_counterfactual_reuse(**ctx)
    assert changed["plan_hash"] != audit["plan"]["plan_hash"]
    assert changed["decisions"][digest(20)]["selected"] == "n1"
    ctx["examples"][0]["outcomes"]["compact"]["bytes"] -= 1
    with pytest.raises(ResearchGitError, match="replay"):
        lock_counterfactual_reuse(**ctx)


def test_lock_rejects_observed_tasks_or_wrong_provenance(panel):
    ctx, _ = panel
    for key, value in [
        ("tasks", [_task(1)]),
        ("tasks", [dict(_task(20), outcomes={})]),
        ("tasks", ctx["tasks"][::-1]),
        ("expected_hash", digest("different")),
        ("obj", _objective(byte_cap=1024)),
    ]:
        with pytest.raises(ResearchGitError):
            lock_counterfactual_reuse(**dict(ctx, **{key: value}))


def test_pins_cover_all_arms_evaluation_order_and_unselected_forecasts(panel):
    _, audit = deepcopy(panel)
    for key, value in [
        ("expected_plan_hash", digest("different")),
        ("holdouts", audit["holdouts"][::-1]),
        ("holdouts", audit["holdouts"][:1]),
        ("obj", _objective(cost_cap=1_000)),
    ]:
        with pytest.raises(ResearchGitError):
            audit_counterfactual_reuse(**dict(audit, **{key: value}))
    bad = deepcopy(audit)
    del bad["holdouts"][0]["outcomes"]["leader"]
    with pytest.raises(ResearchGitError):
        audit_counterfactual_reuse(**bad)
    audit["plan"]["decisions"][digest(20)]["candidates"]["leader"]["components"][
        "code"
    ] = 1
    with pytest.raises(ResearchGitError, match="plan hash"):
        audit_counterfactual_reuse(**audit)


def test_no_component_can_buy_permission_to_harm_another(tmp_path):
    rows = [_row(i, bytes=100) for i in range(6)]
    for i, row in enumerate(rows):
        y = row["outcomes"]
        y.update(
            structural=_delivery(psnr=11 + i, bytes=75, ssim=0.49),
            visual=_delivery(psnr=11 + i, bytes=75, visual=0.65),
            coded=_delivery(psnr=11 + i, bytes=75, code=0.7),
            noisy=_delivery(psnr=9.99 + i, bytes=50),
        )
    plan = lock_counterfactual_reuse(**_prepare(tmp_path, rows, [_task(20)]))
    d = plan["decisions"][digest(20)]
    for candidate in d["candidates"].values():
        assert candidate["mean_gain"] > 0
        assert candidate["reason"] == "predicted_tradeoff"
    assert d["selected"] == "n1"


def test_positive_marginals_do_not_create_a_joint_success(tmp_path):
    rows = [
        _row(i, **({"code": 0.5, "visual": 1} if i % 2 else {"code": 1, "visual": 0.5}))
        for i in range(6)
    ]
    plan = lock_counterfactual_reuse(**_prepare(tmp_path, rows, [_task(20)]))
    e = plan["decisions"][digest(20)]["candidates"]["compact"]
    assert e["mean_gain"] == 1.5
    assert e["joint_probability"] == 0
    assert e["components"]["code"] == e["components"]["visual"] == 0
    assert e["reason"] == "insufficient_joint_support"


def test_one_outlier_does_not_prove_generalization(tmp_path):
    rows = [_row(i, bytes=100 if i else 75) for i in range(6)]
    plan = lock_counterfactual_reuse(**_prepare(tmp_path, rows, [_task(20)]))
    assert plan["calibration"]["chosen"] is None
    assert plan["decisions"][digest(20)]["selected"] == "n1"


def test_calibration_scores_held_sources_without_using_their_own_labels(tmp_path):
    # Each positive has just one other success to support it in its own fold.
    rows = [_row(i, bytes=100 if i >= 2 else 75) for i in range(6)]
    plan = lock_counterfactual_reuse(**_prepare(tmp_path, rows, [_task(20)]))
    assert all(r["joint_wins"] == 0 for r in plan["calibration"]["trials"])
    d = plan["decisions"][digest(20)]
    assert d["candidates"]["compact"]["reason"] == "unsupported_calibration"
    assert d["selected"] == "n1"
