"""Final-delivery calibration with fixed, synthetic paired ARA records."""

import json
from copy import deepcopy

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from tests.test_research_asset_reuse import _task
from tests.test_research_incremental_reuse import _prepare
from tests.test_research_net_reuse import _delivery, _objective
from xscientist.research_git import ResearchGitError
from xscientist.research_joint_reuse import audit_joint_reuse, lock_joint_reuse
from xscientist.research_semantic_reuse import (
    _risk,
    audit_semantic_reuse,
    lock_semantic_reuse,
)


def _row(i, x, psnr_gain, visual, **changes):
    return dict(
        _task(i, x),
        outcomes=dict(
            n1=_delivery(),
            expert=_delivery(psnr=20 + psnr_gain, visual=visual, **changes),
        ),
    )


@pytest.fixture(scope="module")
def history(tmp_path_factory):
    # A safe region, an occasional semantic miss, and a second region where
    # visual wins on other sources mask two costly losses in the mean.
    train = [_row(i, 0, 0.8, 0.75) for i in range(6)]
    train += [_row(i, 1, 1, 0.65 if i == 6 else 0.75) for i in range(6, 12)]
    train += [_row(12, 2, 0.2, 0), _row(13, 2.01, 0.2, 0)]
    train += [_row(i, 2, 1, 1) for i in range(14, 18)]
    tasks = [_task(60, 0), _task(61, 1), _task(62, 2), _task(63, 100)]
    ctx = _prepare(tmp_path_factory.mktemp("paired"), train, tasks)
    plan = lock_semantic_reuse(**ctx)
    outcomes = [
        _row(60, 0, 1, 0.75),
        _row(61, 1, 0.3, 0.75),
        _row(62, 2, 0, 0.75, failed=True, cost=4),
        _row(63, 100, 50, 1),
    ]
    audit = dict(
        obj=ctx["obj"],
        plan=plan,
        expected_plan_hash=plan["plan_hash"],
        holdouts=outcomes,
    )
    return ctx, lock_joint_reuse(**ctx), json.loads(json.dumps(audit))


def test_disjoint_sources_can_support_release_and_guard_against_hidden_losses(history):
    _, strict, args = history
    plan = args["plan"]
    fit = plan["calibration"]
    assert fit["strict_plan_hash"] == strict["plan_hash"]
    assert fit["chosen"]["allow_release"] == ["expert"]
    assert all(
        d["strict"] == strict["decisions"][s]["selected"]
        for s, d in plan["decisions"].items()
    )
    chosen = next(t for t in fit["trials"] if t["premium"] == fit["chosen"]["premium"])
    assert chosen["supported"] and chosen["worst_deleted_delta"] > 0
    assert chosen["harmful_reuse"] < fit["strict_metrics"]["harmful_reuse"]
    assert chosen["false_rejections"] < fit["strict_metrics"]["false_rejections"]
    assert not chosen["regressions"]
    decisions = plan["decisions"]
    assert decisions[digest(60)]["reason"] == "retain_strict"
    rescue = decisions[digest(61)]
    assert rescue["reason"] == "release_semantic_veto"
    assert rescue["strict"] == "n1" and rescue["selected"] == "expert"
    pred = rescue["candidates"]["expert"]
    assert pred["strict_reason"] == "semantic_risk"
    assert pred["semantic_risk"]["clean_wins"] == 5
    assert pred["semantic_risk"]["visual"]["probability"] == pytest.approx(1 / 6)
    guarded = decisions[digest(62)]
    candidate = guarded["candidates"]["expert"]
    assert candidate["components"]["visual"] > 0
    assert candidate["semantic_risk"]["visual"]["expected_drop"] == pytest.approx(0.15)
    assert candidate["reason"] == "semantic_downside"
    assert guarded["strict"] == "expert" and guarded["selected"] == "n1"
    distant = decisions[digest(63)]
    assert distant["selected"] == "n1"
    assert distant["candidates"]["expert"]["semantic_risk"] is None


def test_fallback_cost_counts_and_failed_releases_are_not_erased(history):
    _, strict, args = history
    original = deepcopy(args)
    report = audit_semantic_reuse(**args)
    assert report.pop("report_hash") == digest(report)
    assert not report["scientific_promotion_allowed"]
    assert (
        report["costs"]["strict"]
        == audit_joint_reuse(
            **dict(args, plan=strict, expected_plan_hash=strict["plan_hash"])
        )["costs"]["selected"]
    )
    summary = report["semantic_audit"]
    assert summary["semantic_veto"]["recovered"] == 1
    assert summary["vs_strict"]["prevented_harm"] == 1
    assert summary["vs_strict"]["mean_net_delta"] == pytest.approx(0.1)
    assert original == args
    original["holdouts"][1]["outcomes"]["expert"] = _delivery(code=0.25, failed=True)
    observed = audit_semantic_reuse(**original)["semantic_audit"]
    assert observed["semantic_veto"]["recovered"] == 0
    assert observed["vs_strict"]["introduced_harm"] == 1
    assert observed["vs_strict"]["code_regressions"] == 1
    assert original["plan"] == args["plan"]


def test_sparse_or_systematically_damaged_semantics_cannot_authorize_a_release(
    tmp_path,
):
    train = [_row(i, 0, 12, 0) for i in range(6)]
    plan = lock_semantic_reuse(**_prepare(tmp_path, train, [_task(99)]))
    assert plan["calibration"]["chosen"] is None
    decision = plan["decisions"][digest(99)]
    assert decision["selected"] == decision["strict"] == "n1"
    assert decision["candidates"]["expert"]["semantic_risk"]["clean_wins"] == 0


def test_minimum_local_gain_must_survive_best_source_removal():
    effects = {
        s: dict(a=dict(gain=g, components=dict(code=0, visual=0)))
        for s, g in enumerate([0.2, 0.2, 4.0])
    }
    local = dict.fromkeys(effects, 1)
    at_margin = _risk(local, effects, "a", _objective()["weights"], 0.2)
    assert not at_margin["clears_margin"]
    assert at_margin["local_gain_floor"] == 0.2


def test_control_and_calibrated_pins_cannot_be_swapped(history):
    ctx, strict, args = deepcopy(history)
    with pytest.raises(ResearchGitError, match="semantic"):
        audit_semantic_reuse(
            **dict(args, plan=strict, expected_plan_hash=strict["plan_hash"])
        )
    with pytest.raises(ResearchGitError, match="joint"):
        audit_joint_reuse(**args)
    args["plan"]["calibration"]["chosen"]["premium"] = 0
    with pytest.raises(ResearchGitError, match="hash"):
        audit_semantic_reuse(**args)
    ctx["obj"] = _objective(context_hash=digest("other experiment"))
    with pytest.raises(ResearchGitError):
        lock_semantic_reuse(**ctx)


def test_price_responds_to_paired_delivery_returns(tmp_path):
    def fit(name, gain):
        stable = [_row(i, 0, 1, 0.75) for i in range(6)]
        noisy = [_row(i, 1, gain, 0.35 if i == 6 else 0.75) for i in range(6, 12)]
        ctx = _prepare(tmp_path / name, stable + noisy, [_task(99, 1)])
        return lock_semantic_reuse(**ctx)

    small = fit("small", 0.4)
    large = fit("large", 1.0)
    small_risk = small["decisions"][digest(99)]["candidates"]["expert"]
    large_risk = large["decisions"][digest(99)]["candidates"]["expert"]
    # Identical features and semantic drops. The useful price depends on
    # the measured surplus after accounting for those drops.
    assert (
        small_risk["semantic_risk"]["visual"] == large_risk["semantic_risk"]["visual"]
    )
    assert (
        small["calibration"]["chosen"]["premium"]
        < large["calibration"]["chosen"]["premium"]
    )
    assert (
        small["calibration"]["strict_plan_hash"]
        != large["calibration"]["strict_plan_hash"]
    )
