"""Committed paired net gains, source-excluded calibration and recovery audit."""

from copy import deepcopy
from fractions import Fraction
import json

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from tests.test_research_asset_reuse import _task
from tests.test_research_net_reuse import _delivery, _objective
from tests.test_research_workflow import _repo
from xscientist.research_asset_reuse import record_reuse_evidence, snapshot_asset_reuse
from xscientist.research_git import ResearchGitError
from xscientist.research_incremental_reuse import (
    _calibrate,
    audit_incremental_reuse,
    lock_incremental_reuse,
)
from xscientist.research_net_reuse import net_reuse_batch


def _row(i, x, delta, *, base=20):
    return dict(
        _task(i, x),
        outcomes=dict(
            n1=_delivery(psnr=base),
            expert=_delivery(psnr=base + delta),
            foil=_delivery(psnr=base - 1),
        ),
    )


def _prepare(directory, examples, tasks, min_gain=0):
    obj = _objective()
    repo = _repo(directory)
    batch = net_reuse_batch(
        obj,
        baseline="n1",
        programs={m: digest(m) for m in examples[0]["outcomes"]},
        feature_names=["edge"],
        examples=examples,
    )
    eid = record_reuse_evidence(repo, batch)["evidence_id"]
    repo.commit(stage="experiment", subject="Record delivered paired utility")
    snapshot = snapshot_asset_reuse(
        repo, evidence_ids=[eid], tasks=tasks, min_gain=min_gain, adaptive_risk=True
    )
    return dict(
        obj=obj,
        snapshot=snapshot,
        examples=examples,
        tasks=tasks,
        expected_hash=snapshot["protocol"]["protocol_hash"],
    )


@pytest.fixture(scope="module")
def panel(tmp_path_factory):
    # Negative background overwhelms the earlier policy despite reliable local
    # gains. Vary the difficulty substantially within both feature groups.
    examples = [_row(i, i // 6, 0.2 if i < 6 else -5, base=10 + i) for i in range(12)]
    tasks = [_task(20), _task(21), _task(22, 1), _task(23, 100), _task(24, 1)]
    context = _prepare(tmp_path_factory.mktemp("uplift"), examples, tasks)
    holdouts = [
        _row(20, 0, 1),
        _row(21, 0, -0.5),
        _row(22, 1, -1),
        _row(23, 100, 2),
        _row(24, 1, 0),
    ]
    holdouts[0]["outcomes"]["expert"].update(bytes=50, visual=0.25)
    plan = lock_incremental_reuse(**context)
    audit = dict(
        obj=context["obj"],
        plan=plan,
        expected_plan_hash=plan["plan_hash"],
        holdouts=holdouts,
    )
    return json.loads(json.dumps([context, audit]))


def test_paired_uplift_overrides_only_supported_abstentions(panel):
    context, audit = panel
    plan = audit["plan"]
    assert plan == lock_incremental_reuse(
        **dict(context, examples=context["examples"][::-1])
    )
    decisions = plan["decisions"]
    recovered = decisions[digest(20)]
    assert recovered["incumbent"] == "n1"
    assert recovered["selected"] == "expert"
    assert recovered["reason"] == "recover_abstention"
    assert len(recovered["neighbors"]) == 6
    expert = recovered["candidates"]["expert"]
    assert expert["mean_gain"] == expert["expected_upside"] == 0.2
    assert expert["uncertainty"] == expert["expected_loss"] == 0
    assert decisions[digest(22)]["selected"] == "n1"
    assert decisions[digest(22)]["candidates"]["expert"]["mean_gain"] == -5
    assert decisions[digest(23)]["selected"] == "n1"
    assert decisions[digest(23)]["candidates"]["expert"]["mean_gain"] is None
    calibration = plan["calibration"]["expert"]
    assert calibration["development_error"]["mae"] == 0
    assert all(t["accepted"] == 6 for t in calibration["trials"])
    assert plan["calibration"]["foil"]["premium"] is None


def test_realized_changes_charge_losses_and_report_independent_component_regressions(
    panel,
):
    _, audit = panel
    result = audit_incremental_reuse(**audit)
    assert result["vs_baseline"] == result["vs_incumbent"]
    assert result["vs_incumbent"]["macro_delta"] == 0.2
    assert result["components"]["visual"]["macro_delta"] == -0.1
    assert result["components_vs_incumbent"]["bytes"]["macro_delta"] == 10
    routing = result["routing"]
    assert routing["incumbent"]["false_rejections"] == 2
    assert routing["selected"]["false_rejections"] == 1
    assert routing["selected"]["missed_gain"] == 2
    assert routing["selected"]["blocked_losses"] == 1
    assert routing["by_source"][digest(20)] == dict(
        selected_gain=1.5, incumbent_gain=0, best_alternative_gain=1.5
    )
    assert routing["selected"]["harmful_reuse"] == routing["introduced_harm"] == 1
    assert routing["selected"]["effective_reuse"] == routing["recovered"] == 1
    assert routing["changed"] == 2
    assert result["forecast_error"]["expert"]["predictions"] == 4
    assert result["forecast_error"]["expert"]["mae"] == pytest.approx(2.75)
    assert result["scientific_promotion_allowed"] is False
    report_hash = result.pop("report_hash")
    assert report_hash == digest(result)


def test_pairs_replay_and_require_input_only_tasks(panel):
    context, _ = panel
    changes = deepcopy(context)
    changes["examples"][0]["outcomes"]["expert"]["psnr"] += 1
    with pytest.raises(ResearchGitError, match="replay"):
        lock_incremental_reuse(**changes)
    for key, value in [
        ("expected_hash", digest("wrong")),
        ("tasks", list(reversed(context["tasks"]))),
        ("tasks", [_task(1)]),
        ("tasks", [dict(_task(99), scores={})]),
        ("obj", _objective(byte_cap=101)),
    ]:
        with pytest.raises(ResearchGitError):
            lock_incremental_reuse(**{**context, key: value})


def test_raw_component_changes_repin_even_when_committed_utility_cancels(panel):
    context, audit = deepcopy(panel)
    context["examples"][0]["outcomes"]["expert"].update(code=0.5, visual=1)
    changed = lock_incremental_reuse(**context)
    assert changed["decisions"] == audit["plan"]["decisions"]
    assert changed["plan_hash"] != audit["expected_plan_hash"]


def test_audit_rejects_route_or_evaluation_swaps(panel):
    _, audit = deepcopy(panel)
    for key, value in [
        ("expected_plan_hash", digest("wrong")),
        ("holdouts", audit["holdouts"][::-1]),
        ("holdouts", audit["holdouts"][:-1]),
        ("obj", _objective(cost_cap=8)),
    ]:
        with pytest.raises(ResearchGitError):
            audit_incremental_reuse(**{**audit, key: value})
    audit["plan"]["decisions"][digest(20)]["selected"] = "n1"
    with pytest.raises(ResearchGitError, match="plan hash"):
        audit_incremental_reuse(**audit)


@pytest.mark.parametrize(
    "deltas,threshold,reason",
    [
        ([0.2] * 6, 0.2, "below_margin"),
        ([0, 0, 0, 0, 1], 0, "unstable_gain"),
        ([1, 1, -0.9], 0, "unsupported_calibration"),
    ],
)
def test_decimal_margins_outliers_and_unsupported_folds_abstain(
    tmp_path, deltas, threshold, reason
):
    examples = [_row(i, 0, x) for i, x in enumerate(deltas)]
    plan = lock_incremental_reuse(
        **_prepare(tmp_path, examples, [_task(20)], threshold)
    )
    decision = plan["decisions"][digest(20)]
    assert decision["candidates"]["expert"]["reason"] == reason
    assert decision["selected"] == "n1"


def test_incumbent_is_retained_and_calibration_omits_own_label(tmp_path):
    examples = [_row(i, 0, x) for i, x in enumerate([1, 1, 1, 1, 1, 4])]
    plan = lock_incremental_reuse(**_prepare(tmp_path, examples, [_task(20)]))
    decision = plan["decisions"][digest(20)]
    assert decision["selected"] == decision["incumbent"] == "expert"
    assert decision["reason"] == "retain_incumbent"
    assert decision["candidates"]["expert"]["uncertainty"] == 0.5
    # Five residuals of +0.6 and one of -3 when each excludes itself.
    assert plan["calibration"]["expert"]["development_error"]["mae"] == pytest.approx(1)


def test_calibration_relaxes_a_costly_penalty_on_source_excluded_predictions():
    values = dict(enumerate(map(Fraction, [1, 1, 1, 1, -1.5])))
    folds = {s: {k: Fraction(1) for k in values if k != s} for s in values}
    result = _calibrate(folds, values, Fraction(0))
    assert result["premium"] == 0.5
    # The highest penalty rejects all useful cases but accepts the one loss.
    assert [t["accepted"] for t in result["trials"]] == [5, 5, 1]
    assert result["trials"][1]["worst_deleted_excess"] == 1.5
