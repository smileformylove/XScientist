"""Joint development prices and independent counterfactual evaluation."""

from copy import deepcopy
from fractions import Fraction
import json

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from tests.test_research_asset_reuse import _task
from tests.test_research_incremental_reuse import _prepare, _row
from tests.test_research_net_reuse import _delivery, _objective
from xscientist.research_counterfactual_reuse import (
    audit_counterfactual_reuse,
    lock_counterfactual_reuse,
)
from xscientist.research_counterfactual_trajectory import (
    evaluate_counterfactual_trajectory,
    lock_counterfactual_trajectory,
)
from xscientist.research_git import ResearchGitError
from xscientist.research_joint_reuse import (
    _calibrate,
    _costs,
    _effects,
    _project,
    _weights,
    audit_joint_reuse,
    lock_joint_reuse,
)


def _sample(i, x, d, **changes):
    # The high-scoring foil consistently loses visual recognition in training.
    return dict(
        _task(i, x),
        outcomes=dict(
            n1=_delivery(bytes=90),
            expert=_delivery(psnr=20 + d, bytes=80, **changes),
            foil=_delivery(psnr=25, visual=0, bytes=90),
        ),
    )


@pytest.fixture(scope="module")
def panel(tmp_path_factory):
    examples = [_sample(i, i // 6, 1 if i < 6 else -1, ssim=0.49) for i in range(12)]
    tasks = [_task(20), _task(21), _task(22, 1), _task(23, 100)]
    ctx = _prepare(tmp_path_factory.mktemp("joint"), examples, tasks)
    plan = lock_joint_reuse(**ctx)
    held = [
        _sample(20, 0, 1),
        _sample(21, 0, -2),
        _sample(22, 1, 2),
        _sample(23, 100, -1),
    ]
    for j, r in enumerate(held):
        r["outcomes"]["foil"] = _delivery(bytes=90, psnr=21 if j < 3 else 19)
    audit = dict(
        obj=ctx["obj"], plan=plan, expected_plan_hash=plan["plan_hash"], holdouts=held
    )
    return json.loads(json.dumps([ctx, audit]))


def test_recover_a_small_nonsemantic_tradeoff_and_veto_semantic_loss(panel):
    ctx, audit = panel
    plan = audit["plan"]
    assert plan == lock_joint_reuse(**dict(ctx, examples=ctx["examples"][::-1]))
    old = lock_counterfactual_reuse(**ctx)
    assert old["decisions"][digest(20)]["selected"] == "n1"
    assert plan["incremental_hash"] == old["incremental_hash"]
    first = plan["decisions"][digest(20)]
    assert first["selected"] == "expert" and first["incremental"] == "foil"
    assert first["candidates"]["foil"]["reason"] == "semantic_risk"
    candidate = first["candidates"]["expert"]
    assert candidate["expected_rejection_cost"] == pytest.approx(1.1)
    assert candidate["expected_degradation"] == pytest.approx(0.1)
    assert candidate["joint_probability"] == 0
    far = plan["decisions"][digest(23)]
    assert far["selected"] == "n1"
    assert all(
        r["reason"] == "insufficient_neighbors" for r in far["candidates"].values()
    )
    with pytest.raises(ResearchGitError, match="joint reuse cost plan"):
        audit_joint_reuse(**dict(audit, plan=old, expected_plan_hash=old["plan_hash"]))


def test_costs_count_each_source_once_and_keep_original_audit(panel):
    _, args = panel
    report = audit_joint_reuse(**args)
    regular = audit_counterfactual_reuse(**args)
    assert report["counterfactual_hash"] == regular["report_hash"]
    assert report["vs_incremental"] == regular["vs_incremental"]
    assert report["routing"]["selected"]["false_rejections"] == 1
    assert report["routing"]["selected"]["harmful_reuse"] == 1
    c = report["costs"]["selected"]
    assert c["false_rejection"] == pytest.approx(4.4)
    assert c["wrong_choice"] == pytest.approx(1)
    assert c["harm"] == pytest.approx(1.8)
    assert c["degradation"] == pytest.approx(2)
    assert c["loss"] == pytest.approx(9.2)
    for arm in ("selected", "incumbent", "incremental", "baseline"):
        metrics = report["costs"][arm]
        assert metrics["loss"] + metrics["avoided"] == pytest.approx(7.8)
    assert report["costs"]["baseline"]["avoided"] == 0
    assert not report["scientific_promotion_allowed"]
    assert report.pop("report_hash") == digest(report)


def _fit(ds, margin=0):
    settings = dict(
        baseline="n1",
        programs={m: digest(m) for m in ("n1", "expert", "foil")},
        feature_names=["edge"],
    )
    obj = _objective()
    examples = [_row(j, 0, d) for j, d in enumerate(ds)]
    batch = _project(obj, settings, examples)
    threshold = Fraction(str(margin))
    effects, gains = _effects(batch, examples, threshold)
    return _calibrate(
        batch["examples"], effects, gains, "n1", threshold, _costs(obj, effects, margin)
    )


@pytest.mark.parametrize(
    "deltas,expected",
    [
        ([2] * 6 + [-2], (1, 2)),
        ([1] * 8 + [-3], (1, 1)),
        ([1] * 11 + [-4.9], (2, 2)),
    ],
)
def test_prices_change_with_observed_missed_gains_and_transfer_losses(deltas, expected):
    fit = _fit(deltas)
    policy = fit["chosen"]
    assert (policy["rejection_weight"], policy["transfer_weight"]) == expected
    trials = fit["trials"]
    assert len(set(r["accepted"] for r in trials)) > 1
    # Different prediction prices still face one fixed opportunity budget.
    for trial in trials:
        assert trial["loss"] + trial["avoided"] == pytest.approx(
            sum(max(x, 0) for x in deltas)
        )
    best = next(r for r in trials if all(policy[k] == r[k] for k in policy))
    assert best["worst_deleted"] > 0 and best["worst_deleted_net"] > 0


def test_held_source_never_sponsors_its_own_activation():
    # With two wins, each held winner has only one positive remaining.
    # Both are needed locally to survive removing the best observation.
    fit = _fit([1, 1, 0, 0, 0, 0])
    assert fit["chosen"] is None
    assert all(r["avoided"] == 0 and r["false_rejection"] == 2 for r in fit["trials"])
    assert _fit([1] * 11 + [-5])["chosen"] is None
    assert _fit([0.2] * 6, margin=0.2)["chosen"] is None


def test_pool_uses_only_the_other_training_sources_and_requires_local_support():
    train = [_task(i) for i in range(6)]
    local = {digest(i): Fraction(1, 2) for i in range(2)}
    mixed = _weights(local, train, True)
    assert digest(6) not in mixed
    assert mixed == {**local, **{digest(i): Fraction(1, 4) for i in range(2, 6)}}
    single = {digest(0): Fraction(1)}
    assert _weights(single, train, True) == single
    assert _weights(local, train, False) == local


def test_one_point_can_never_authorize_a_transfer(tmp_path):
    examples = [_row(i, 0, 12 if not i else 0) for i in range(6)]
    plan = lock_joint_reuse(**_prepare(tmp_path, examples, [_task(20)]))
    assert plan["calibration"]["chosen"] is None
    assert plan["decisions"][digest(20)]["selected"] == "n1"


@pytest.mark.parametrize(
    "key", ["objective", "order", "snapshot", "source", "unmeasured"]
)
def test_anchor_validation_and_input_only_tasks(panel, key):
    ctx, _ = deepcopy(panel)
    if key == "objective":
        ctx["obj"] = _objective(byte_cap=1000)
    elif key == "order":
        ctx["tasks"].reverse()
    elif key == "snapshot":
        ctx["expected_hash"] = digest("other")
    elif key == "source":
        ctx["tasks"][0]["outcomes"] = {}
    else:
        del ctx["examples"][0]["outcomes"]["foil"]
    with pytest.raises(ResearchGitError):
        lock_joint_reuse(**ctx)


@pytest.mark.parametrize(
    "key", ["pin", "order", "outcome", "objective", "price", "decision"]
)
def test_holdout_validation_and_plan_pin(panel, key):
    _, args = deepcopy(panel)
    if key == "pin":
        args["expected_plan_hash"] = digest("other")
    elif key == "order":
        args["holdouts"].reverse()
    elif key == "outcome":
        del args["holdouts"][0]["outcomes"]["foil"]
    elif key == "objective":
        args["obj"] = _objective(byte_cap=1000)
    elif key == "price":
        args["plan"]["calibration"]["chosen"]["transfer_weight"] = 999
    else:
        args["plan"]["decisions"][digest(20)]["selected"] = "foil"
    with pytest.raises(ResearchGitError):
        audit_joint_reuse(**args)


def test_growing_history_replays_on_the_generic_trajectory(panel, tmp_path):
    ctx, args = panel
    earlier = _prepare(tmp_path, ctx["examples"][:6], ctx["tasks"])
    plans = [lock_joint_reuse(**earlier), args["plan"]]
    trajectory = lock_counterfactual_trajectory(
        ctx["obj"],
        [earlier["snapshot"], ctx["snapshot"]],
        expected_hashes=[earlier["expected_hash"], ctx["expected_hash"]],
        examples=ctx["examples"],
        tasks=ctx["tasks"],
        plans=plans,
        expected_plan_hashes=[p["plan_hash"] for p in plans],
    )
    evaluation = evaluate_counterfactual_trajectory(
        ctx["obj"],
        trajectory,
        expected_trajectory_hash=trajectory["trajectory_hash"],
        holdouts=args["holdouts"],
    )
    assert (
        evaluation["rounds"][-1]["audit_hash"]
        == audit_joint_reuse(**args)["counterfactual_hash"]
    )
