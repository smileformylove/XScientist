"""Replay semantic policies against committed ARA batches and unscored tasks."""

from copy import deepcopy
import json

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from tests.test_research_asset_reuse import _task
from tests.test_research_incremental_reuse import _prepare
from tests.test_research_net_reuse import _delivery, _objective
from tests.test_research_workflow import _repo
from xscientist.research_asset_reuse import record_reuse_evidence, snapshot_asset_reuse
from xscientist.research_counterfactual_trajectory import (
    evaluate_counterfactual_trajectory,
    lock_counterfactual_trajectory,
)
from xscientist.research_git import ResearchGitError
from xscientist.research_net_reuse import net_reuse_batch, net_score
from xscientist.research_semantic_reuse import audit_semantic_reuse, lock_semantic_reuse


def _row(i, edge, **delivered):
    return dict(
        _task(i, edge),
        outcomes=dict(n1=_delivery(), expert=_delivery(**delivered)),
    )


@pytest.fixture(scope="module")
def history(tmp_path_factory):
    repo = _repo(tmp_path_factory.mktemp("semantic"))
    obj = _objective()

    def record(rows):
        batch = net_reuse_batch(
            obj,
            baseline="n1",
            programs={m: digest(m) for m in ("n1", "expert")},
            feature_names=["edge"],
            examples=rows,
        )
        evidence = record_reuse_evidence(repo, batch)
        repo.commit(stage="experiment", subject="Record delivered outcomes")
        return evidence["evidence_id"]

    # Opposite evidence at exactly the target feature value, in the same repo.
    # Its sources are exposed, but the batch is not part of this policy's fit.
    record([_row(i, 1, visual=0, code=0) for i in range(100, 106)])
    tasks = [_task(i, 1) for i in range(20, 24)]
    refs, examples, snapshots, plans = [], [], [], []
    for rows in (
        [_row(i, 0, failed=True, cost=4) for i in range(6)],
        [_row(i, 1, bytes=75) for i in range(6, 12)],
    ):
        refs.append(record(rows))
        examples.extend(rows)
        snap = snapshot_asset_reuse(
            repo, evidence_ids=refs, tasks=tasks, adaptive_risk=True
        )
        snapshots.append(snap)
        plans.append(
            lock_semantic_reuse(
                obj,
                snap,
                expected_hash=snap["protocol"]["protocol_hash"],
                examples=examples,
                tasks=tasks,
            )
        )

    ctx = dict(
        obj=obj,
        snapshots=snapshots,
        expected_hashes=[s["protocol"]["protocol_hash"] for s in snapshots],
        plans=plans,
        expected_plan_hashes=[p["plan_hash"] for p in plans],
        examples=examples,
        tasks=tasks,
    )
    trajectory = lock_counterfactual_trajectory(**ctx)
    audit = dict(
        obj=obj,
        trajectory=trajectory,
        expected_trajectory_hash=trajectory["trajectory_hash"],
        holdouts=[
            _row(20, 1, bytes=75),
            _row(21, 1, bytes=75),
            _row(22, 1, failed=True, cost=4),
            _row(23, 1, bytes=75, code=0.25, visual=0.25),
        ],
    )
    return repo, refs, json.loads(json.dumps(ctx)), json.loads(json.dumps(audit))


def test_unselected_evidence_cannot_train_or_be_reused_for_evaluation(history):
    repo, refs, ctx, _ = history
    first, last = ctx["plans"]
    assert [p["calibration"]["sources"] for p in (first, last)] == [6, 12]
    for query in ctx["tasks"]:
        key = query["source_hash"]
        assert not first["decisions"][key]["neighbors"]
        assert first["decisions"][key]["selected"] == "n1"
        assert last["decisions"][key]["selected"] == "expert"
        assert set(last["decisions"][key]["neighbors"]) == {
            digest(i) for i in range(6, 12)
        }
    with pytest.raises(ResearchGitError, match="previously used source"):
        snapshot_asset_reuse(repo, evidence_ids=refs, tasks=[_task(100, 1)])
    assert last == lock_semantic_reuse(
        ctx["obj"],
        ctx["snapshots"][-1],
        expected_hash=ctx["expected_hashes"][-1],
        examples=ctx["examples"][::-1],
        tasks=ctx["tasks"],
    )


def test_trajectory_replays_realized_gains_including_fallback_cost(history):
    _, _, ctx, audit = history
    evaluation = evaluate_counterfactual_trajectory(**audit)
    first, last = evaluation["rounds"]
    assert first["routing"]["selected"]["false_rejections"] == 2
    assert last["routing"]["selected"]["harmful_reuse"] == 2
    # Two size improvements (+0.5 each), a failed retry (-0.1) and the
    # smaller delivery whose two semantic scores both declined (-0.5).
    assert last["vs_previous"]["macro_delta"] == pytest.approx(0.1)
    for p, checkpoint in zip(ctx["plans"], evaluation["rounds"]):
        result = audit_semantic_reuse(
            ctx["obj"], p, expected_plan_hash=p["plan_hash"], holdouts=audit["holdouts"]
        )
        assert checkpoint["audit_hash"] == result["counterfactual_hash"]
        assert checkpoint["routing"] == result["routing"]
        assert checkpoint["semantic_policy"] == p["calibration"]["chosen"]
        semantic = result["semantic_audit"]
        assert checkpoint["semantic_audit"] == {
            k: v for k, v in semantic.items() if k != "by_source"
        }
        assert checkpoint["vs_strict"]["macro_delta"] == pytest.approx(
            semantic["vs_strict"]["mean_net_delta"]
        )
        assert not result["scientific_promotion_allowed"]
    assert not evaluation["scientific_promotion_allowed"]


def test_failed_deliveries_do_not_trigger_holdout_refitting(history):
    audit = deepcopy(history[-1])
    for row in audit["holdouts"]:
        row["outcomes"]["expert"] = _delivery(cost=4, failed=True)
    report = evaluate_counterfactual_trajectory(**audit)
    assert report["rounds"][-1]["routing"]["selected"]["harmful_reuse"] == 4
    assert report["vs_first"]["macro_delta"] == pytest.approx(-0.1)
    assert not report["supported_vs_first"] and not report["monotone"]
    assert audit["trajectory"] == history[-1]["trajectory"]


def test_same_net_score_cannot_hide_semantic_substitution(history):
    _, _, ctx, _ = history
    changed = deepcopy(ctx)
    y = changed["examples"][-1]["outcomes"]["expert"]
    before = net_score(ctx["obj"], y)
    y.update(code=0.5, visual=1)
    assert net_score(ctx["obj"], y) == before
    with pytest.raises(ResearchGitError, match="development evidence"):
        lock_counterfactual_trajectory(**changed)


@pytest.mark.parametrize("change", ["exposed", "order", "strict"])
def test_frozen_trajectory_rejects_contamination_and_policy_edits(history, change):
    audit = deepcopy(history[-1])
    if change == "exposed":
        audit["holdouts"][0]["source_hash"] = digest(6)
    elif change == "order":
        audit["holdouts"].reverse()
    else:
        route = audit["trajectory"]["plans"][-1]["decisions"][digest(20)]
        route["strict"] = "n1" if route["strict"] == "expert" else "expert"
    with pytest.raises(ResearchGitError):
        evaluate_counterfactual_trajectory(**audit)


def test_releasing_one_asset_cannot_subsidize_displacing_a_better_route(tmp_path):
    def sample(i, edge, a, c):
        return dict(
            _task(i, edge),
            outcomes=dict(n1=_delivery(), prior=_delivery(psnr=21), a=a, c=c),
        )

    # In the first neighborhood, two large wins make A look appealing.
    # Its four proposed switches actually earn +0.5 each versus the baseline,
    # losing 0.5 each against the strict choice. C wins in another neighborhood.
    weak = _delivery(psnr=19)
    small = _delivery(psnr=20.5)
    large = _delivery(psnr=23)
    noisy = _delivery(psnr=23, visual=0.74)
    examples = [sample(i, 0, small if i < 4 else noisy, weak) for i in range(6)]
    examples.extend(
        sample(i, 1, weak, large if i < 11 else noisy) for i in range(6, 12)
    )
    ctx = _prepare(tmp_path, examples, [_task(20), _task(21, 1)])
    plan = lock_semantic_reuse(**ctx)
    a, c = (plan["decisions"][digest(i)] for i in (20, 21))
    assert a["strict"] == c["strict"] == "prior"
    assert a["candidates"]["a"]["strict_reason"] == "semantic_risk"
    assert c["candidates"]["c"]["strict_reason"] == "semantic_risk"
    assert plan["calibration"]["chosen"]["allow_release"] == ["c"]
    assert a["selected"] == "prior"
    assert c["selected"] == "c"
    report = audit_semantic_reuse(
        ctx["obj"],
        plan,
        expected_plan_hash=plan["plan_hash"],
        holdouts=[sample(20, 0, small, weak), sample(21, 1, weak, large)],
    )
    assert report["vs_baseline"]["macro_delta"] == pytest.approx(2)
    assert report["semantic_audit"]["vs_strict"]["mean_net_delta"] == pytest.approx(1)
