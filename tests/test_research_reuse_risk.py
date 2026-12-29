"""Paired risk estimates use only development outcomes and input distances."""

from copy import deepcopy

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from tests.test_research_asset_reuse import _growth, _repin, _spec, _task
from tests.test_research_workflow import _repo
from xscientist.research_asset_reuse import (
    design_asset_reuse,
    record_reuse_evidence,
    snapshot_asset_reuse,
)
from xscientist.research_git import ResearchGitError
from xscientist.research_transfer_guard import audit_transfer_guard


def _trial(values, direction="maximize"):
    spec = _spec()
    spec["direction"] = direction
    del spec["programs"]["general"]
    sign = 1 if direction == "maximize" else -1
    spec["examples"] = [
        dict(_task(i), scores=dict(control=0, expert=sign * v))
        for i, v in enumerate(values)
    ]
    return spec


def _decision(spec, *, x=0, min_gain=0):
    result = design_asset_reuse(
        spec, [_task(100, x)], min_gain=min_gain, risk_policy=True
    )
    return result["decisions"][digest(100)]["guard"]


@pytest.mark.parametrize("direction", ["maximize", "minimize"])
def test_magnitude_can_support_transfer_despite_a_minority_of_wins(direction):
    spec = _trial([6, 6, -1, -1, -1], direction)
    risk = _decision(spec)
    assert risk["pooled"] == risk["proposed"] == "control"
    assert risk["reason"] == "prefer_local" and risk["selected"] == "expert"
    method = risk["candidates"]["expert"]
    assert method["rejection_cost"] == 2.4
    assert method["expected_loss"] == 0.6
    assert method["mean_gain"] == 1.8 and method["utility"] == 1.5
    assert method["score"] == 0.375
    assert method["forgone_gain"] == 0
    assert risk["candidates"]["control"]["forgone_gain"] == 0.6
    assert _decision(spec, min_gain=0.375)["selected"] == "control"


def test_outlier_local_harm_and_no_neighbors_retain_fixed():
    unstable = _decision(_trial([40, 1, 1, 1, -2]))
    assert unstable["reason"] == "unstable_gain" and unstable["selected"] == "control"
    assert unstable["candidates"]["expert"]["score"] == 0
    assert unstable["candidates"]["expert"]["forgone_gain"] == 8.6
    harmful = _trial([-1] * 5 + [20] * 11)
    for row in harmful["examples"][5:]:
        row["features"] = [1]
    decision = _decision(harmful)
    assert decision["pooled"] == "expert" and decision["selected"] == "control"
    assert decision["candidates"]["expert"]["utility"] > 0
    assert decision["reason"] == "local_downside"
    far = _decision(harmful, x=90)
    assert far["reason"] == "insufficient_neighbors" and far["selected"] == "control"
    assert _decision(_trial([10]))["candidates"]["expert"]["score"] is None


def test_shrinkage_counts_each_source_once_and_recomputes_removals():
    spec = _spec()
    decision = _decision(spec)
    assert decision["local_weight"] == decision["background_sources"] == 5
    candidate = decision["candidates"]["expert"]
    assert candidate["mean_gain"] == (5 * 4 - 7) / 6
    assert candidate["score"] == (4 * 4 - 1.5 * 7) / 5
    assert decision["selected"] == "expert"
    assert decision["without"]["expert"]["reason"] == "prefer_global"
    assert decision["candidates"]["general"]["forgone_gain"] > 0
    assert decision["without"]["expert"]["candidates"]["general"]["forgone_gain"] == 0
    for method, audit in decision["without"].items():
        reduced = deepcopy(spec)
        del reduced["programs"][method]
        for row in reduced["examples"]:
            del row["scores"][method]
        independent = _decision(reduced)
        independent.pop("without")
        assert independent == audit
    spec["examples"].reverse()
    assert _decision(spec) == decision


def test_ties_and_input_only_policy_are_deterministic_and_legacy_hashes_stay_fixed():
    spec = _trial([1] * 5 + [-4])
    assert _decision(spec)["local_weight"] == 6
    assert _decision(spec)["selected"] == "control"
    with pytest.raises(ResearchGitError):
        design_asset_reuse(spec, [dict(_task(100), scores={})], risk_policy=True)
    with pytest.raises(ResearchGitError, match="previously used"):
        design_asset_reuse(spec, [_task(0)], risk_policy=True)
    with pytest.raises(ResearchGitError, match="boolean"):
        design_asset_reuse(spec, [_task(100)], risk_policy=1)
    with pytest.raises(ResearchGitError, match="mutually exclusive"):
        design_asset_reuse(
            spec, [_task(100)], risk_policy=True, guard_negative_transfer=True
        )
    plan = design_asset_reuse(
        _spec(),
        [_task(20), _task(21, 1)],
        guard_negative_transfer=True,
        risk_policy=False,
    )
    assert (
        plan["protocol"]["protocol_hash"]
        == "sha256:eefe809e9cfe68e971bca22bf5954f841be55f7fe3aed884cc132a17d5cf05f6"
    )


def test_risk_snapshots_support_growth_and_paired_audit(tmp_path):
    repo = _repo(tmp_path)
    spec = _trial([6, 6, -1, -1, -1])
    ids = [
        record_reuse_evidence(repo, dict(spec, examples=examples))["evidence_id"]
        for examples in (spec["examples"][:3], spec["examples"][3:])
    ]
    repo.commit(stage="experiment", subject="Evaluate a specialist with downside")

    def snapshot(refs, **options):
        return snapshot_asset_reuse(
            repo, evidence_ids=refs, tasks=[_task(20)], **options
        )

    scores = [
        dict(source_hash=digest(20), method=m, score=v)
        for m, v in (("control", 10), ("expert", 8))
    ]

    def audit(first, second):
        return audit_transfer_guard(
            first,
            second,
            scores,
            plain_hash=first["protocol"]["protocol_hash"],
            guarded_hash=second["protocol"]["protocol_hash"],
        )

    plain = snapshot(ids)
    v2 = snapshot(ids, guard_negative_transfer=True)
    risk = snapshot(ids, risk_policy=True)
    assert risk["policy"]["risk_version"] == "v1.1"
    for other in (plain, v2):
        report = audit(other, risk)
        assert report["vs_plain"]["macro_delta"] == -2
        assert report["by_reason"]["prefer_local"]["changed_routes"] == 1
        assert report["scientific_promotion_allowed"] is False
        with pytest.raises(ResearchGitError):
            audit(risk, other)
    earlier = snapshot(ids[:1], risk_policy=True)
    assert _growth(earlier, risk, scores)["later_learning_sources"] == 5
    with pytest.raises(ResearchGitError, match="identical"):
        _growth(earlier, v2, scores)
    missing = deepcopy(v2)
    missing["decisions"][digest(20)]["guard"] = None
    _repin(missing)
    with pytest.raises(ResearchGitError, match="guard"):
        audit(missing, risk)
    inconsistent = deepcopy(risk)
    guard = inconsistent["decisions"][digest(20)]["guard"]
    guard["without"]["expert"]["selected"] = "expert"
    _repin(inconsistent)
    with pytest.raises(ResearchGitError, match="removal"):
        audit(v2, inconsistent)
    risk["policy"]["risk_version"] = "v1"
    _repin(risk)
    audit(plain, risk)
    with pytest.raises(ResearchGitError, match="identical"):
        _growth(earlier, risk, scores)
    risk["policy"]["risk_version"] = "other"
    _repin(risk)
    with pytest.raises(ResearchGitError):
        audit(plain, risk)


def test_exact_distance_weights_do_not_admit_a_threshold_tie():
    spec = _trial([0.5, 0.5, 3.6, 3.6])
    for r in spec["examples"][2:]:
        r["features"] = [1]
    # Distances 0.5 and 1.5 give weights 4/5 and 4/13.
    risk = _decision(spec, x=0.25, min_gain=1)
    assert risk["candidates"]["expert"]["score"] == 1
    assert risk["selected"] == "control"
    assert _decision(spec, x=0.25, min_gain=0.999)["selected"] == "expert"
