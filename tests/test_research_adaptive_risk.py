"""Adaptive reuse fits each asset only from neighboring out-of-fold errors."""

from copy import deepcopy

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from tests.test_research_asset_reuse import _growth, _repin, _spec, _task
from tests.test_research_reuse_risk import _trial
from tests.test_research_transfer_guard import _audit
from tests.test_research_workflow import _repo
from xscientist.research_adaptive_risk import fit_calibration
from xscientist.research_asset_reuse import (
    _gain,
    _neighborhood,
    design_asset_reuse,
    record_reuse_evidence,
    snapshot_asset_reuse,
)
from xscientist.research_git import ResearchGitError


def _route(spec, x=0, **options):
    result = design_asset_reuse(spec, [_task(50, x)], adaptive_risk=True, **options)
    return result["decisions"][digest(50)]["guard"]


def test_feature_local_calibration_can_restore_a_rejected_specialist():
    spec = _spec()
    for r in spec["examples"][5:]:
        r["scores"]["expert"] = 13.5
    fixed = design_asset_reuse(spec, [_task(50)], risk_policy=True)
    assert fixed["decisions"][digest(50)]["selected"] == "general"
    first, second = _route(spec), _route(spec, 1)
    assert first["selected"] == "expert" and second["selected"] == "general"
    good, bad = (v["candidates"]["expert"] for v in (first, second))
    assert good["calibration"]["status"] == bad["calibration"]["status"] == "learned"
    assert good["gain_weight"] > 1 > bad["gain_weight"]
    assert good["loss_weight"] < 1.5 < bad["loss_weight"]
    general = first["candidates"]["general"]
    assert (general["gain_weight"], general["loss_weight"]) == (1, 1.5)
    assert good["utility"] == pytest.approx(
        good["gain_weight"] * good["rejection_cost"]
        - good["loss_weight"] * good["expected_loss"]
    )
    spec["examples"].reverse()
    assert _route(spec) == first
    # Unrelated query profiles and domain labels must not influence training.
    tasks = [dict(_task(50), domain="other"), _task(51, 999)]
    result = design_asset_reuse(spec, tasks, adaptive_risk=True)
    assert result["decisions"][digest(50)]["guard"] == first


@pytest.mark.parametrize("direction", ["maximize", "minimize"])
def test_overprediction_can_reject_a_previously_eligible_asset(direction):
    spec = _trial([3.1, 3.1, -1, -1, 0], direction)
    fixed = design_asset_reuse(spec, [_task(50)], risk_policy=True)
    assert fixed["decisions"][digest(50)]["selected"] == "expert"
    audit = _route(spec)
    assert audit["selected"] == "control"
    row = audit["candidates"]["expert"]
    assert row["score"] < 0 < row["raw_score"]
    assert row["calibration"]["missed_gain"] > 0
    assert row["calibration"]["accepted_loss"] > 0


def test_held_source_cannot_enter_prediction_through_prior_or_scales():
    spec = _spec()
    rows = spec["examples"]

    def fit():
        gains = {
            r["source_hash"]: {"expert": _gain(spec, r, "expert", "control")}
            for r in rows
        }
        return fit_calibration(rows, gains, 0, _neighborhood)

    before = fit()
    rows[0]["scores"]["expert"] = -10000
    after = fit()
    assert before[digest(0)] == after[digest(0)]
    assert before[digest(1)] != after[digest(1)]
    # Removing the sole observation at a different feature level makes the
    # training feature constant, leaving the held profile unsupported.
    for r in rows[1:]:
        r["features"] = [1]
    assert digest(0) not in fit()


def test_calibration_is_reproducible_under_each_asset_removal():
    spec = _spec()
    for removed, audit in _route(spec)["without"].items():
        reduced = deepcopy(spec)
        del reduced["programs"][removed]
        for r in reduced["examples"]:
            del r["scores"][removed]
        rerun = _route(reduced)
        del rerun["without"]
        assert audit == rerun


def test_fallback_and_strict_margin():
    for values, status in (
        ([1], "sparse_folds"),
        ([1, 1], "sparse_folds"),
        ([0] * 5, "insufficient_signal"),
    ):
        candidate = _route(_trial(values))["candidates"]["expert"]
        assert candidate["calibration"]["status"] == status
        assert (candidate["gain_weight"], candidate["loss_weight"]) == (1, 1.5)
    spec = _trial([0.2] * 6)
    assert _route(spec, min_gain=0.2)["selected"] == "control"
    assert _route(spec, min_gain=0.199)["selected"] == "expert"
    assert _route(spec, x=90)["reason"] == "insufficient_neighbors"
    assert _route(spec)["candidates"]["expert"]["calibration"]["folds"] == 6


def test_exclusive_opt_in_and_legacy_hash():
    spec = _spec()
    for flag in ("risk_policy", "guard_negative_transfer"):
        with pytest.raises(ResearchGitError, match="mutually exclusive"):
            _route(spec, **{flag: True})
    with pytest.raises(ResearchGitError, match="boolean"):
        design_asset_reuse(spec, [_task(50)], adaptive_risk=1)
    with pytest.raises(ResearchGitError):
        design_asset_reuse(spec, [dict(_task(50), scores={})], adaptive_risk=True)
    old = design_asset_reuse(spec, [_task(50), _task(51, 1)], risk_policy=True)
    assert (
        old["protocol"]["protocol_hash"]
        == "sha256:3c71b472b7dc0148309cf467c2e97e4dcdc788f97ed38fd7c6b8672743c27c0b"
    )


def test_policy_audit_growth_and_tamper_checks(tmp_path):
    repo = _repo(tmp_path)
    spec = _spec()
    refs = [
        record_reuse_evidence(repo, dict(spec, examples=rows))["evidence_id"]
        for rows in (spec["examples"][:5], spec["examples"][5:])
    ]
    repo.commit(stage="experiment", subject="Calibrate source-disjoint forecasts")

    def snapshot(ids=refs, **options):
        return snapshot_asset_reuse(
            repo, evidence_ids=ids, tasks=[_task(50)], **options
        )

    scores = [
        dict(source_hash=digest(50), method=k, score=v)
        for k, v in (("control", 1), ("general", 2), ("expert", 3))
    ]
    adaptive = snapshot(adaptive_risk=True)
    early = snapshot(refs[:1], adaptive_risk=True)
    assert _growth(early, adaptive, scores)["later_learning_sources"] == 10
    for incumbent in (
        snapshot(),
        snapshot(guard_negative_transfer=True),
        snapshot(risk_policy=True),
    ):
        assert _audit(incumbent, adaptive, scores)["sources"] == 1
        with pytest.raises(ResearchGitError):
            _audit(adaptive, incumbent, scores)
    with pytest.raises(ResearchGitError):
        _growth(early, incumbent, scores)
    relabeled = deepcopy(incumbent)
    relabeled["policy"] = adaptive["policy"]
    _repin(relabeled)
    with pytest.raises(ResearchGitError, match="calibration"):
        _audit(incumbent, relabeled, scores)
    corrupted = deepcopy(adaptive)
    guard = corrupted["decisions"][digest(50)]["guard"]
    guard["without"]["general"]["candidates"]["expert"]["gain_weight"] = 0.8
    _repin(corrupted)
    with pytest.raises(ResearchGitError, match="calibration"):
        _audit(incumbent, corrupted, scores)
    adaptive["policy"]["adaptive_version"] = "unknown"
    _repin(adaptive)
    with pytest.raises(ResearchGitError):
        _audit(incumbent, adaptive, scores)
