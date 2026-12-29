"""Cross-task reuse and actual effect from versioned development receipts."""

from copy import deepcopy
import json

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from tests.test_research_workflow import _repo
from xscientist.research_asset_contribution import evaluate_asset_contribution
from xscientist.research_asset_reuse import (
    design_asset_reuse,
    record_reuse_evidence,
    snapshot_asset_reuse,
)
from xscientist.research_git import ResearchGitError


def _task(i, x=0):
    return dict(source_hash=digest(i), domain="unseen", features=[x])


def _spec():
    return {
        "metric": "psnr_db",
        "direction": "maximize",
        "baseline": "control",
        "programs": {k: digest(k) for k in ("control", "general", "expert")},
        "feature_names": ["edge_fraction"],
        "examples": [
            {
                **_task(i, int(i >= 5)),
                "domain": "animals" if i < 5 else "cities",
                "scores": {"control": 21, "general": 22, "expert": 25 if i < 5 else 14},
            }
            for i in range(10)
        ],
    }


def test_cross_task_transfer_and_ablation_against_strong_control():
    spec = _spec()
    result = design_asset_reuse(spec, [_task(20), _task(21, 1)])
    plan = result["protocol"]
    first, second = plan["tasks"]
    assert first["selected"] == "expert" and first["global"] == "general"
    assert first["without"] == {"general": "expert", "expert": "general"}
    assert second["selected"] == "general" and second["without"]["general"] == "control"
    assert all(
        n["cross_domain"] and n["domain"] == "animals"
        for n in result["decisions"][digest(20)]["neighbors"]
    )
    scores = [
        dict(source_hash=digest(i), method=name, score=score)
        for i, values in [(20, [21, 22, 24]), (21, [22, 23, 18])]
        for name, score in zip(["control", "general", "expert"], values)
    ]
    report = evaluate_asset_contribution(
        plan, scores, expected_protocol_hash=plan["protocol_hash"]
    )
    assert report["vs_fixed"]["macro_delta"] == 2
    assert report["vs_global"]["macro_delta"] == 1
    expert = report["assets"]["expert"]
    assert expert["realized"]["macro_delta"] == 1
    assert expert["forced_vs_fixed"]["macro_delta"] == -0.5
    assert plan["context_hash"] == digest(
        {k: v for k, v in result.items() if k != "protocol"}
    )
    spec["examples"].reverse()
    assert design_asset_reuse(spec, [_task(20), _task(21, 1)]) == json.loads(
        json.dumps(result)
    )


def test_query_scaling_and_guard_are_independent_of_other_holdouts():
    spec = _spec()
    first = design_asset_reuse(spec, [_task(22)])
    extended = design_asset_reuse(spec, [_task(22), _task(23, 50)])
    assert first["decisions"][digest(22)] == extended["decisions"][digest(22)]
    row = extended["decisions"][digest(23)]
    assert row["selected"] == "control" and row["neighbors"] == []
    spec["examples"] = spec["examples"][:2]
    result = design_asset_reuse(spec, [_task(22, 1)], min_gain=1)
    assert result["decisions"][digest(22)]["selected"] == "control"
    assert result["global_rows"]["general"]["reason"] == "unstable_gain"
    spec["examples"] = spec["examples"][:1]
    assert (
        design_asset_reuse(spec, [_task(22)])["protocol"]["tasks"][0]["global"]
        == "control"
    )


def test_no_one_outlier_or_repeated_losses_can_establish_reuse():
    spec = _spec()
    for row, value in zip(spec["examples"], [100, 21.1, 21.1, 21.1, 12]):
        row["scores"]["expert"] = value
    local = design_asset_reuse(spec, [_task(22)])["decisions"][digest(22)]
    assert local["rows"]["expert"]["reason"] == "unstable_gain"
    assert local["selected"] == "general"
    for row, value in zip(spec["examples"], [30, 30, 30, 20, 20]):
        row["scores"]["expert"] = value
    local = design_asset_reuse(spec, [_task(22)])["decisions"][digest(22)]
    assert local["rows"]["expert"]["reason"] == "inconsistent_gain"


def test_loss_minimization_and_context_hash_bindings():
    spec = _spec()
    spec.update(metric="mae", direction="minimize")
    result = design_asset_reuse(spec, [_task(21, 1)])
    assert result["decisions"][digest(21)]["selected"] == "expert"
    original = result["protocol"]["protocol_hash"]
    for key in ("feature_names", "programs", "metric"):
        other = deepcopy(spec)
        other[key] = {
            "feature_names": ["texture"],
            "programs": {**spec["programs"], "expert": digest("v2")},
            "metric": "rmse",
        }[key]
        assert (
            design_asset_reuse(other, [_task(21, 1)])["protocol"]["protocol_hash"]
            != original
        )


@pytest.mark.parametrize(
    "bad",
    [
        [],
        [_task(20), _task(20)],
        [_task(3)],
        [dict(_task(20), scores={})],
        [dict(_task(20), features=[1, 2])],
        [_task(20, True)],
        [_task(20, float("nan"))],
        [dict(_task(20), domain="")],
    ],
)
def test_score_leakage_duplicate_sources_and_invalid_features_rejected(bad):
    with pytest.raises(ResearchGitError):
        design_asset_reuse(_spec(), bad)


@pytest.mark.parametrize(
    "kind",
    [
        "duplicate",
        "alias",
        "missing",
        "score",
        "extra",
        "threshold",
        "direction",
        "empty",
    ],
)
def test_invalid_development_batches_rejected(kind):
    spec = _spec()
    example = spec["examples"][0]
    if kind == "duplicate":
        spec["examples"].append(example)
    if kind == "alias":
        spec["programs"]["expert"] = spec["programs"]["general"]
    if kind == "missing":
        example["scores"].pop("expert")
    if kind == "score":
        example["scores"]["expert"] = float("inf")
    if kind == "extra":
        example["scores"]["unbound"] = 9
    if kind == "direction":
        spec["direction"] = "higher"
    if kind == "empty":
        spec["examples"] = []
    with pytest.raises(ResearchGitError):
        design_asset_reuse(
            spec, [_task(20)], min_gain=False if kind == "threshold" else 0
        )


def test_committed_disjoint_versioned_evidence_only(tmp_path):
    repo = _repo(tmp_path)
    first = _spec()
    second = deepcopy(first)
    first["examples"] = first["examples"][:5]
    second["examples"] = second["examples"][5:]
    a, b = [
        record_reuse_evidence(repo, batch)["evidence_id"] for batch in (first, second)
    ]

    def snapshot(*refs, task=20):
        return snapshot_asset_reuse(repo, evidence_ids=list(refs), tasks=[_task(task)])

    with pytest.raises(ResearchGitError, match="committed"):
        snapshot(a, b)
    repo.commit(stage="experiment", subject="Record independent paired trials")
    result = snapshot(a, b)
    assert result["protocol"]["tasks"][0]["selected"] == "expert"
    assert snapshot(b, a) == result
    assert result["provenance"]["head"] == repo.status()["head"]
    assert repo.status()["worktree_clean"]
    with pytest.raises(ResearchGitError, match="distinct evidence"):
        snapshot(a, a)
    with pytest.raises(ResearchGitError, match="previously used"):
        snapshot(a, task=7)
    changed = deepcopy(second)
    changed["programs"]["expert"] = digest("new")
    other = record_reuse_evidence(repo, changed)["evidence_id"]
    repo.commit(stage="experiment", subject="Change code")
    with pytest.raises(ResearchGitError, match="catalog"):
        snapshot(a, other)
    repo.record(
        "evidence",
        {"result": "Correct trial metadata."},
        state="completed",
        relations=[{"type": "supersedes", "target": a}],
    )
    repo.commit(stage="evidence", subject="Supersede trial")
    with pytest.raises(ResearchGitError, match="active committed"):
        snapshot(a)


def test_threshold_is_strict_for_decimal_scores():
    spec = _spec()
    for row in spec["examples"]:
        row["scores"].update(control=21.9, expert=22.1)
    plan = design_asset_reuse(spec, [_task(20)], min_gain=0.2)
    assert plan["decisions"][digest(20)]["selected"] == "control"
    assert plan["global_rows"]["expert"]["min_leave_one_out_gain"] == 0.2
