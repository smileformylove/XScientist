"""Separate route changes, actual paired gains and fixed-baseline crossings."""

from copy import deepcopy

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from tests.test_research_asset_reuse import _close_rivals, _repin, _task
from tests.test_research_workflow import _repo
from xscientist.research_asset_reuse import record_reuse_evidence, snapshot_asset_reuse
from xscientist.research_git import ResearchGitError
from xscientist.research_transfer_guard import audit_transfer_guard


def _case(tmp_path, minimize=False):
    repo = _repo(tmp_path)
    batch = _close_rivals()
    sign = -1 if minimize else 1
    if minimize:
        batch["direction"] = "minimize"
        for row in batch["examples"]:
            row["scores"] = {m: -v for m, v in row["scores"].items()}
    eid = record_reuse_evidence(repo, batch)["evidence_id"]
    repo.commit(stage="experiment", subject="Trial with close local and pooled scores")
    tasks = [_task(i, int(i == 25)) for i in range(20, 26)]
    snapshots = [
        snapshot_asset_reuse(
            repo,
            evidence_ids=[eid],
            tasks=tasks,
            guard_negative_transfer=flag,
            min_gain=0.1,
        )
        for flag in (False, True)
    ]
    # Two crossings, two partial changes, one changed tie, one unchanged route.
    pairs = [(19, 20), (23, 20), (18, 19), (23, 22), (20, 20), (25, 21)]
    scores = [
        dict(source_hash=t["source_hash"], method=m, score=sign * v)
        for t, (expert, general) in zip(tasks, pairs)
        for m, v in (("control", 20), ("expert", expert), ("general", general))
    ]
    return *snapshots, scores


@pytest.fixture(scope="module")
def cohort(tmp_path_factory):
    return _case(tmp_path_factory.mktemp("guard"))


def _audit(plain, guarded, scores):
    return audit_transfer_guard(
        plain,
        guarded,
        scores,
        plain_hash=plain["protocol"]["protocol_hash"],
        guarded_hash=guarded["protocol"]["protocol_hash"],
    )


def test_counts_crossings_and_reports_all_reasons(cohort):
    plain, guarded, scores = cohort
    result = _audit(*cohort)
    assert result == _audit(plain, guarded, scores[::-1])
    assert result["changed_routes"] == 5 and result["sources"] == 6
    assert result["losses_averted"] == result["wins_forgone"] == 1
    pair = result["vs_plain"]
    assert (pair["wins"], pair["losses"], pair["ties"]) == (2, 2, 2)
    assert pair["macro_delta"] == -2 / 6
    reasons = result["by_reason"]
    assert reasons["matches_global"]["changed_routes"] == 0
    rejected = reasons["vs_global_unstable_gain"]
    assert rejected["sources"] == rejected["changed_routes"] == 5
    assert rejected["wins_forgone"] == rejected["losses_averted"] == 1
    assert rejected["vs_plain"]["macro_delta"] == -2 / 5
    assert not result["scientific_promotion_allowed"]
    assert result.pop("report_hash") == digest(result)


def test_cost_direction_has_same_paired_effects(tmp_path, cohort):
    benefit = _audit(*cohort)
    cost = _audit(*_case(tmp_path, minimize=True))
    assert cost["direction"] == "minimize"
    assert cost["vs_plain"] == benefit["vs_plain"]
    assert cost["by_reason"] == benefit["by_reason"]


def test_does_not_count_rounding_noise_or_equal_scores_as_benefits(cohort):
    plain, guarded, scores = deepcopy(cohort)
    for row in scores:
        row["score"] = -1e-13 if row["method"] == "expert" else 0
    result = _audit(plain, guarded, scores)
    assert result["changed_routes"] == 5
    assert result["vs_plain"]["ties"] == 6
    assert result["losses_averted"] == result["wins_forgone"] == 0


def test_no_mixed_up_arms_untrusted_pins_or_partial_scores(cohort):
    plain, guarded, scores = deepcopy(cohort)
    for a, b in [(plain, plain), (guarded, guarded), (guarded, plain)]:
        with pytest.raises(ResearchGitError):
            _audit(a, b, scores)
    for bad in [scores[:-1], scores[:-1] + scores[:1]]:
        with pytest.raises(ResearchGitError):
            _audit(plain, guarded, bad)
    with pytest.raises(ResearchGitError, match="pinned"):
        audit_transfer_guard(
            *cohort,
            plain_hash=digest(0),
            guarded_hash=guarded["protocol"]["protocol_hash"],
        )
    guarded["decisions"][digest(20)]["guard"]["reason"] = "tampered"
    with pytest.raises(ResearchGitError, match="context hash"):
        _audit(plain, guarded, scores)


@pytest.mark.parametrize(
    "field",
    [
        "task",
        "evidence",
        "program",
        "learning",
        "scores",
        "threshold",
        "global",
        "audit",
    ],
)
def test_refuses_incomparable_but_individually_pinned_arms(cohort, field):
    plain, guarded, scores = deepcopy(cohort)
    if field == "task":
        guarded["tasks_hash"] = digest("revised inputs")
    elif field == "evidence":
        guarded["provenance"]["evidence_ids"] = ["rso-0123456789abcdef"]
    elif field == "program":
        guarded["settings"]["programs"]["expert"] = digest("new code")
    elif field == "learning":
        guarded["protocol"]["learning_sources"].pop()
    elif field == "scores":
        guarded["examples_hash"] = digest("changed measurements")
    elif field == "threshold":
        guarded["policy"]["min_gain"] = 0.01
    elif field == "global":
        guarded["protocol"]["tasks"][0]["global"] = "expert"
        guarded["decisions"][digest(20)]["global"] = "expert"
        guarded["decisions"][digest(20)]["guard"]["pooled"] = "expert"
    else:
        guarded["decisions"][digest(20)].pop("guard")
    _repin(guarded)
    with pytest.raises(ResearchGitError):
        _audit(plain, guarded, scores)
