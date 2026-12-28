"""Audit real two-case skill statistics and exercise repeated-case safeguards."""

import json
import shutil
from collections import Counter

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from tests.test_research_workflow import _delegate, _repo
from tests.test_skill_auto_workflow import _DOMAIN, _TASK, _select_pair
from xscientist import research_cli
from xscientist.research_git import ResearchGitError
from xscientist.research_workflow import run_research_workflow
from xscientist.skill_library import SkillLibrary, _Snapshot
from xscientist.skill_statistics import (
    _identity,
    _stratum,
    aggregate_skill_contributions,
)


@pytest.mark.skipif(shutil.which("git") is None, reason="Git is required")
def test_replay_two_real_tasks_with_opposite_completion_directions(
    tmp_path, monkeypatch, capsys
):
    repo = _repo(tmp_path)
    library = SkillLibrary(repo)
    selected = _select_pair(library)
    inspect = selected["inspect-calibration"]["version_ref"]
    execute = selected["execute-calibration"]["version_ref"]
    target = repo.record("evidence", {"summary": "private reference"}).object_id

    def respond(role, _prompt, request):
        if role == "coordinator":
            if not request["recent"]:
                return _delegate("inspector", target)
            last = request["recent"][-1]
            if last["role"] == "inspector" and last["status"] == "completed":
                return _delegate("judge", target)
            return {"action": "stop", "reason": "End."}
        if role == "inspector":
            mounted = any(row["version_ref"] == inspect for row in request["skills"])
            if mounted != request["task"].endswith("first"):
                return {"summary": "private malformed response"}
            return {
                "summary": "Reviewed.",
                "observations": [{"statement": "Checked.", "source_ids": [target]}],
                "gaps": [],
            }
        return {"summary": "Done.", "verdict": "sufficient", "source_ids": [target]}

    def record(case, run, omit=None, clock=True):
        result = run_research_workflow(
            repo.path,
            run_id=run,
            task=f"{_TASK} private {case}",
            target_ids=[target],
            responder=respond,
            responder_id="local:fixed",
            auto_skills=_DOMAIN,
            omit_skill=omit,
            record_clock=clock,
            max_dispatches=2,
        )
        return result["status"]

    assert record("first", "full-a") == "completed"
    assert record("first", "omit-a", inspect) == "blocked"
    assert record("first", "unclocked", execute, clock=False) == "completed"
    assert record("second", "full-b") == "blocked"
    assert record("second", "omit-b", inspect) == "completed"
    studies = {"full-b": ["omit-b"], "full-a": ["unclocked", "omit-a"]}
    before = repo.objects()
    counts = Counter()
    verify = _Snapshot.verify

    def track(snapshot, skill_id):
        counts[skill_id] += 1
        return verify(snapshot, skill_id)

    monkeypatch.setattr(_Snapshot, "verify", track)
    report = aggregate_skill_contributions(repo, studies=studies)
    assert counts == {skill: 1 for skill in selected}
    assert report["study_count"] == report["unique_case_count"] == 2
    assert report["comparison_count"] == 3
    assert report["evidence_hash"] == digest(report["studies"])
    assert report["report_hash"] == digest(
        {k: v for k, v in report.items() if k != "report_hash"}
    )
    assert not report["causal_claim"] and not report["automatic_retirement_allowed"]
    assert not report["automatic_promotion_allowed"]
    strata = {row["omitted_version_ref"]: row for row in report["strata"]}
    measured, gap = strata[inspect], strata[execute]
    assert measured["case_count"] == measured["sample_count"] == 2
    assert measured["remaining_roles"] == {"inspector": [execute]}
    assert {tuple(row["full_runs"]) for row in measured["cases"]} == {
        ("full-a",),
        ("full-b",),
    }
    completion = measured["completion"]
    assert completion["full_rate"] == completion["ablated_rate"] == 0.5
    assert completion["with_member_only"] == completion["without_member_only"] == 1
    assert completion["rate_delta"] == 0
    assert completion["paired_standard_error"] == pytest.approx(1)
    assert completion["leave_one_out_range"] == {"min": -1, "max": 1}
    assert measured["cost_deltas"]["action_count"]["samples"] == 0
    assert gap["sample_count"] == 0 and gap["excluded_count"] == 1
    assert gap["completion"]["rate_delta"] is None
    assert gap["reason_counts"] == {"missing_comparable_time": 1}
    assert not gap["cases"][0]["included"]
    assert gap["cases"][0]["full_completed"] is None
    assert "private" not in json.dumps(report)
    assert (
        report["studies"][0]["report_hash"]
        == library.contribution(full_run="full-a", ablated_runs=studies["full-a"])[
            "report_hash"
        ]
    )
    assert report == library.statistics(
        studies={"full-a": ["omit-a", "unclocked"], "full-b": ["omit-b"]}
    )
    capsys.readouterr()
    result = research_cli.main(
        [
            "skill",
            "statistics",
            "--study",
            "full-a=omit-a",
            "--study",
            "full-b=omit-b",
            "--study",
            "full-a=unclocked",
            "--repo",
            str(repo.path),
            "--json",
        ]
    )
    captured = capsys.readouterr()
    assert result == 0, captured
    assert "private" not in captured.out + captured.err
    assert json.loads(captured.out) == report
    with pytest.raises(ResearchGitError, match="same case"):
        aggregate_skill_contributions(repo, studies={"full-a": ["omit-b"]})
    assert before == repo.objects()


def _repeat(run, *, elapsed=-1, seconds=None, **overrides):
    return {
        "full_run": run,
        "ablated_run": f"{run}-arm",
        "controls_hash": "same",
        "scope_hash": "same",
        "full_outcome": "reviewed_completion",
        "ablated_outcome": "reviewed_completion",
        "assessment": "observed_lower_cost_with_member",
        "reasons": [],
        "delta": {
            "elapsed_ms": elapsed,
            "action_count": -1,
            "consumed_seconds": seconds,
            "video_inspections": 0,
            "video_frames": 0,
            "video_decode_operations": 0,
        },
        **overrides,
    }


def test_equal_case_weights_missing_costs_and_contradictory_repeats():
    duplicates = [_repeat("z", elapsed=-3, seconds=-1), _repeat("a")]
    opposite = _repeat(
        "changed",
        full_outcome="invalid_worker_response",
        assessment="observed_completion_without_member",
    )
    summary = _stratum(
        {},
        {
            "case-a": duplicates,
            "case-b": [_repeat("other", elapsed=-8, seconds=-4)],
            "case-c": [_repeat("old"), opposite],
            "case-d": [_repeat("f"), _repeat("g", controls_hash="different")],
        },
    )
    assert summary["sample_count"] == summary["excluded_count"] == 2
    assert summary["conflict_count"] == 2
    assert summary["duplicate_count"] == 3
    assert summary["reason_counts"] == {"conflicting_repeats": 2}
    repeated, _, conflict, controls = summary["cases"]
    assert repeated["included"] and repeated["full_runs"] == ["a", "z"]
    assert conflict["ablated_completed"] is None and not controls["included"]
    assert summary["completion"]["both"] == 2
    assert summary["cost_deltas"]["elapsed_ms"] == {
        "samples": 2,
        "missing": 0,
        "mean": -5,
        "median": -5,
        "min": -8,
        "max": -2,
    }
    seconds = summary["cost_deltas"]["consumed_seconds"]
    assert seconds["samples"] == seconds["missing"] == 1
    assert seconds["mean"] == -4


def test_verified_ties_remain_in_completion_denominator_without_rewarding_failures():
    failed = _repeat(
        "failed",
        assessment="inconclusive",
        reasons=["neither_completed"],
        full_outcome="invalid_worker_response",
        ablated_outcome="invalid_worker_response",
    )
    both = _repeat(
        "tradeoff", elapsed=2, assessment="inconclusive", reasons=["cost_tradeoff"]
    )
    confounded = _repeat(
        "warm-cache", assessment="inconclusive", reasons=["unequal_frame_reuse"]
    )
    summary = _stratum({}, {"f": [failed], "both": [both], "gap": [confounded]})
    assert summary["sample_count"] == 2 and summary["excluded_count"] == 1
    assert summary["completion"]["full_rate"] == 0.5
    assert summary["completion"]["both"] == summary["completion"]["neither"] == 1
    assert summary["cost_deltas"]["elapsed_ms"]["mean"] == 2
    assert summary["cost_deltas"]["action_count"]["samples"] == 1
    assert summary["reason_counts"]["unequal_frame_reuse"] == 1
    single = _stratum({}, {"f": [failed]})["completion"]
    assert single["paired_standard_error"] is single["leave_one_out_range"] is None


def test_identity_preserves_order_affected_role_and_dependency_provenance():
    def identity(role="inspector", order=("a", "b"), **controls):
        roles = {role: list(order)}
        report = {
            "pins": {"a": {"skill_id": "skill", "skill_artifact_hash": "artifact"}},
            "controls": {"versions": roles, "requires": {}, **controls},
            "full": {"active_roles": roles},
        }
        pair = {
            "omitted_version_ref": "a",
            "ablated": {
                "active_roles": {role: [item for item in order if item != "a"]}
            },
        }
        return _identity(report, pair)

    learned = identity(
        dependency_hash="first", role_requires={"inspector": {"a": ["b"]}}
    )
    assert learned["dependency_hash"] == "first"
    assert learned["role_requires"] == {"inspector": {"a": ["b"]}}
    variants = [
        identity(),
        identity(role="repair_planner"),
        identity(order=("b", "a")),
        identity(order=("a", "c")),
        identity(requires={"a": ["b"]}),
        learned,
        identity(dependency_hash="second", role_requires=learned["role_requires"]),
        identity(dependency_hash="first", role_requires={}),
    ]
    assert len({digest(row) for row in variants}) == len(variants)


@pytest.mark.parametrize(
    "studies",
    [
        None,
        {},
        ["full"],
        {"a": []},
        {"a": "b"},
        {"a": ["b", "b"]},
        {"a": ["a"]},
        {"full": [{"assessment": "observed_completion_with_member"}]},
        {"full": ["arm"], "other": ["arm"]},
        {"full": ["arm"], "arm": ["other"]},
        {str(i): [f"arm-{i}"] for i in range(33)},
    ],
)
def test_reject_unbounded_reused_or_caller_scored_input_before_reads(studies):
    with pytest.raises(ResearchGitError):
        aggregate_skill_contributions(None, studies=studies)
