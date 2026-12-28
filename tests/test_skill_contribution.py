"""Use real native receipts and a deterministic responder to audit omissions."""

import json
import shutil

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash
from tests.test_research_workflow import _delegate, _repo
from tests.test_skill_auto_workflow import _DOMAIN, _TASK, _select_pair
from xscientist import research_cli
from xscientist.research_git import ResearchGitError
from xscientist.research_workflow import run_research_workflow
from xscientist.skill_contribution import _compare, evaluate_skill_contribution
from xscientist.skill_library import SkillLibrary


@pytest.mark.skipif(shutil.which("git") is None, reason="Git is required")
def test_real_leave_one_out_comparisons_are_read_only_and_reproducible(
    tmp_path, capsys
):
    repo = _repo(tmp_path)
    library = SkillLibrary(repo)
    versions = _select_pair(library)
    inspect = versions["inspect-calibration"]["version_ref"]
    execute = versions["execute-calibration"]["version_ref"]
    target = repo.record("evidence", {"summary": "private calibration data"}).object_id

    def respond(role, _prompt, request):
        if role == "coordinator":
            if not request["recent"]:
                return _delegate("inspector", target)
            latest = request["recent"][-1]
            if latest["role"] == "inspector" and latest["status"] == "completed":
                return _delegate("judge", target)
            return {"action": "stop", "reason": "End review."}
        if role == "inspector":
            if not any(item["version_ref"] == inspect for item in request["skills"]):
                return {"summary": "private invalid response"}
            return {
                "summary": "private observation",
                "observations": [{"statement": "Checked.", "source_ids": [target]}],
                "gaps": [],
            }
        return {
            "summary": "Sufficient.",
            "verdict": "sufficient",
            "source_ids": [target],
        }

    def record(run, omit=None, **opts):
        return run_research_workflow(
            repo.path,
            run_id=run,
            task=_TASK,
            target_ids=[target],
            responder=respond,
            auto_skills=_DOMAIN,
            omit_skill=omit,
            **{
                "max_dispatches": 2,
                "responder_id": "local:mock",
                "record_clock": True,
                **opts,
            },
        )

    assert record("full")["status"] == "completed"
    assert record("missing-inspector", inspect)["status"] == "blocked"
    assert (
        record("missing-executor", execute, record_clock=False)["status"] == "completed"
    )
    before = repo.objects()
    runs = ["missing-inspector", "missing-executor"]
    report = evaluate_skill_contribution(repo, full_run="full", ablated_runs=runs)
    assert (
        evaluate_skill_contribution(repo, full_run="full", ablated_runs=runs[::-1])
        == report
    )
    capsys.readouterr()
    status = research_cli.main(
        [
            "skill",
            "contribution",
            "--full-run",
            "full",
            "--ablated-run",
            runs[0],
            "--ablated-run",
            runs[1],
            "--repo",
            str(repo.path),
            "--json",
        ]
    )
    captured = capsys.readouterr()
    assert "private" not in captured.out + captured.err
    assert status == 0, captured
    assert json.loads(captured.out) == report
    assert repo.objects() == before
    assert "private" not in json.dumps(report)
    assert report["report_hash"] == canonical_content_hash(
        {k: v for k, v in report.items() if k != "report_hash"}
    )
    assert not report["causal_claim"]
    assert not report["automatic_promotion_allowed"]
    assert not report["automatic_retirement_allowed"]
    full = report["full"]
    assert full["reviewed_completion"] and full["judge_ref"]
    assert full["elapsed_ms"] >= 0
    assert full["action_count"] == 5
    assert full["video_frames"] == full["video_decode_operations"] == 0
    comparisons = {row["omitted_version_ref"]: row for row in report["comparisons"]}
    chosen = comparisons[inspect]
    assert chosen["assessment"] == "observed_completion_with_member", chosen
    assert chosen["ablated"]["activations"][0]["version_refs"] == [execute]
    assert chosen["ablated"]["outcome"] == "invalid_worker_response"
    assert chosen["delta"]["action_count"] == 2
    assert chosen["delta"]["consumed_seconds"] is None
    assert chosen["delta"]["elapsed_ms"] is not None
    unknown = comparisons[execute]
    assert unknown["assessment"] == "inconclusive"
    assert "missing_comparable_time" in unknown["reasons"]
    assert unknown["delta"]["elapsed_ms"] is None
    for skill in versions:
        version = library.history(skill)["versions"][0]
        assert version["health"]["samples"] == 0
        assert [row["run_id"] for row in version["observations"]] == ["full"]
    record("changed-model", inspect, responder_id="local:other")
    with pytest.raises(ResearchGitError, match="same case"):
        evaluate_skill_contribution(
            repo, full_run="full", ablated_runs=["changed-model"]
        )


@pytest.mark.parametrize(
    "runs", [[], "other", ["full"], ["other", "other"], list("abcdefg")]
)
def test_reject_ambiguous_run_lists_before_reading(runs):
    with pytest.raises(ResearchGitError, match="distinct"):
        evaluate_skill_contribution(None, full_run="full", ablated_runs=runs)


def test_cost_disagreement_route_changes_and_unbound_models_get_no_credit():
    full = {
        "run_id": "full",
        "active_roles": {"inspector": ["first", "second"]},
        "pre_use_hashes": {"first": "same"},
        "scope_hashes": {"inspector": ["shared"]},
        "outcome": "reviewed_completion",
        "reviewed_completion": True,
        "action_count": 5,
        "consumed_seconds": None,
        "elapsed_ms": 50,
        "video_inspections": 1,
        "video_frames": 4,
        "video_decode_operations": 1,
    }
    arm = {
        **full,
        "run_id": "comparison",
        "active_roles": {"inspector": ["second"]},
        "action_count": 7,
        "elapsed_ms": 75,
    }
    assert (
        _compare(full, arm, "first", [])["assessment"]
        == "observed_lower_cost_with_member"
    )
    for overrides, gaps, reason in [
        ({"video_frames": 2}, [], "cost_tradeoff"),
        ({"video_frames": None}, [], "missing_video_receipt"),
        ({"pre_use_hashes": {"first": "other"}}, [], "different_route_before_use"),
        (
            {"scope_hashes": {"inspector": ["other"]}},
            [],
            "different_evidence_or_assignment",
        ),
        ({}, ["unbound_responder"], "unbound_responder"),
    ]:
        result = _compare(full, {**arm, **overrides}, "first", gaps)
        assert result["assessment"] == "inconclusive"
        assert reason in result["reasons"]
    with pytest.raises(ResearchGitError, match="participating skills"):
        _compare(full, {**arm, "active_roles": {"inspector": ["third"]}}, "first", [])
