from __future__ import annotations

import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest
from jsonschema import validate

from ai_scientist.protocol.canonical_json import canonical_content_hash
from ai_scientist.protocol.schemas import load_schema
from xscientist import build_research_run_goal_view
from xscientist.research_actions import ResearchActionLedger
from xscientist.research_cli import main
from xscientist.research_git import ResearchGitError, create_checkpoint
from xscientist.research_run import (
    ResearchRunLedger,
    list_research_runs,
    summarize_research_run,
)
from xscientist.research_vcs import ResearchRepository


pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="Git is required")


def _repo(tmp_path: Path) -> ResearchRepository:
    return ResearchRepository.init(
        tmp_path / "study",
        question="Can a bounded run resume without copying private context?",
        git_user_name="Run Test",
        git_user_email="run@example.invalid",
    )


def test_run_steps_are_hash_bound_and_context_only(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    action = ResearchActionLedger(repo).begin(
        "act-video-inspect",
        "video.inspect",
        {"prompt": "private prompt", "asset": "rso-deadbeefdeadbeef"},
    )
    context = repo.record("evidence", {"summary": "existing video cue"})
    ledger = ResearchRunLedger(repo)
    step = ledger.append(
        "run-video-1",
        "inspect-1",
        "inspect",
        "running",
        {"prompt": "private prompt"},
        action_ref=action["object_id"],
        context_refs=[context.object_id],
        next_action="video.inspect",
    )
    assert step["payload"]["input_hash"] == canonical_content_hash(
        {"prompt": "private prompt"}
    )
    assert "private prompt" not in str(step)
    assert step["payload"]["context_refs"] == [context.object_id]
    validate(step["payload"], load_schema("research_run"))


def test_sequence_is_monotonic_and_idempotent(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    ledger = ResearchRunLedger(repo)
    first = ledger.append("run-1", "plan", "plan", "completed", {"question": "q"})
    second = ledger.append(
        "run-1", "inspect", "inspect", "waiting", {"asset": "a"}, requires_human=True
    )
    repeated = ledger.append(
        "run-1", "inspect", "inspect", "waiting", {"asset": "a"},
        requires_human=True, sequence=1
    )
    assert repeated["object_id"] == second["object_id"]
    with pytest.raises(ResearchGitError, match="advance by one"):
        ledger.append("run-1", "gap", "execute", "running", {"x": 1}, sequence=3)
    assert [row["payload"]["sequence"] for row in ledger.history("run-1")] == [0, 1]
    assert first["payload"]["sequence"] == 0


def test_summary_surfaces_human_attention_before_history(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    ledger = ResearchRunLedger(repo)
    ledger.append("run-2", "plan", "plan", "completed", {"question": "q"})
    ledger.append("run-2", "inspect", "inspect", "blocked", {"asset": "a"}, next_action="video.inspect")
    summary = summarize_research_run(repo, "run-2")
    assert summary["attention_required"] is True
    assert summary["attention"][0]["step_id"] == "inspect"
    assert summary["attention"][0]["next_action"] == "video.inspect"
    assert summary["raw_content_included"] is False
    assert summary["summary_hash"].startswith("sha256:")
    assert list_research_runs(repo)[0]["run_id"] == "run-2"


def test_references_must_exist(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    with pytest.raises(ResearchGitError, match="action_ref"):
        ResearchRunLedger(repo).append(
            "run-3", "execute", "execute", "running", {"x": 1}, action_ref="rso-0000000000000000"
        )


def test_cli_show_json_returns_after_rendering(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = _repo(tmp_path)
    ledger = ResearchRunLedger(repo)
    ledger.append("run-cli", "plan", "plan", "running", {"question": "q"})

    assert main(["run", "show", "run-cli", "--repo", str(repo.path), "--json"]) == 0
    output = capsys.readouterr().out
    assert '"run_id": "run-cli"' in output


def test_goal_view_groups_interleaved_receipts_and_keeps_failures(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _repo(tmp_path)
    ledger = ResearchRunLedger(repo)
    run_id = "video-review"
    legacy = ledger.append(
        run_id, "plan", "plan", "running", {"question": "private question"}
    )
    asset = repo.record("evidence", {"summary": "private observation"})
    action = ResearchActionLedger(repo).begin(
        "sample-frames", "video.inspect", {"hint": "private sampling hint"}
    )
    action = ResearchActionLedger(repo).finish(
        "sample-frames", "failed", error_code="decode_failed"
    )
    artifact_hash = canonical_content_hash({"procedure": "fixed-interval-sampling"})
    cli_step = [
        "run",
        "step",
        run_id,
        "sample",
        "--repo",
        str(repo.path),
        "--type",
        "inspect",
        "--status",
        "failed",
        "--input-hash",
        artifact_hash,
        "--goal-path",
        "collect-evidence/sample-frames",
        "--action-ref",
        action["object_id"],
        "--context-ref",
        asset.object_id,
        "--skill-id",
        "fixed-interval",
        "--skill-artifact-hash",
        artifact_hash,
        "--skill-use",
        "activated",
        "--error-code",
        "decode_failed",
        "--json",
    ]
    assert main(cli_step) == 0
    failed = json.loads(capsys.readouterr().out)

    ledger.append(
        run_id, "judge", "judge", "waiting", {}, goal_path=("review-evidence",)
    )
    repair = ledger.append(
        run_id,
        "repair",
        "repair",
        "completed",
        {},
        goal_path=("collect-evidence", "sample-frames"),
        skill_trial={
            "skill_id": "fixed-interval",
            "skill_artifact_hash": canonical_content_hash({"procedure": "v2"}),
            "use": "selected",
        },
    )
    assert main([*cli_step, "--sequence", "1"]) == 0
    assert json.loads(capsys.readouterr().out)["object_id"] == failed["object_id"]

    assert (
        main(["run", "show", run_id, "--repo", str(repo.path), "--goals", "--json"])
        == 0
    )
    rendered = capsys.readouterr().out
    assert "private " not in rendered
    view = json.loads(rendered)
    assert view == build_research_run_goal_view(repo, run_id)
    assert view["raw_content_included"] is False
    assert view["unassigned_steps"][0]["run_step_ref"] == legacy["object_id"]
    collect, review = view["goals"]
    assert (collect["goal_id"], collect["step_count"]) == ("collect-evidence", 2)
    assert review["steps"][0]["status"] == "waiting"
    sample = collect["children"][0]
    first, last = sample["steps"]
    assert [first["sequence"], last["sequence"]] == [1, 3]
    assert first["run_step_ref"] == failed["object_id"]
    assert first["action_ref"] == action["object_id"]
    assert first["context_refs"] == [asset.object_id]
    assert first["exception"] is True
    assert first["skill_trial"]["skill_artifact_hash"] == artifact_hash
    assert first["skill_trial"]["use"] == "activated"
    assert last["run_step_ref"] == repair["object_id"]
    assert last["exception"] is False
    assert last["skill_trial"]["skill_artifact_hash"] != artifact_hash

    assert main(["run", "show", run_id, "--repo", str(repo.path), "--goals"]) == 0
    assert "failed sample" in capsys.readouterr().out


def test_invalid_goal_and_unbound_activation_leave_no_step(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    ledger = ResearchRunLedger(repo)
    with pytest.raises(ResearchGitError, match="goal_path") as invalid_goal:
        ledger.append("r", "plan", "plan", "running", {}, goal_path=("private note",))
    assert "private note" not in str(invalid_goal.value)
    with pytest.raises(ResearchGitError, match="action_ref"):
        ledger.append(
            "r",
            "execute",
            "execute",
            "running",
            {},
            skill_trial={
                "skill_id": "procedure",
                "skill_artifact_hash": canonical_content_hash({"version": 1}),
                "use": "activated",
            },
        )
    assert ledger.history("r") == []


def test_concurrent_goal_steps_keep_one_contiguous_history(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    barrier = Barrier(2)

    def append(goal: str) -> None:
        ledger = ResearchRunLedger(repo)
        barrier.wait(timeout=10)
        ledger.append("shared-run", goal, "inspect", "running", {}, goal_path=(goal,))

    with ThreadPoolExecutor(max_workers=2) as workers:
        list(workers.map(append, ("observations", "baseline")))

    rows = ResearchRunLedger(repo).history("shared-run")
    assert [row["payload"]["sequence"] for row in rows] == [0, 1]
    assert {row["payload"]["step_id"] for row in rows} == {"observations", "baseline"}


def test_tracked_reproduction_reaches_handoff_and_clears_after_retry(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from ai_scientist.apps.daemon import _write_handoff_report

    repo = _repo(tmp_path)
    side_repo = _repo(tmp_path / "other")
    ResearchRunLedger(side_repo).append("review", "inspect", "inspect", "waiting", {})
    daemon_dir = tmp_path / "daemon"
    run_id = "confirm-baseline"
    probe = repo.path / "probe.py"

    def reproduce(name: str, expected: int) -> dict:
        result = main(
            [
                "reproduce",
                "HEAD",
                "--repo",
                str(repo.path),
                "--execute",
                "--dest",
                str(tmp_path / name),
                "--track-run",
                run_id,
                "--json",
            ]
        )
        assert result == expected
        return json.loads(capsys.readouterr().out)

    def handoff() -> dict:
        report = _write_handoff_report(
            {},
            daemon_dir,
            {},
            {},
            {},
            research_run_repos=[
                repo.path,
                repo.path,
                side_repo.path,
                tmp_path / "missing",
            ],
            archive=False,
        )
        assert (
            json.loads((daemon_dir / "latest_handoff_report.json").read_text())
            == report
        )
        return report["research_run_attention"]

    rejected = reproduce("preflight", 2)
    assert "does not declare a reproduction command" in rejected["error"]["message"]
    assert not (tmp_path / "preflight").exists()
    blocked = handoff()["items"][0]
    assert blocked["error_code"] == "reproduction_command_missing"
    assert blocked["next_action"] == "reproduction.record-command"

    probe.write_text('print("private rerun output")\nraise SystemExit(7)\n')
    create_checkpoint(
        repo.path,
        stage="review",
        subject="record failing check",
        reproduce_command="python3 probe.py",
        include=["probe.py"],
    )
    first = reproduce("attempt-one", 7)
    repeat = reproduce("attempt-two", 7)
    report = handoff()
    pending, waiting = report["items"]
    assert pending["run_id"] == run_id
    assert pending["goal_path"] == ["reproduce", "rerun-checkpoint"]
    assert pending["status"] == "failed"
    assert pending["error_code"] == "reproduction_command_failed"
    assert pending["run_step_ref"] == repeat["tracked_run"]["run_step_ref"]
    assert waiting["run_id"] == "review"
    assert waiting["repository_index"] == 3
    assert report["unavailable_repository_indexes"] == [4]
    markdown = (daemon_dir / "latest_handoff_report.md").read_text()
    assert pending["run_step_ref"] in markdown
    assert "next=`reproduction.inspect`" in markdown
    assert "private rerun output" not in markdown
    assert str(repo.path) not in str(report)
    assert not (daemon_dir / "reports").exists()

    probe.write_text('print("reproduced")\n')
    create_checkpoint(
        repo.path,
        stage="review",
        subject="repair check",
        reproduce_command="python3 probe.py",
        include=["probe.py"],
    )
    passed = reproduce("attempt-three", 0)
    assert [item["run_id"] for item in handoff()["items"]] == ["review"]
    history = ResearchRunLedger(repo).history(run_id)
    assert [row["payload"]["status"] for row in history] == [
        "blocked",
        "failed",
        "failed",
        "completed",
    ]
    assert history[1]["payload"]["output_hash"] == first["receipt"]["content_hash"]
    assert history[-1]["object_id"] == passed["tracked_run"]["run_step_ref"]
    assert "private rerun output" not in str(history)
