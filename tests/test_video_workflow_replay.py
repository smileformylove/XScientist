"""Replay a real, clocked text workflow using only previously sampled frames."""

from __future__ import annotations

import json
import time

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash
from tests.test_video_retrieval import study, video_file
from xscientist import research_cli, research_run, video_evidence
from xscientist.research_run import ResearchRunLedger
from xscientist.research_vcs import ResearchRepository
from xscientist.research_workflow import run_research_workflow
from xscientist.video_evidence import record_video_evidence, register_video_asset


@pytest.fixture
def replay(study, video_file, tmp_path, monkeypatch, capsys):
    repo, asset = study
    # A second asset with identical media bytes must not share replay permission.
    other = register_video_asset(repo.path, video_file, title="Other session")[
        "object"
    ].object_id
    assert other != asset
    saved = record_video_evidence(
        repo.path,
        asset,
        start_seconds=0,
        end_seconds=2,
        max_frames=8,
        result="private-annotation-canary",
    )
    evidence_id = saved["object"].object_id
    start = 10**16 + 7
    stamps = iter(
        start + offset for offset in (250_000_000, 1_000_000_000, 1_750_000_000)
    )
    monkeypatch.setattr(research_run, "monotonic_ns", lambda: next(stamps))
    workflow = run_research_workflow(
        repo.path,
        run_id="replay-review",
        task="private-task-canary",
        target_ids=[evidence_id],
        responder=lambda *_: {"action": "wait", "reason": "private-answer-canary"},
        record_clock=True,
    )
    assert workflow["status"] == "waiting"
    grant = {
        "protocol_kind": "xscientist.video-replay-grant.v1",
        "asset_id": asset,
        "source_content_hash": repo.get(asset)["payload"]["content_hash"],
        "run_id": workflow["run_id"],
        "clock_id": workflow["clock"]["clock_id"],
        "run_snapshot_hash": canonical_content_hash(
            [event["step_ref"] for event in workflow["clock"]["events"]]
        ),
        "revoked": False,
        "expires_at_unix": int(time.time()) + 3600,
        "windows": [
            {
                "start_ns": str(start),
                "end_ns": str(start + 2_000_000_000),
                "start_seconds": 0,
                "end_seconds": 2,
            }
        ],
    }
    path = tmp_path / "private-grant-canary.json"
    before = repo.status()["head"], repo.objects()

    def forbidden(*args, **kwargs):
        pytest.fail("replay attempted to run a model, decode media or write a record")

    monkeypatch.setattr(research_cli, "_workflow_model_responder", forbidden)
    monkeypatch.setattr("ai_scientist.vlm.create_client", forbidden)
    monkeypatch.setattr("ai_scientist.vlm.get_response_from_vlm", forbidden)
    monkeypatch.setattr(video_evidence, "_run_media_tool", forbidden)
    monkeypatch.setattr(video_evidence, "_extract_frames", forbidden)
    monkeypatch.setattr(ResearchRepository, "record", forbidden)
    capsys.readouterr()

    common = [
        "--run",
        workflow["run_id"],
        "--asset",
        asset,
        "--repo",
        str(repo.path),
        "--json",
    ]
    assert research_cli.main(["video", "replay-template", *common]) == 0
    assert json.loads(capsys.readouterr().out) == {
        **grant,
        "expires_at_unix": 0,
        "windows": [],
        "revoked": True,
    }

    def invoke(*, allow=True, **overrides):
        path.write_text(json.dumps({**grant, **overrides}), encoding="utf-8")
        status = research_cli.main(
            [
                "video",
                "replay",
                *common,
                "--evidence",
                evidence_id,
                "--grant",
                str(path),
                *(["--allow-replay"] if allow else []),
            ]
        )
        output = capsys.readouterr()
        assert "canary" not in output.out + output.err
        assert "data:image/" not in output.out + output.err
        return status, json.loads(output.out)

    yield repo, evidence_id, other, workflow, invoke
    assert (repo.status()["head"], repo.objects()) == before


def test_replay_cli_maps_clocked_steps_to_exact_frames_without_writes(replay):
    repo, evidence_id, _, workflow, invoke = replay
    status, result = invoke()
    assert status == 0, result
    assert result["protocol_kind"] == "xscientist.video-replay.v1"
    assert result["report_hash"] == canonical_content_hash(
        {key: value for key, value in result.items() if key != "report_hash"}
    )
    assert result["matched_count"] == 3
    assert result["missing_count"] == result["omitted_count"] == 0
    assert result["raw_content_included"] is False
    assert result["scientific_promotion_allowed"] is False
    rows = ResearchRunLedger(repo).history(workflow["run_id"])
    frames = repo.get(evidence_id)["payload"]["frames"]
    for event, row, index in zip(result["events"], rows, (1, 4, 7), strict=True):
        step = row["payload"]
        assert event["step_ref"] == row["object_id"]
        assert event["step_type"] == step["step_type"]
        assert event["step_status"] == step["status"]
        assert event["action_ref"] == step["action_ref"]
        assert event["status"] == "matched"
        assert event["video_seconds"] == index / 4
        assert event["offset_ms"] == 0
        assert event["frame_ref"]["evidence_id"] == evidence_id
        assert (
            event["frame_ref"]["timestamp_seconds"]
            == frames[index]["timestamp_seconds"]
        )
        assert event["frame_ref"]["artifact_hash"] == frames[index]["artifact_hash"]

    coordinator = result["events"][1]
    status, review = invoke(
        signals=[
            {
                "step_ref": coordinator["step_ref"],
                "frame_ref": coordinator["frame_ref"],
                "observed_status": "failed",
            }
        ]
    )
    assert status == 3 and review["needs_review"]
    assert review["conflict_count"] == 1
    assert review["events"][1]["step_status"] == "completed"
    assert review["events"][1]["conflict"] is True


def test_replay_cli_rejects_mismatched_or_inactive_grants(replay):
    _, _, other, _, invoke = replay
    for mismatch in (
        {"allow": False},
        {"run_id": "different-run"},
        {"asset_id": other},
        {"source_content_hash": "sha256:" + "0" * 64},
        {"clock_id": "0" * 32},
        {"run_snapshot_hash": "sha256:" + "0" * 64},
        {"expires_at_unix": int(time.time()) - 1},
        {"revoked": True},
    ):
        status, error = invoke(**mismatch)
        assert status != 0, mismatch
        assert error["ok"] is False and "events" not in error
