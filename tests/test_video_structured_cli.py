"""Offline CLI checks for frame-cited video observations."""

from __future__ import annotations

import json

import pytest

from ai_scientist import vlm
from ai_scientist.protocol.canonical_json import canonical_content_hash
from tests.test_video_inspection import evidence, provider
from tests.test_video_retrieval import study, video_file
from xscientist.research_cli import main
from xscientist.video_inspection import VIDEO_INSPECTION_PROTOCOL
from xscientist.video_observation import (
    VIDEO_OBSERVATION_PROTOCOL,
    load_video_observation,
)


@pytest.fixture
def invoke(study, provider, monkeypatch, capsys):
    repo, _ = study
    monkeypatch.setattr(vlm, "create_client", lambda model: (provider, model))

    def run(*arguments, response):
        create = provider.chat.completions.create
        create.return_value.choices[0].message.content = response
        status = main(
            [
                "video",
                *arguments,
                "--model",
                "openai_compat/glm-5.3",
                "--max-frames",
                "2",
                "--structured",
                "--repo",
                str(repo.path),
            ]
        )
        create.assert_called_once()
        return status, capsys.readouterr()

    return run


def _finding(evidence_id, timestamp, statement):
    ref = {"evidence_id": evidence_id, "timestamp_seconds": timestamp}
    return json.dumps(
        {"findings": [{"statement": statement, "frame_refs": [ref]}], "gaps": []}
    )


def test_structured_inspect_binds_sent_frame_and_reports_last_checkpoint(study, invoke):
    repo, asset = study
    evidence_id = evidence(repo, asset)
    frame = repo.get(evidence_id)["payload"]["frames"][-1]
    response = _finding(evidence_id, frame["timestamp_seconds"], "A stripe is visible.")
    status, output = invoke(
        "inspect",
        "--evidence",
        evidence_id,
        "--message",
        "Describe",
        "--json",
        response=response,
    )
    assert status == 0, output
    result = json.loads(output.out)
    assert "response" not in result
    assert result["checkpoint"]["committed"]
    assert result["checkpoint"]["commit"] == repo.status()["head"]
    inspection_ref = result["object"]["object_id"]
    observation_ref = result["observation_ref"]
    [related] = result["related_objects"]
    assert related["object_id"] == observation_ref
    inspection = result["inspection"]
    assert inspection == repo.get(inspection_ref)["payload"]
    assert inspection["response_hash"] == canonical_content_hash(response)
    assert frame in inspection["items"][0]["frames"]
    observation = result["observation"]
    assert observation == load_video_observation(repo.path, observation_ref)
    assert observation["protocol_kind"] == VIDEO_OBSERVATION_PROTOCOL
    assert observation["inspection_ref"] == inspection_ref
    assert observation["inspection_hash"] == inspection["context_hash"]
    assert inspection["protocol_kind"] == "xscientist.video-inspection.v2"
    assert inspection["observation_hash"] == canonical_content_hash(
        {"findings": observation["findings"], "gaps": observation["gaps"]}
    )
    assert observation["response_hash"] == inspection["response_hash"]
    assert observation["findings"][0]["frame_refs"] == [
        {"evidence_id": evidence_id, **frame}
    ]
    assert {"type": "derived_from", "target": inspection_ref} in repo.get(
        observation_ref
    )["relations"]
    assert not repo.objects(kind="claim")
    assert repo.fsck()["ok"]


def test_structured_run_no_commit_preserves_gap_and_leaves_head_unchanged(
    study, invoke
):
    repo, asset = study
    head = repo.status()["head"]
    gaps = ["More frames are needed."]
    status, output = invoke(
        "run",
        "Describe",
        "--asset",
        asset,
        "--no-commit",
        "--json",
        response=json.dumps({"findings": [], "gaps": gaps}),
    )
    assert status == 0, output
    result = json.loads(output.out)
    assert "response" not in result
    assert result["checkpoint"] is None
    assert repo.status()["head"] == head
    assert result["inspection"]["preparation"]["decode_operations"] == 1
    observation = load_video_observation(repo.path, result["observation_ref"])
    assert observation["inspection_ref"] == result["object"]["object_id"]
    assert observation["findings"] == []
    assert observation["gaps"] == gaps
    assert observation["scientific_status"] == "unverified_model_response"


@pytest.mark.parametrize(
    "unsent", [True, False], ids=["omitted-frame", "invented-time"]
)
def test_structured_inspect_rejects_bad_citations_but_keeps_receipt(
    study, invoke, unsent
):
    repo, asset = study
    evidence_id = evidence(repo, asset)
    frames = repo.get(evidence_id)["payload"]["frames"]
    timestamp = frames[1]["timestamp_seconds"] if unsent else 99
    response = _finding(evidence_id, timestamp, "private-answer-canary")
    status, output = invoke(
        "inspect",
        "--evidence",
        evidence_id,
        "--message",
        "private-question-canary",
        *(["--json"] if unsent else []),
        response=response,
    )
    assert status != 0
    [receipt] = repo.objects(kind="context_snapshot")
    assert receipt["payload"]["protocol_kind"] == VIDEO_INSPECTION_PROTOCOL
    assert receipt["payload"]["response_hash"] == canonical_content_hash(response)
    assert timestamp not in {
        frame["timestamp_seconds"] for frame in receipt["payload"]["items"][0]["frames"]
    }
    assert not repo.objects(kind="claim")
    assert "canary" not in output.out + output.err + json.dumps(receipt)
    if unsent:
        error = json.loads(output.out)
        assert error["ok"] is False
        assert receipt["object_id"] in error["error"]["message"]
    else:
        assert receipt["object_id"] in output.err
