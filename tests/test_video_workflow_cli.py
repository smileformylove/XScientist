"""CLI and host-side boundary checks for the opt-in video review workflow."""

from __future__ import annotations

import json

import pytest
from jsonschema import Draft202012Validator

from ai_scientist import vlm
from ai_scientist.protocol.canonical_json import canonical_content_hash
from ai_scientist.protocol.schemas import schema_validator
from tests.test_video_inspection import provider
from tests.test_video_retrieval import study, video_file
from xscientist import research_cli
from xscientist.research_actions import ResearchActionLedger
from xscientist.research_run import ResearchRunLedger
from xscientist.research_workflow import _result, research_workflow_contracts
from xscientist.video_inspection import VIDEO_INSPECTION_PROTOCOL
from xscientist.video_observation import VIDEO_OBSERVATION_PROTOCOL


def _inspect(asset):
    return {
        "action": "inspect_video",
        "reason": "Check the first interval.",
        "arguments": {
            "asset_id": asset,
            "query": "Look for a flash",
            "start_seconds": 0,
            "end_seconds": 0.25,
            "max_frames": 4,
            "max_decodes": 2,
        },
    }


def test_cli_video_contracts_leave_default_v1_unchanged(capsys):
    def contracts(*options):
        assert research_cli.main(["workflow", "contracts", *options]) == 0
        return json.loads(capsys.readouterr().out)

    default = contracts()
    video = contracts("--video")
    assert default["protocol_kind"] == "xscientist.research-agent-workflow.v1"
    assert video["protocol_kind"] == "xscientist.research-agent-workflow.video.v1"
    assert contracts() == default
    for role, contract in video["roles"].items():
        base = default["roles"][role]
        assert contract["protocol_kind"] == video["protocol_kind"]
        assert "video" in contract["input_schema"]["required"]
        assert "video" not in base["input_schema"]["properties"]
        assert contract["contract_hash"] != base["contract_hash"]
    decision = _inspect("rso-0123456789abcdef")
    tool_schema = schema_validator("video_workflow")
    tool_schema.validate(decision)
    assert not tool_schema.is_valid({**decision, "status": "completed"})
    coordinator = contracts("--role", "coordinator", "--video")
    assert coordinator == video["roles"]["coordinator"]
    Draft202012Validator(coordinator["output_schema"]).validate(decision)
    assert not Draft202012Validator(
        default["roles"]["coordinator"]["output_schema"]
    ).is_valid(decision)


def test_cli_rejected_visual_citation_is_a_failed_action_and_visible_to_coordinator(
    study, provider, monkeypatch, capsys
):
    repo, asset = study
    create = provider.chat.completions.create
    requests = []

    def wrong_time(*, messages, **kwargs):
        [item] = json.loads(messages[-1]["content"][1]["text"])["items"]
        ref = {"evidence_id": item["evidence_id"], "timestamp_seconds": 99}
        finding = {"statement": "private-answer-canary", "frame_refs": [ref]}
        create.return_value.choices[0].message.content = json.dumps(
            {"findings": [finding], "gaps": []}
        )
        return create.return_value

    def respond(role, prompt, request):
        requests.append(request)
        if len(requests) == 1:
            return _inspect(asset)
        [failure] = request["video"]["results"]
        return {
            "action": "wait",
            "reason": "Review the rejected citation.",
            "basis_step_refs": [failure["step_ref"]],
        }

    create.side_effect = wrong_time
    monkeypatch.setattr(vlm, "create_client", lambda model: (provider, model))
    monkeypatch.setattr(
        research_cli, "_workflow_model_responder", lambda model: respond
    )
    status = research_cli.main(
        [
            "workflow",
            "run",
            "bad-citation",
            "--repo",
            str(repo.path),
            "--target",
            asset,
            "--task",
            "Review this recording.",
            "--model",
            "fake",
            "--video-model",
            "openai_compat/glm-5.3",
            "--max-dispatches",
            "1",
            "--max-video-calls",
            "1",
            "--max-video-frames",
            "4",
            "--max-video-decodes",
            "2",
            "--json",
        ]
    )
    output = capsys.readouterr()
    assert status == 3, output
    report = json.loads(output.out)
    assert report["status"] == "waiting"
    assert report["scientific_promotion_allowed"] is False
    create.assert_called_once()
    first, second = requests
    assert first["role"] == second["role"] == "coordinator"
    assert first["video"]["results"] == []
    assert second["remaining_dispatches"] == 0
    assert second["video"] == report["video"]
    schema_validator("video_workflow").validate(report["video"])
    [failure] = second["video"]["results"]
    assert failure["status"] == "failed"
    assert failure["error_code"] == "video_observation_rejected"
    assert "observation_ref" not in failure and "findings" not in failure
    receipt_ref = failure["inspection_ref"]
    receipt = repo.get(receipt_ref)["payload"]
    assert receipt["protocol_kind"] == VIDEO_INSPECTION_PROTOCOL
    assert receipt["response_hash"] == canonical_content_hash(
        create.return_value.choices[0].message.content
    )
    # The short interval uses fewer frames and decodes than reserved. A rejected
    # observation cannot refund its unused reservation.
    assert receipt["frame_count"] < 4
    assert receipt["preparation"]["decode_operations"] == 1
    for key in ("remaining_calls", "remaining_frames", "remaining_decodes"):
        assert second["video"][key] == 0

    rows = ResearchRunLedger(repo).history(report["run_id"])
    _, decision, failed, followup, terminal = rows
    assert terminal["payload"]["requires_human"] is True
    assert failed["object_id"] == failure["step_ref"]
    step = failed["payload"]
    assert step["step_type"] == "inspect"
    assert step["status"] == "failed"
    assert step["error_code"] == failure["error_code"]
    assert {receipt_ref, failed["object_id"]} <= set(
        followup["payload"]["context_refs"]
    )
    action = repo.get(step["action_ref"])["payload"]
    assert action["action_type"] == "video.inspect"
    assert action["parent_action_id"] == report["calls"][0]["action_id"]
    assert set(action["consumes"]) == {asset, decision["object_id"]}
    assert action["produces"] == [receipt_ref]
    history = ResearchActionLedger(repo).history(action["action_id"])
    assert [row["payload"]["status"] for row in history] == ["running", "failed"]
    snapshots = repo.objects(kind="context_snapshot")
    assert not any(
        row["payload"]["protocol_kind"] == VIDEO_OBSERVATION_PROTOCOL
        for row in snapshots
    )
    assert not repo.objects(kind="claim")
    serialized = (
        output.out + output.err + json.dumps([requests, rows, history, snapshots])
    )
    assert "private-answer-canary" not in serialized
    assert "data:image/" not in serialized


@pytest.mark.parametrize(
    "overrides",
    [
        {"asset_id": "rso-0000000000000000"},
        {"target_id": "rso-0000000000000000"},
        {"start_seconds": -1},
        {"start_seconds": 0.25},
        {"start_seconds": 0.5},
        {"end_seconds": 2.01},
        {"max_frames": 5},
        {"max_decodes": 3},
        {"max_frames": True},
        {"max_decodes": 1.0},
    ],
)
def test_coordinator_rejects_invalid_inspection_before_dispatch(overrides):
    asset = "rso-0123456789abcdef"
    schema = research_workflow_contracts(video=True)["roles"]["coordinator"][
        "output_schema"
    ]
    request = {
        "available_targets": [asset],
        "recent": [],
        "context": {"sources": [{"object_id": asset}]},
        "video": {
            "assets": [{"asset_id": asset, "duration_seconds": 2}],
            "remaining_calls": 1,
            "remaining_frames": 4,
            "remaining_decodes": 2,
            "results": [],
        },
    }
    decision = _inspect(asset)
    assert _result("coordinator", decision, request, schema) == decision
    decision["arguments"].update(overrides)
    with pytest.raises(ValueError):
        _result("coordinator", decision, request, schema)
