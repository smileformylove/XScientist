"""Exercise adaptive video review with real decoding and an offline pixel reader."""

from __future__ import annotations

import base64
import io
import json
import shutil
import subprocess
from copy import deepcopy

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash
from ai_scientist.utils.semantic_memory import estimate_text_tokens
from tests.test_video_inspection import provider
from tests.test_video_retrieval import study, video_file as other_video
from xscientist.research_cli import main
from xscientist.research_git import ResearchGitError
from xscientist.research_workflow import run_research_workflow
from xscientist.video_evidence import register_video_asset
from xscientist.video_planning import run_video_inspection
from xscientist.video_workflow import VideoReview, validate_video_output


@pytest.fixture(scope="module", autouse=True)
def pillow_image():
    return pytest.importorskip("PIL.Image")


@pytest.fixture(scope="module")
def video_file(tmp_path_factory):
    if not all(shutil.which(tool) for tool in ("git", "ffmpeg", "ffprobe")):
        pytest.skip("Git and FFmpeg are required")
    path = tmp_path_factory.mktemp("flash") / "flash.mkv"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=32x32:r=20:d=4",
            "-vf",
            "drawbox=color=white:t=fill:enable='eq(n,27)'",
            "-c:v",
            "ffv1",
            str(path),
        ],
        check=True,
        capture_output=True,
        timeout=20,
    )
    return path


@pytest.fixture
def pixel_reader(provider, pillow_image):
    create = provider.chat.completions.create

    def read_pixels(*, messages, **kwargs):
        content = messages[-1]["content"]
        [item] = json.loads(content[1]["text"])["items"]
        images = [
            part["image_url"]["url"] for part in content if part["type"] == "image_url"
        ]
        findings = []
        for frame, url in zip(item["frames"], images, strict=True):
            data = base64.b64decode(url.split(",", 1)[1], validate=True)
            with pillow_image.open(io.BytesIO(data)) as image:
                if image.convert("L").getpixel((0, 0)) > 240:
                    findings.append(
                        {
                            "statement": "A white frame is visible.",
                            "frame_refs": [
                                {
                                    "evidence_id": item["evidence_id"],
                                    "timestamp_seconds": frame["timestamp_seconds"],
                                }
                            ],
                        }
                    )
        response = deepcopy(create.return_value)
        response.choices[0].message.content = json.dumps(
            {
                "findings": findings,
                "gaps": (
                    [] if findings else ["A short flash could fall between samples."]
                ),
            }
        )
        return response

    create.side_effect = read_pixels
    return provider


def _inspect(asset, start=0, end=4, frames=8):
    return {
        "action": "inspect_video",
        "reason": "Check the selected interval for a flash.",
        "arguments": {
            "asset_id": asset,
            "query": "flash",
            "start_seconds": start,
            "end_seconds": end,
            "max_frames": frames,
            "max_decodes": 1,
        },
    }


def _delegate_judge(asset):
    return {
        "action": "delegate",
        "role": "judge",
        "target_ids": [asset],
        "assignment": "Is a white flash visible in any sampled frame?",
    }


def test_new_inspection_invalidates_prior_judgment_in_the_stop_grammar(
    study, pixel_reader
):
    from jsonschema import Draft202012Validator
    from xscientist.workflow_decoding import workflow_response_format

    repo, asset = study
    choices = iter(
        [
            _inspect(asset, 1.3, 1.5, 4),
            _delegate_judge(asset),
            _inspect(asset, 0, 4, 8),
            _delegate_judge(asset),
            {"action": "stop", "reason": "Checked."},
        ]
    )
    phases = []

    def respond(role, prompt, req):
        if role == "judge":
            return _judge_flash(asset, req["video"]["results"][0])
        gate = Draft202012Validator(
            workflow_response_format(role, req)["json_schema"]["schema"]
        )
        phases.append(gate.is_valid({"action": "stop", "reason": "Done."}))
        decision = next(choices)
        if decision["action"] == "delegate":
            decision["reason"] = "Review the current video evidence."
        gate.validate(decision)
        return decision

    report = run_research_workflow(
        repo.path,
        run_id="reinspect",
        task="Check for a flash.",
        target_ids=[asset],
        responder=respond,
        max_dispatches=4,
        video_client=pixel_reader,
        video_model="openai_compat/glm-5.3",
        max_video_calls=2,
        max_video_frames=12,
        max_video_decodes=2,
    )
    assert report["status"] == "completed"
    assert phases == [False, False, True, False, True]


def _judge_flash(asset, observation):
    assert observation["findings"][0]["statement"] == "A white frame is visible."
    return {
        "summary": "A white frame is visible at the trigger.",
        "verdict": "sufficient",
        "source_ids": [asset],
        "observation_refs": [observation["observation_ref"]],
    }


def _review(study, client, respond, *, max_video_calls=2):
    repo, asset = study
    return run_research_workflow(
        repo.path,
        run_id="flash-review",
        task="Find a white flash near the 1.35 second trigger.",
        target_ids=[asset],
        responder=respond,
        max_dispatches=3,
        video_client=client,
        video_model="openai_compat/glm-5.3",
        max_video_calls=max_video_calls,
        max_video_frames=12,
        max_video_decodes=2,
    )


def test_coordinator_refines_sparse_video_then_judge_cites_observation(
    study, pixel_reader
):
    repo, asset = study

    def respond(role, _prompt, request):
        results = request["video"]["results"]
        if role == "judge":
            return _judge_flash(asset, results[-1])
        assert role == "coordinator"
        if not results:
            return _inspect(asset)
        if len(results) == 1:
            assert not results[0]["findings"] and results[0]["gaps"]
            return {
                **_inspect(asset, 1.30, 1.50, 4),
                "basis_step_refs": [results[0]["step_ref"]],
            }
        if not any(step["role"] == "judge" for step in request["recent"]):
            return _delegate_judge(asset)
        assert request["recent"][-1]["result"]["verdict"] == "sufficient"
        return {"action": "stop", "reason": "The cited frame answers the question."}

    report = _review(study, pixel_reader, respond)
    assert report["status"] == "completed"
    assert report["scientific_promotion_allowed"] is False
    assert pixel_reader.chat.completions.create.call_count == 2
    coarse, focused = report["video"]["results"]
    assert report["video"]["remaining_calls"] == 0
    assert report["video"]["remaining_frames"] == 0
    assert report["video"]["remaining_decodes"] == 0
    for decision, result in zip(report["calls"][:2], (coarse, focused), strict=True):
        step = repo.get(result["step_ref"])["payload"]
        assert step["step_type"] == "inspect"
        action = repo.get(step["action_ref"])["payload"]
        assert action["action_type"] == "video.inspect"
        assert action["parent_action_id"] == decision["action_id"]
        assert set(action["produces"]) == {
            result["inspection_ref"],
            result["observation_ref"],
        }
        receipt = repo.get(result["inspection_ref"])["payload"]
        assert (
            action["input_hash"]
            == step["input_hash"]
            == canonical_content_hash(
                {
                    "arguments": decision["result"]["arguments"],
                    "decision_ref": decision["step_ref"],
                    "model": receipt["model"],
                    "prompt_hash": receipt["system_message_hash"],
                }
            )
        )
        assert step["output_hash"] == canonical_content_hash(
            {k: v for k, v in result.items() if k != "step_ref"}
        )
    judgment = next(call for call in report["calls"] if call["role"] == "judge")
    judge_step = repo.get(judgment["step_ref"])["payload"]
    assert {focused["observation_ref"], coarse["observation_ref"]} <= set(
        judge_step["context_refs"]
    )

    def submitted(result):
        assert result["asset_id"] == asset and result["status"] == "completed"
        observation = repo.get(result["observation_ref"])["payload"]
        assert observation["inspection_ref"] == result["inspection_ref"]
        assert observation["scientific_status"] == "unverified_model_response"
        assert observation["findings"] == result["findings"]
        assert observation["gaps"] == result["gaps"]
        [item] = repo.get(result["inspection_ref"])["payload"]["items"]
        return [
            {"evidence_id": item["evidence_id"], **frame} for frame in item["frames"]
        ]

    initial = submitted(coarse)
    refined = submitted(focused)
    assert [f["timestamp_seconds"] for f in initial] == [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5]
    assert [f["timestamp_seconds"] for f in refined] == [1.30, 1.35, 1.40, 1.45]
    assert coarse["observation_ref"] != focused["observation_ref"]
    [finding] = focused["findings"]
    assert finding["frame_refs"] == [refined[1]]
    assert not repo.objects(kind="claim")
    assert repo.fsck()["ok"]


@pytest.mark.parametrize("attempt", ["inspect_again", "claim_sufficient"])
def test_video_budget_exhaustion_cannot_turn_a_gap_into_a_finding(
    study, pixel_reader, attempt
):
    _, asset = study
    roles = []

    def respond(role, _prompt, request):
        roles.append(role)
        results = request["video"]["results"]
        if not results:
            return _inspect(asset)
        if role == "judge":
            return {
                "summary": "The flash was observed.",
                "verdict": "sufficient",
                "source_ids": [asset],
                "observation_refs": [results[0]["observation_ref"]],
            }
        if len(roles) == 2:
            if attempt == "inspect_again":
                return _inspect(asset, 1.30, 1.50, 4)
            return _delegate_judge(asset)
        return {"action": "stop", "reason": "Attempt to finish without evidence."}

    report = _review(study, pixel_reader, respond, max_video_calls=1)
    assert report["status"] == "blocked"
    first = report["video"]["results"][0]
    assert first["status"] == "completed" and first["observation_ref"]
    assert not first["findings"] and first["gaps"]
    assert pixel_reader.chat.completions.create.call_count == 1
    assert roles[:2] == ["coordinator", "coordinator"]
    if attempt == "claim_sufficient":
        assert "judge" in roles


def test_review_reuses_a_recorded_observation_only_for_its_asset(
    study, pixel_reader, other_video, capsys
):
    repo, asset = study
    other = register_video_asset(repo.path, other_video)["object"].object_id
    saved = run_video_inspection(
        repo.path,
        asset,
        "flash",
        client=pixel_reader,
        model="openai_compat/glm-5.3",
        start_seconds=1.3,
        end_seconds=1.5,
        max_frames=4,
        max_decodes=1,
        structured=True,
    )
    assert (
        main(["video", "observations", "--repo", str(repo.path), "--asset", asset]) == 0
    )
    display = capsys.readouterr().out
    assert saved["observation_ref"] in display
    assert "A white frame is visible." in display
    assert "unverified_model_response" in display
    roles = []

    def respond(role, _prompt, request):
        roles.append(role)
        assert request["video"]["remaining_calls"] == 0
        [result] = request["video"]["results"]
        assert result["reused"] is True
        assert result["asset_id"] == asset
        assert result["observation_ref"] == saved["observation_ref"]
        assert result["findings"] == saved["observation"]["findings"]
        if role == "judge":
            return _judge_flash(asset, result)
        if not request["recent"]:
            return _delegate_judge(asset)
        return {"action": "stop", "reason": "The existing observation suffices."}

    def review(run_id, target):
        return run_research_workflow(
            repo.path,
            run_id=run_id,
            task="Check the recorded flash.",
            target_ids=[target],
            responder=respond,
            video_observation_refs=[saved["observation_ref"]],
            max_dispatches=1,
        )

    with pytest.raises(ResearchGitError):
        review("unrelated-asset", other)
    assert not roles
    report = review("reuse-observation", asset)
    assert report["status"] == "completed"
    assert roles == ["coordinator", "judge", "coordinator"]
    assert pixel_reader.chat.completions.create.call_count == 1


def test_video_views_filter_by_target_and_never_split_a_finding(study, provider):
    repo, asset = study
    review = VideoReview(
        repo,
        [asset],
        client=provider,
        model="local",
        observation_refs=[],
        max_calls=2,
        max_frames=8,
        max_decodes=0,
    )
    target = "rso-0123456789abcdef"
    row = {
        "asset_id": asset,
        "target_id": target,
        "status": "completed",
        "reused": False,
        "observation_ref": "rso-1234567890abcdef",
        "findings": [{"statement": "发现光斑" * 100, "frame_refs": []}],
        "gaps": ["Timing unresolved."],
    }
    review.results.append(row)
    assert not review.view([asset])["results"]
    assert not review.view([target])["results"]
    limit = estimate_text_tokens(review.view([asset, target]))
    review.results.insert(0, {**row, "observation_ref": "rso-0000000000000000"})
    view = review.view([asset, target], budget_tokens=limit)
    assert estimate_text_tokens(view) <= limit
    assert view["results"] == [row]
    assert view["omitted_results"] == 1
    assert len(review.view([asset, target])["results"]) == 2
    with pytest.raises(ValueError, match="omitted"):
        validate_video_output(
            {
                "verdict": "sufficient",
                "source_ids": [asset],
                "observation_refs": [row["observation_ref"]],
            },
            {"video": view},
        )
