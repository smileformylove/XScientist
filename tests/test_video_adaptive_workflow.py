"""From a local change cue to a scoped, frame-cited visual review."""

from __future__ import annotations

import base64
import hashlib
import io

import pytest

from tests.test_video_inspection import provider
from tests.test_video_retrieval import study
from tests.test_video_workflow import (
    _delegate_judge,
    _inspect,
    _judge_flash,
    pillow_image,
    pixel_reader,
    video_file,
)
from xscientist.research_workflow import run_research_workflow
from xscientist.video_catalog import list_video_observations
from xscientist.video_shots import extract_video_shots
from xscientist.video_workflow import validate_video_output

_LEFT_HALF = {"x": 0.0, "y": 0.0, "width": 0.5, "height": 1.0}


def _focus(asset, index):
    decision = _inspect(asset, frames=3)
    decision["arguments"].update(event_index_id=index, roi=dict(_LEFT_HALF))
    return decision


def test_one_visual_call_uses_index_and_preserves_crop_through_judgment_and_replay(
    study, pixel_reader, pillow_image
):
    repo, asset = study
    index = extract_video_shots(repo.path, asset)["object"].object_id
    judgments = []

    def respond(role, _prompt, request):
        video = request["video"]
        if role == "judge":
            [result] = video["results"]
            judgments.append(result)
            return _judge_flash(asset, result)
        assert role == "coordinator"
        if not video["results"]:
            [cue] = video["cues"]
            assert cue["index_ref"] == index and cue["text_kind"] == "shot"
            # The coordinator gets no trigger time from the task or the test.
            return _focus(asset, cue["index_ref"])
        if not request["recent"]:
            return _delegate_judge(asset)
        return {"action": "stop", "reason": "The judge confirmed the cited flash."}

    report = run_research_workflow(
        repo.path,
        run_id="event-region-review",
        task="Is any white flash visible in the left half of the recording?",
        target_ids=[asset],
        video_index_refs=[index],
        responder=respond,
        max_dispatches=2,
        video_client=pixel_reader,
        video_model="openai_compat/glm-5.3",
        max_video_calls=1,
        max_video_frames=3,
        max_video_decodes=1,
    )
    assert report["status"] == "completed", report
    assert report["scientific_promotion_allowed"] is False
    assert (
        report["video"]["remaining_calls"] == report["video"]["remaining_frames"] == 0
    )
    [result] = report["video"]["results"]
    [judged] = judgments
    receipt = repo.get(result["inspection_ref"])["payload"]
    [item] = receipt["items"]
    assert receipt["frame_count"] == 3
    assert [frame["timestamp_seconds"] for frame in item["frames"]] == [
        1.25,
        1.35,
        1.45,
    ]
    [finding] = judged["findings"]
    assert finding["frame_refs"] == [
        {"evidence_id": item["evidence_id"], **item["frames"][1]}
    ]

    # A manifest alone cannot demonstrate that the actual submitted PNGs were cropped.
    create = pixel_reader.chat.completions.create
    create.assert_called_once()
    parts = create.call_args.kwargs["messages"][-1]["content"]
    images = [part["image_url"]["url"] for part in parts if part["type"] == "image_url"]
    for url, frame in zip(images, item["frames"], strict=True):
        raw = base64.b64decode(url.split(",", 1)[1], validate=True)
        assert "sha256:" + hashlib.sha256(raw).hexdigest() == frame["artifact_hash"]
        with pillow_image.open(io.BytesIO(raw)) as image:
            assert image.width * 2 == image.height

    crop = repo.get(item["evidence_id"])["payload"]
    region = item["region"]
    assert region == crop["selector"]["region"]
    assert region["coordinate_space"] == "normalized_sampled_frame_top_left"
    assert region["roi"] == _LEFT_HALF
    parent = repo.get(region["parent_evidence_id"])["payload"]
    assert parent["source_id"] == asset and "region" not in parent["selector"]
    assert parent["sampling"]["requested_seconds"] == result["sampled_seconds"]
    expected = [{"evidence_id": item["evidence_id"], **region}]
    assert result["regions"] == judged["regions"] == expected
    [listed] = list_video_observations(repo.path, asset_ids=[asset])["observations"]
    assert listed["observation_ref"] == judged["observation_ref"]
    assert listed["regions"] == expected
    assert listed["findings"] == [finding]
    assert not repo.objects(kind="claim")
    assert repo.fsck()["ok"]


@pytest.mark.parametrize("invalid", ["hidden_index", "wrong_asset", "outside_roi"])
def test_validate_video_output_rejects_ungranted_index_or_invalid_crop(invalid):
    asset = "rso-1111111111111111"
    other = "rso-2222222222222222"
    index = "rso-3333333333333333"
    cue = {
        "index_ref": index,
        "asset_id": asset,
        "start_seconds": 1.35,
        "end_seconds": 1.350001,
    }
    request = {
        "available_targets": [asset, other],
        "video": {
            "assets": [
                {"asset_id": value, "duration_seconds": 4} for value in (asset, other)
            ],
            "cues": [cue],
            "results": [],
            "remaining_calls": 1,
            "remaining_frames": 3,
            "remaining_decodes": 1,
        },
    }
    decision = _focus(asset, index)
    validate_video_output(decision, request)
    if invalid == "hidden_index":
        request["video"]["cues"] = []
    elif invalid == "wrong_asset":
        decision["arguments"]["asset_id"] = other
    else:
        decision["arguments"]["roi"]["x"] = 0.75
    with pytest.raises(ValueError):
        validate_video_output(decision, request)
