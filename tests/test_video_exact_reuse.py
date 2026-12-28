"""Cross-window event reuse must preserve the exact full-frame input contract."""

from __future__ import annotations

import base64
import io
from unittest import mock

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash
from tests.test_video_inspection import provider
from tests.test_video_retrieval import import_text, study
from tests.test_video_timeline import video_file as vfr_file
from tests.test_video_workflow import pillow_image, pixel_reader, video_file
from xscientist import video_evidence, video_planning
from xscientist.research_git import ResearchGitError
from xscientist.video_crops import crop_video_evidence
from xscientist.video_evidence import (
    TIME_ORIGIN,
    record_video_evidence,
    register_video_asset,
)
from xscientist.video_planning import plan_video_inspection, run_video_inspection
from xscientist.video_shots import extract_video_shots
from xscientist.video_timeline import index_video_timeline


def _sample(repo, asset, start, end, targets=None):
    return record_video_evidence(
        repo.path,
        asset,
        start_seconds=start,
        end_seconds=end,
        max_frames=len(targets) if targets else 1,
        requested_seconds=targets,
        result="Stored sample. " * 32,
        commit=False,
    )["object"].object_id


def _request(repo, asset, index):
    return dict(
        repo=repo.path,
        asset_id=asset,
        event_index_id=index,
        query="Check the flash.",
        start_seconds=0,
        end_seconds=4,
        max_frames=3,
    )


def _inspect(request, client, *, max_decodes=0):
    return run_video_inspection(
        **request,
        max_decodes=max_decodes,
        client=client,
        model="openai_compat/glm-5.3",
        commit=False,
    )["inspection"]


def test_cross_window_reuse_requires_every_point_and_no_foreign_or_cropped_pixels(
    study, video_file, provider, pillow_image
):
    repo, asset = study
    index = extract_video_shots(repo.path, asset)["object"].object_id
    request = _request(repo, asset, index)
    other = register_video_asset(repo.path, video_file, title="A separate source")[
        "object"
    ].object_id
    # A byte-identical source has the whole schedule. The correct asset has
    # both neighboring frames but is initially missing the white flash.
    _sample(repo, other, 0, 4, [1.25, 1.35, 1.45])
    neighbors = _sample(repo, asset, 1, 1.6, [1.1, 1.25, 1.3, 1.4, 1.45])
    assert not plan_video_inspection(**request, max_decodes=0)["actions"]
    assert plan_video_inspection(**request, max_decodes=1)["planned_decodes"] == 1
    flash = _sample(repo, asset, 1.35, 1.6)
    crop_video_evidence(
        repo.path, flash, roi={"x": 0, "y": 0, "width": 0.5, "height": 1}, commit=False
    )
    before = len(repo.objects(kind="evidence"))
    with mock.patch.object(
        video_evidence, "_run_media_tool", side_effect=AssertionError
    ):
        with mock.patch.object(
            video_evidence,
            "_verify_pointer_object",
            wraps=video_evidence._verify_pointer_object,
        ) as verify:
            plan = plan_video_inspection(**request, max_decodes=0)
        source_hash = repo.get(asset)["payload"]["content_hash"]
        assert sum(call.args[1] == source_hash for call in verify.call_args_list) == 1
        [action] = plan["actions"]
        assert action["tool"] == "inspect_existing_evidence"
        assert set(action["evidence_ids"]) == {neighbors, flash}
        assert [
            (r["timestamp_seconds"], r["evidence_id"]) for r in action["frame_refs"]
        ] == [(1.25, neighbors), (1.35, flash), (1.45, neighbors)]
        receipt = _inspect(request, provider, max_decodes=1)
    assert receipt["preparation"]["decode_operations"] == 0
    assert receipt["preparation"]["existing_frame_refs"] == 3
    assert receipt["frame_count"] == 3
    assert len(repo.objects(kind="evidence")) == before
    sent = provider.chat.completions.create.call_args.kwargs["messages"][-1]["content"]
    images = [part["image_url"]["url"] for part in sent if part["type"] == "image_url"]
    frames = [row for item in receipt["items"] for row in item["frames"]]
    white = []
    for frame, url in zip(frames, images, strict=True):
        with pillow_image.open(
            io.BytesIO(base64.b64decode(url.split(",", 1)[1]))
        ) as image:
            if image.convert("L").getpixel((0, 0)) > 240:
                white.append(frame["timestamp_seconds"])
    assert white == [1.35]
    # A fragmented context that would drop an input cannot count as a hit.
    with mock.patch.object(video_planning, "_INSPECTION_TOKENS", 512):
        assert not plan_video_inspection(**request, max_decodes=0)["actions"]
    path = video_evidence._blob(
        repo, repo.get(flash)["payload"]["frames"][0]["artifact_hash"]
    )
    raw = path.read_bytes()
    path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    with pytest.raises(ResearchGitError, match="hash mismatch"):
        _inspect(request, provider)
    provider.chat.completions.create.assert_called_once()


def test_vfr_reuse_needs_verified_first_display_time_and_coalesces_requests(
    study, vfr_file, tmp_path, provider
):
    repo, _ = study
    asset = register_video_asset(repo.path, vfr_file)["object"].object_id
    index = import_text(
        tmp_path,
        repo,
        asset,
        body={
            "time_origin": TIME_ORIGIN,
            "segments": [
                {"start_seconds": 2.3, "end_seconds": 2.4, "text": "Flash trigger"}
            ],
        },
    )["object"].object_id
    request = _request(repo, asset, index)
    # PTS are normalized to the first video frame, two seconds after audio.
    # All three requested times map to 2.5, not the next cached point at 2.75.
    _sample(repo, asset, 2.75, 3)
    assert not plan_video_inspection(**request, max_decodes=0)["actions"]
    timeline = index_video_timeline(repo.path, asset, commit=False)["object"].object_id
    assert not plan_video_inspection(**request, max_decodes=0)["actions"]
    evidence = _sample(repo, asset, 0, 4, [2.2, 2.3, 2.4])
    # Even an identical earlier request is not a proof of the first display PTS.
    with mock.patch("xscientist.video_timeline._find_timeline", return_value=None):
        assert not plan_video_inspection(**request, max_decodes=0)["actions"]
    with mock.patch.object(
        video_evidence, "_run_media_tool", side_effect=AssertionError
    ):
        plan = plan_video_inspection(**request, max_decodes=0)
        receipt = _inspect(request, provider)
    [action] = plan["actions"]
    assert action["target_seconds"] == [2.2, 2.3, 2.4]
    assert action["timeline_ref"] == timeline
    assert action["evidence_ids"] == [evidence]
    assert plan["planned_frames"] == receipt["frame_count"] == 1
    assert not plan["temporal_pair_budget_available"]
    assert receipt["preparation"]["decode_operations"] == 0
    assert receipt["items"][0]["frames"][0]["timestamp_seconds"] == 2.5
    assert not plan_video_inspection(**{**request, "end_seconds": 2.5}, max_decodes=0)[
        "actions"
    ]
    path = video_evidence._blob(repo, repo.get(timeline)["payload"]["content_hash"])
    raw = path.read_bytes()
    path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    with pytest.raises(ResearchGitError, match="hash mismatch"):
        _inspect(request, provider)
    provider.chat.completions.create.assert_called_once()


def test_conflicting_hashes_override_a_whole_schedule_cache_hit(study, pixel_reader):
    repo, asset = study
    index = extract_video_shots(repo.path, asset)["object"].object_id
    request = _request(repo, asset, index)
    _sample(repo, asset, 1, 2, [1.25, 1.35, 1.45])
    original = _sample(repo, asset, 0, 4, [1.25, 1.35, 1.45])
    [cached] = plan_video_inspection(**request, max_decodes=0)["actions"]
    assert cached["evidence_ids"] == [original]
    record = repo.get(original)
    payload = record["payload"]
    payload["frames"][1]["artifact_hash"] = payload["frames"][0]["artifact_hash"]
    payload["artifact_hashes"] = sorted(
        {
            payload["source_content_hash"],
            *(f["artifact_hash"] for f in payload["frames"]),
        }
    )
    payload.pop("evidence_hash")
    payload["evidence_hash"] = canonical_content_hash(payload)
    repo.record("evidence", payload, state="completed", relations=record["relations"])
    with pytest.raises(ResearchGitError, match="no video inputs"):
        _inspect(request, pixel_reader)
    pixel_reader.chat.completions.create.assert_not_called()
    with mock.patch.object(
        video_evidence, "_extract_frames", wraps=video_evidence._extract_frames
    ) as decode:
        receipt = _inspect(request, pixel_reader, max_decodes=1)
    decode.assert_called_once()
    assert receipt["preparation"]["decode_operations"] == 1
    assert receipt["items"][0]["frames"] == repo.get(original)["payload"]["frames"]
