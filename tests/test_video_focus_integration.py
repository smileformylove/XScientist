"""A detected event must reach the actual VLM input even under a tight budget."""

from __future__ import annotations

import shutil
import subprocess
from unittest import mock

import pytest

from tests.test_video_inspection import provider
from tests.test_video_retrieval import study
from tests.test_video_shots import _study as shot_study
from tests.test_video_workflow import pillow_image, pixel_reader, video_file
from xscientist import video_evidence
from xscientist.research_git import ResearchGitError
from xscientist.research_vcs import ResearchRepository
from xscientist.video_planning import plan_video_inspection, run_video_inspection
from xscientist.video_shots import extract_video_shots
from xscientist.video_timeline import index_video_timeline


def _index_flash(repo, asset):
    saved = extract_video_shots(repo.path, asset, start_seconds=1.35)
    assert saved["operation"]["candidate_seconds"] == [1.35]
    return saved["object"].object_id


def test_indexed_flash_reaches_provider_then_reuses_identical_frames(
    study, pixel_reader
):
    repo, asset = study
    index = _index_flash(repo, asset)
    request = dict(
        repo=repo.path,
        asset_id=asset,
        query="Is there a white flash?",
        event_index_id=index,
        start_seconds=0,
        end_seconds=4,
        max_frames=3,
    )
    head = repo.status()["head"]
    with mock.patch.object(
        video_evidence, "_run_media_tool", side_effect=AssertionError
    ):
        plan = plan_video_inspection(**request, max_decodes=1)
    assert repo.status()["head"] == head
    assert plan["planned_decodes"] == 1
    [action] = plan["actions"]
    assert action["target_seconds"] == [1.25, 1.35, 1.45]

    def inspect(max_decodes):
        return run_video_inspection(
            **request,
            max_decodes=max_decodes,
            client=pixel_reader,
            model="openai_compat/glm-5.3",
            structured=True,
        )

    with mock.patch.object(
        video_evidence, "_extract_frames", wraps=video_evidence._extract_frames
    ) as decode:
        first = inspect(1)
    decode.assert_called_once()
    receipt = first["inspection"]
    assert receipt["preparation"]["decode_operations"] == 1
    assert receipt["frame_count"] == 3
    [item] = receipt["items"]
    payload = repo.get(item["evidence_id"])["payload"]
    assert payload["protocol_kind"] == "xscientist.video-evidence.v2"
    assert payload["sampling"]["policy"] == "explicit_first_frame_at_or_after"
    assert payload["sampling"]["requested_seconds"] == action["target_seconds"]
    assert [frame["timestamp_seconds"] for frame in item["frames"]] == action[
        "target_seconds"
    ]
    # pixel_reader only reports white images decoded from the PNGs in the request.
    [finding] = first["observation"]["findings"]
    assert finding["frame_refs"] == [
        {"evidence_id": item["evidence_id"], **item["frames"][1]}
    ]
    with mock.patch.object(
        video_evidence, "_run_media_tool", side_effect=AssertionError
    ):
        repeated = inspect(0)
    assert repeated["plan"]["planned_decodes"] == 0
    assert repeated["inspection"]["preparation"]["decode_operations"] == 0
    assert repeated["inspection"]["items"] == receipt["items"]
    assert repeated["observation"]["findings"] == [finding]
    assert pixel_reader.chat.completions.create.call_count == 2
    assert len(repo.objects(kind="evidence")) == 1
    assert repo.fsck()["ok"]


def test_invalid_event_scope_cannot_fall_back_to_uniform_sampling(
    tmp_path, video_file, provider
):
    repo, asset = shot_study(tmp_path, flashes=(27,), offset=2)
    index = _index_flash(repo, asset)
    other = video_evidence.register_video_asset(
        repo.path, video_file, title="Other run"
    )["object"].object_id
    head = repo.status()["head"]
    with mock.patch.object(
        video_evidence, "_run_media_tool", side_effect=AssertionError
    ):
        # The event belongs to another asset or is right at the excluded endpoint.
        for target, end in ((other, 2), (asset, 1.35)):
            request = dict(
                repo=repo.path,
                asset_id=target,
                query="Is there a white flash?",
                event_index_id=index,
                start_seconds=0,
                end_seconds=end,
                max_frames=3,
                max_decodes=1,
            )
            with pytest.raises(ResearchGitError):
                plan_video_inspection(**request)
            with pytest.raises(ResearchGitError):
                run_video_inspection(
                    **request, client=provider, model="openai_compat/glm-5.3"
                )
    provider.chat.completions.create.assert_not_called()
    assert not repo.objects(kind="evidence")
    assert repo.status()["head"] == head


def test_fractional_event_timestamps_keep_the_exact_frame_before_and_after_indexing(
    tmp_path, pillow_image
):
    if not all(shutil.which(tool) for tool in ("git", "ffmpeg", "ffprobe")):
        pytest.skip("Git and FFmpeg are required")
    clip = tmp_path / "fractional.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=32x32:r=15:d=2",
            "-vf",
            "drawbox=color=white:t=fill:enable='eq(n,1)+eq(n,16)'",
            "-c:v",
            "mpeg4",
            "-g",
            "5",
            str(clip),
        ],
        check=True,
        capture_output=True,
        timeout=20,
    )
    repo = ResearchRepository.init(
        tmp_path / "study",
        question="When does the flash occur?",
        git_user_name="Video Test",
        git_user_email="video@example.invalid",
    )
    asset = video_evidence.register_video_asset(repo.path, clip)["object"].object_id
    # Rounding these targets to nine decimal places moves both past their
    # original PTS and would silently substitute a later black frame.
    for target in (1 / 15, 16 / 15):
        if target > 1:
            index_video_timeline(repo.path, asset)
        saved = video_evidence.record_video_evidence(
            repo.path,
            asset,
            start_seconds=0,
            end_seconds=2,
            max_frames=1,
            requested_seconds=[target],
            result="Sample the expected flash.",
            allow_seek_fallback=False,
        )
        if target > 1:
            assert saved["operation"]["seek_used"] is True
        [frame] = repo.get(saved["object"].object_id)["payload"]["frames"]
        assert frame["timestamp_seconds"] == target
        with pillow_image.open(
            video_evidence._blob(repo, frame["artifact_hash"])
        ) as image:
            assert image.convert("L").getpixel((0, 0)) > 240


def test_ordinary_run_can_inspect_a_one_microsecond_scene_marker(study, pixel_reader):
    repo, asset = study
    _index_flash(repo, asset)
    result = run_video_inspection(
        repo.path,
        asset,
        "visual change",
        max_frames=2,
        max_decodes=1,
        client=pixel_reader,
        model="openai_compat/glm-5.3",
        structured=True,
    )
    [finding] = result["observation"]["findings"]
    [ref] = finding["frame_refs"]
    assert ref["timestamp_seconds"] == 1.35
    assert result["inspection"]["frame_count"] == 1
    assert result["plan"]["protocol_kind"] == "xscientist.video-inspection-plan.v1"
