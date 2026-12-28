from __future__ import annotations

import re
import shutil
import subprocess
from unittest import mock

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash
from ai_scientist.protocol.video import video_payload_issues
from tests.test_video_retrieval import study
from xscientist import video_evidence, video_timeline
from xscientist.research_git import ResearchGitError
from xscientist.video_evidence import record_video_evidence
from xscientist.video_timeline import index_video_timeline


@pytest.fixture(scope="module")
def video_file(tmp_path_factory):
    if not all(shutil.which(tool) for tool in ("git", "ffmpeg", "ffprobe")):
        pytest.skip("Git and FFmpeg are required")
    # Audio starts at zero. Stream 1 starts two seconds later and has uneven
    # gaps (500 ms, 250 ms, 250 ms). The final video frame is at 5.75 s.
    path = tmp_path_factory.mktemp("timeline") / "delayed.mkv"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=8000:cl=mono:d=6",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=32x24:rate=4:duration=3",
            "-vf",
            "setpts='PTS+ceil(N/3)+2/TB'",
            "-map",
            "0:a",
            "-map",
            "1:v",
            "-fps_mode",
            "passthrough",
            "-c:a",
            "pcm_s16le",
            "-c:v",
            "ffv1",
            "-g",
            "3",
            str(path),
        ],
        check=True,
        capture_output=True,
        timeout=20,
    )
    return path


def _tail(repo, asset, *, reuse_frames=False, allow_seek_fallback=True):
    return record_video_evidence(
        repo.path,
        asset,
        start_seconds=2.4,
        end_seconds=4,
        max_frames=4,
        result="Collect the last four samples.",
        reuse_frames=reuse_frames,
        allow_seek_fallback=allow_seek_fallback,
    )


def _frames(repo, saved):
    return repo.get(saved["object"].object_id)["payload"]["frames"]


def test_opt_in_seek_matches_sequential_frames_through_the_last_vfr_frame(study):
    repo, asset = study
    tool = video_evidence._run_media_tool
    with mock.patch.object(video_evidence, "_run_media_tool", wraps=tool) as run:
        sequential = _tail(repo, asset)
    assert all("-ss" not in call.args[1] for call in run.call_args_list)
    assert "timeline_ref" not in sequential["operation"]
    expected = _frames(repo, sequential)
    assert [row["timestamp_seconds"] for row in expected] == [2.5, 3, 3.5, 3.75]

    saved = index_video_timeline(repo.path, asset)
    ref = saved["object"].object_id
    record = repo.get(ref)
    source = repo.get(asset)["payload"]
    payload = record["payload"]
    assert payload["source_content_hash"] == source["content_hash"]
    assert payload["probe_version"] == source["media"]["probe_version"]
    assert payload["stream_index"] == 1 and payload["time_base"] == "1/1000"
    assert payload["first_pts"] == 2000
    assert payload["frame_count"] == 12 and payload["keyframe_count"] == 4
    assert {"type": "derived_from", "target": asset} in record["relations"]
    assert not saved["operation"]["cache_hit"]
    with mock.patch.object(video_timeline, "_probe_frames", side_effect=AssertionError):
        repeated = index_video_timeline(repo.path, asset)
    assert repeated["operation"]["cache_hit"]
    assert repeated["object"].object_id == ref and not repeated["object"].created
    with mock.patch.object(video_evidence, "_run_media_tool", wraps=tool) as run:
        fast = _tail(repo, asset)
    assert fast["operation"]["timeline_ref"] == ref
    assert fast["operation"]["seek_used"] is True
    assert fast["operation"]["decode_attempts"] == 1
    [command] = [call.args[1] for call in run.call_args_list if "-i" in call.args[1]]
    assert command.index("-ss") < command.index("-i")
    assert command[command.index("-ss") + 1] == "4.000000"
    assert _frames(repo, fast) == expected
    with mock.patch.object(
        video_evidence, "_run_media_tool", side_effect=AssertionError
    ):
        cached = _tail(repo, asset, reuse_frames=True)
    assert cached["operation"]["cache_hit"] and _frames(repo, cached) == expected
    assert repo.fsck()["ok"]


def test_unexpected_seek_pts_discards_partial_output_and_retries_from_start(study):
    repo, asset = study
    index_video_timeline(repo.path, asset)
    tool = video_evidence._run_media_tool
    attempts = []

    def shifted(name, args, *, timeout):
        result = tool(name, args, timeout=timeout)
        if "-i" in args:
            attempts.append("-ss" in args)
        if "-ss" in args:
            # Still inside the interval, but one tick different from the indexed PTS.
            return re.sub(r"\bpts:\s*2500\b", "pts: 2501", result, count=1)
        return result

    with mock.patch.object(video_evidence, "_run_media_tool", side_effect=shifted):
        with pytest.raises(ResearchGitError, match="indexed timeline"):
            _tail(repo, asset, allow_seek_fallback=False)
        assert attempts == [True]
        assert not repo.objects(kind="evidence")
        attempts.clear()
        saved = _tail(repo, asset)
    assert attempts == [True, False]
    assert saved["operation"]["seek_used"] is False
    assert saved["operation"]["decode_attempts"] == 2
    assert [row["timestamp_seconds"] for row in _frames(repo, saved)] == [
        2.5,
        3,
        3.5,
        3.75,
    ]


def test_corrupt_timeline_or_forged_origin_fails_before_decoder(study):
    repo, asset = study
    indexed = index_video_timeline(repo.path, asset)
    record = repo.get(indexed["object"].object_id)
    payload = record["payload"]
    path = video_evidence._blob(repo, payload["content_hash"])
    payload["first_pts"] += 1
    payload.pop("source_hash")
    payload["source_hash"] = canonical_content_hash(payload)
    assert not video_payload_issues("source_snapshot", payload)
    with mock.patch.object(
        video_evidence, "_extract_frames", side_effect=AssertionError
    ):
        with mock.patch.object(video_timeline, "_video_objects", return_value=[record]):
            with pytest.raises(ResearchGitError, match="content binding"):
                _tail(repo, asset)
        raw = path.read_bytes()
        path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
        with pytest.raises(ResearchGitError, match="hash mismatch"):
            _tail(repo, asset)
        with pytest.raises(ResearchGitError, match="hash mismatch"):
            index_video_timeline(repo.path, asset)
    assert not repo.objects(kind="evidence")


def test_excessive_probe_does_not_record_partial_index(study, monkeypatch):
    repo, asset = study
    head = repo.status()["head"]
    monkeypatch.setattr(video_timeline, "_MAX_FRAMES", 1)
    with pytest.raises(ResearchGitError, match="exceeds"):
        index_video_timeline(repo.path, asset)
    assert repo.status()["head"] == head
    assert len(repo.objects(kind="source_snapshot")) == 1


def test_timeline_points_require_exact_monotonic_ticks_and_binary_flags():
    row = video_timeline._ROW.pack
    for body in (
        b"",
        b"short",
        row(1, 2),
        row(1, 1) * 2,
        row(2, 1) + row(1, 0),
        row(2**53, 1),
        row(-1, 1) + row(2**53 - 1, 0),
    ):
        with pytest.raises(ResearchGitError):
            video_timeline._points(body)
