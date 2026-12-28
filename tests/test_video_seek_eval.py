"""Measure real tail reads without assuming a speedup on any machine."""

from __future__ import annotations

import json
import shutil
from fractions import Fraction
from unittest.mock import Mock, patch

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash
from xscientist import video_seek_eval as evaluation
from xscientist.research_git import ResearchGitError


def test_seek_benchmark_reproduces_pixels_pts_and_flash_without_frame_reuse():
    if not all(shutil.which(tool) for tool in ("git", "ffmpeg", "ffprobe")):
        pytest.skip("Git and FFmpeg are required")
    pytest.importorskip("PIL.Image")
    with patch.object(
        evaluation, "_extract_frames", wraps=evaluation._extract_frames
    ) as decode:
        report = evaluation.evaluate_video_seeks()
    assert report["completed"]
    assert (
        report["comparison_hash"]
        == evaluation.evaluate_video_seeks()["comparison_hash"]
    )
    assert report["report_hash"] == canonical_content_hash(
        {key: value for key, value in report.items() if key != "report_hash"}
    )
    encoded = json.dumps(report, allow_nan=False)
    assert len(encoded) < 16384
    assert "xsci-seek-" not in encoded and ".mkv" not in encoded
    assert decode.call_count == 4
    assert [
        (r["duration_seconds"], r["width"], r["height"]) for r in report["cases"]
    ] == [(30, 160, 90), (120, 320, 180)]
    for i, case in enumerate(report["cases"]):
        sequential, indexed = decode.call_args_list[2 * i : 2 * i + 2]
        assert sequential.args[0] == indexed.args[0]
        assert sequential.args[1] != indexed.args[1]
        assert sequential.kwargs["seek"] is None
        assert indexed.kwargs["seek"] is not None
        left, right = case["sequential"], case["indexed"]
        assert left["seek_seconds"] is None
        assert 0 < right["seek_seconds"] <= case["requested_seconds"][0]
        assert (
            case["pts_match"] and case["pixel_hashes_match"] and case["flash_detected"]
        )
        assert left["frames"] == right["frames"]
        duration = case["duration_seconds"]
        assert case["frame_count"] == duration * 10
        expected = [duration - ticks / 10 for ticks in (15, 12, 9, 6, 3)]
        assert [row["timestamp_seconds"] for row in left["frames"]] == expected
        assert [
            float(row["pts"] * Fraction(case["time_base"])) for row in left["frames"]
        ] == expected
        assert [row["white"] for row in left["frames"]] == [
            False,
            False,
            False,
            True,
            False,
        ]
        assert len({row["pixel_hash"] for row in left["frames"]}) == 5
        assert case["index_build_ms"] >= 0
        assert 0 <= case["index_reuse_ms"] <= right["total_ms"]
        for reading in (left, right):
            assert 0 <= reading["decode_ms"] <= reading["total_ms"]


def test_missing_seek_is_not_replaced_by_sequential_decode(monkeypatch):
    timeline = Mock(record={"object_id": "timeline"})
    timeline.seek.return_value = None
    source = {"payload": {"media": {"time_base": "1/1000"}, "content_hash": "source"}}
    monkeypatch.setattr(evaluation, "_asset", Mock(return_value=source))
    monkeypatch.setattr(evaluation, "_VideoArtifacts", Mock())
    monkeypatch.setattr(evaluation, "_find_timeline", Mock(return_value=timeline))
    decode = Mock()
    monkeypatch.setattr(evaluation, "_extract_frames", decode)
    with pytest.raises(ResearchGitError, match="noninitial keyframe"):
        evaluation._read_tail(Mock(), "asset", 120, index_id="timeline")
    decode.assert_not_called()


@pytest.mark.parametrize("missing", ["git", "ffmpeg", "ffprobe"])
def test_missing_seek_dependencies_are_named(monkeypatch, missing):
    monkeypatch.setattr(shutil, "which", lambda name: None if name == missing else name)
    with pytest.raises(ResearchGitError, match=f"{missing} is required"):
        evaluation.evaluate_video_seeks()


def test_seek_failure_does_not_disclose_paths(monkeypatch):
    pytest.importorskip("PIL.Image")
    monkeypatch.setattr(shutil, "which", lambda name: name)
    monkeypatch.setattr(
        evaluation, "_case", Mock(side_effect=ResearchGitError("/private/canary"))
    )
    with pytest.raises(ResearchGitError, match="without fallback") as error:
        evaluation.evaluate_video_seeks()
    assert "canary" not in str(error.value)
