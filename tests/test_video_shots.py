"""Offline FFmpeg scene detection on known, frame-accurate fixtures."""

from __future__ import annotations

import json
import shutil
import subprocess
from fractions import Fraction

import pytest

from xscientist.research_git import ResearchGitError
from xscientist.research_vcs import ResearchRepository
from xscientist.video_evidence import _blob, register_video_asset
from xscientist.video_retrieval import search_video_evidence
from xscientist.video_shots import (
    SHOT_PRODUCER,
    _first_tick,
    _scene_markers,
    extract_video_shots,
)


def _study(tmp_path, *, flashes=(), offset=0):
    if not all(shutil.which(tool) for tool in ("git", "ffmpeg", "ffprobe")):
        pytest.skip("Git and FFmpeg are required")
    filters = []
    if flashes:
        select = "+".join(f"eq(n,{n})" for n in flashes)
        filters.append(f"drawbox=color=white:t=fill:enable='{select}'")
    filters.append(f"setpts=PTS+{offset}/TB")
    video = tmp_path / "private-clip.mkv"
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=32x32:r=20:d=4",
            "-vf",
            ",".join(filters),
            "-c:v",
            "ffv1",
            str(video),
        ],
        check=True,
        capture_output=True,
        timeout=20,
    )
    repo = ResearchRepository.init(
        tmp_path / "study",
        question="Visual change",
        git_user_name="Video Test",
        git_user_email="video@example.invalid",
    )
    return repo, register_video_asset(repo.path, video)["object"].object_id


def test_actual_flash_at_left_boundary_recovers_first_decoded_origin(tmp_path):
    repo, asset = _study(tmp_path, flashes=(27,), offset=2)
    head = repo.status()["head"]
    none = extract_video_shots(repo.path, asset, end_seconds=1.35)
    assert none["operation"]["status"] == "no_candidates"
    assert repo.status()["head"] == head
    saved = extract_video_shots(repo.path, asset, start_seconds=1.35)
    operation = saved["operation"]
    assert operation["candidate_seconds"] == [1.35]
    assert not operation["continuous_coverage_established"]
    assert not operation["truncated"]
    assert saved["checkpoint"].committed
    item = repo.get(saved["object"].object_id)
    assert item["payload"]["producer"]["name"] == SHOT_PRODUCER
    assert operation["tool_version"] in item["payload"]["producer"]["version"]
    assert "threshold=0.3" in item["payload"]["producer"]["version"]
    assert "private-clip" not in json.dumps([operation, item])
    [hit] = search_video_evidence(repo.path, "visual change", asset_ids=[asset])[
        "results"
    ]
    assert hit["text_kind"] == "shot"
    assert hit["verification_status"] == "unverified_source_text"
    assert hit["selector"]["start_seconds"] == 1.35
    assert hit["selector"]["end_seconds"] == pytest.approx(1.350001, abs=1e-12)
    assert repo.fsck()["ok"]
    path = _blob(repo, item["payload"]["source_content_hash"])
    raw = path.read_bytes()
    path.write_bytes(bytes([raw[0] ^ 1]) + raw[1:])
    with pytest.raises(ResearchGitError, match="hash mismatch"):
        extract_video_shots(repo.path, asset)


def test_blank_video_never_creates_a_shot_index(tmp_path):
    repo, asset = _study(tmp_path)
    head = repo.status()["head"]
    saved = extract_video_shots(repo.path, asset)
    assert "object" not in saved
    assert saved["operation"]["candidate_seconds"] == []
    assert saved["operation"]["status"] == "no_candidates"
    assert not saved["operation"]["continuous_coverage_established"]
    assert repo.status()["head"] == head
    assert len(repo.objects(kind="source_snapshot")) == 1


def test_max_candidates_reports_extra_hit_and_no_commit(tmp_path):
    repo, asset = _study(tmp_path, flashes=(3, 27, 50))
    head = repo.status()["head"]
    saved = extract_video_shots(repo.path, asset, max_candidates=2, commit=False)
    assert saved["operation"]["candidate_seconds"] == [0.15, 1.35]
    assert saved["operation"]["truncated"]
    assert saved["checkpoint"] is None
    assert repo.status()["head"] == head
    assert not repo.objects(kind="evidence")


@pytest.mark.parametrize(
    "options",
    [
        {"threshold": -0.1},
        {"threshold": 0},
        {"threshold": 1.01},
        {"threshold": True},
        {"threshold": float("nan")},
        {"max_candidates": 0},
        {"max_candidates": True},
        {"max_candidates": 129},
    ],
)
def test_unsafe_detector_values_rejected_before_io(tmp_path, options):
    with pytest.raises(ResearchGitError):
        extract_video_shots(tmp_path, "unused", **options)


@pytest.mark.parametrize(
    "diagnostics",
    [
        "private-path-canary",
        "frame:0 pts:90000 pts_time:1\nlavfi.scene_score=0.100000",
        "frame:0 pts:180000 pts_time:2\nlavfi.scene_score=1.000000",
        "frame:0 pts:90000 pts_time:1\nlavfi.scene_score=1.000000\nframe:1 pts:90000 pts_time:1\nlavfi.scene_score=1.000000",
    ],
)
def test_reject_malformed_or_inconsistent_ffmpeg_rows(diagnostics):
    with pytest.raises(ResearchGitError) as exc:
        _scene_markers(
            diagnostics,
            time_base=Fraction(1, 90000),
            start=0,
            end=2,
            threshold=0.3,
            limit=3,
        )
    assert "private-path-canary" not in str(exc.value)


def test_scene_markers_use_integer_pts_even_when_ffmpeg_display_rounds():
    [marker] = _scene_markers(
        "frame:0 pts:90001 pts_time:1.00001\nlavfi.scene_score=0.500000",
        time_base=Fraction(1, 90000),
        start=0,
        end=2,
        threshold=0.3,
        limit=1,
    )
    assert marker["start_seconds"] == 90001 / 90000


def test_partial_seconds_round_trip_the_same_decoded_tick():
    # 1/15 converts to a decimal slightly above the exact rational time.
    base = Fraction(1, 15)
    assert _first_tick(float(base), base) == 1
    assert _first_tick(float(base) + 1e-9, base) == 2
