"""Synthetic tail seeks with verified source and timeline reads, without frame reuse."""

from __future__ import annotations

import hashlib
import re
import shutil
import tempfile
from fractions import Fraction
from pathlib import Path
from time import perf_counter_ns
from typing import Any

from ai_scientist.protocol.canonical_json import canonical_content_hash

from .research_git import ResearchGitError
from .research_vcs import ResearchRepository
from .video_evidence import (
    _VideoArtifacts,
    _asset,
    _extract_frames,
    _run_media_tool,
    _stream_time_base,
    _uniform_selection,
    register_video_asset,
)
from .video_timeline import _find_timeline, index_video_timeline

VIDEO_SEEK_EVAL_PROTOCOL = "xscientist.video-seek-eval.v1"
_CASES = ((30, 160, 90), (120, 320, 180))
_FPS = 10
_GOP = 20
_FRAMES = 5
_TAIL_SECONDS = 1.5


def _elapsed_ms(start: int) -> float:
    return round((perf_counter_ns() - start) / 1_000_000, 3)


def _version(tool: str) -> str | None:
    output = _run_media_tool(tool, ["-version"], timeout=10)
    version = re.match(r"\w+ version ([A-Za-z0-9_.+-]{1,64})(?:\s|$)", output)
    return version[1] if version else None


def _render(path: Path, duration: int, width: int, height: int) -> None:
    # A moving background exercises frame identity even outside the white flash.
    flash = duration * _FPS - 6
    _run_media_tool(
        "ffmpeg",
        [
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=size={width}x{height}:rate={_FPS}:duration={duration}",
            "-vf",
            f"drawbox=color=white:t=fill:enable='eq(n,{flash})'",
            "-c:v",
            "ffv1",
            "-g",
            str(_GOP),
            "-threads",
            "1",
            str(path),
        ],
        timeout=60,
    )


def _fingerprint(path: Path, seconds: float, base: Fraction) -> dict[str, Any]:
    from PIL import Image

    # _extract_frames reports seconds derived from integral, normalized PTS.
    tick = round(Fraction(seconds) / base)
    if float(tick * base) != seconds:
        raise ResearchGitError("decoded timestamp does not match the stream time base")
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        return {
            "timestamp_seconds": seconds,
            "pts": tick,
            "width": rgb.width,
            "height": rgb.height,
            "pixel_hash": "sha256:" + hashlib.sha256(rgb.tobytes()).hexdigest(),
            "white": all(low > 240 for low, _ in rgb.getextrema()),
        }


def _read_tail(
    repo: ResearchRepository,
    asset_id: str,
    duration: int,
    *,
    index_id: str | None = None,
) -> tuple[dict[str, Any], float | None]:
    """Use one direct decoder invocation in a fresh directory. Never retry a seek."""
    started = perf_counter_ns()
    asset = _asset(repo, asset_id)
    media = asset["payload"]["media"]
    base = _stream_time_base(media["time_base"])
    artifacts = _VideoArtifacts(repo)
    source = artifacts.path(asset["payload"]["content_hash"])
    start = duration - _TAIL_SECONDS
    targets = _uniform_selection(start, duration, _FRAMES)
    seek = None
    reuse_ms = None
    if index_id is not None:
        lookup = perf_counter_ns()
        timeline = _find_timeline(repo, asset, artifacts)
        if timeline is None or timeline.record["object_id"] != index_id:
            raise ResearchGitError("seek evaluation requires its verified timeline")
        seek = timeline.seek(targets, duration)
        if seek is None:
            raise ResearchGitError("seek evaluation requires a noninitial keyframe")
        reuse_ms = _elapsed_ms(lookup)
    with tempfile.TemporaryDirectory(prefix="xsci-seek-frames-") as directory:
        decode = perf_counter_ns()
        frames, _ = _extract_frames(
            source,
            Path(directory),
            start=start,
            end=duration,
            count=len(targets),
            stream_index=media["stream_index"],
            stream_base=base,
            seek=seek,
        )
        decode_ms = _elapsed_ms(decode)
        rows = [_fingerprint(path, seconds, base) for path, seconds in frames]
    return {
        "frames": rows,
        "seek_seconds": float(seek.absolute_time) if seek else None,
        "decode_ms": decode_ms,
        "total_ms": _elapsed_ms(started),
    }, reuse_ms


def _case(root: Path, duration: int, width: int, height: int) -> dict[str, Any]:
    source = root / "tail.mkv"
    _render(source, duration, width, height)
    repo = ResearchRepository.init(
        root / "study",
        question="Does indexed extraction preserve tail frames?",
        git_user_name="Offline evaluation",
        git_user_email="video@example.invalid",
    )
    asset = register_video_asset(repo.path, source, commit=False)["object"].object_id
    sequential, _ = _read_tail(repo, asset, duration)
    started = perf_counter_ns()
    timeline = index_video_timeline(repo.path, asset, commit=False)
    build_ms = _elapsed_ms(started)
    info = timeline["operation"]
    if info["cache_hit"]:
        raise ResearchGitError("seek evaluation expected a fresh timeline")
    indexed, reuse_ms = _read_tail(
        repo, asset, duration, index_id=timeline["object"].object_id
    )
    left, right = sequential["frames"], indexed["frames"]
    expected = _uniform_selection(duration - _TAIL_SECONDS, duration, _FRAMES)
    pts_match = [row["pts"] for row in left] == [row["pts"] for row in right] and [
        row["timestamp_seconds"] for row in left
    ] == expected
    pixels_match = len(left) == len(right) == _FRAMES and all(
        (a["width"], a["height"], a["pixel_hash"])
        == (b["width"], b["height"], b["pixel_hash"])
        for a, b in zip(left, right)
    )
    flash_seconds = duration - 0.6
    flash_detected = all(
        [row["timestamp_seconds"] for row in frames if row["white"]] == [flash_seconds]
        for frames in (left, right)
    )
    return {
        "duration_seconds": duration,
        "width": width,
        "height": height,
        "time_base": info["time_base"],
        "frame_count": info["frame_count"],
        "keyframe_count": info["keyframe_count"],
        "flash_seconds": flash_seconds,
        "requested_seconds": expected,
        "index_build_ms": build_ms,
        "index_reuse_ms": reuse_ms,
        "sequential": sequential,
        "indexed": indexed,
        "pts_match": pts_match,
        "pixel_hashes_match": pixels_match,
        "flash_detected": flash_detected,
        "completed": pts_match and pixels_match and flash_detected,
    }


def evaluate_video_seeks() -> dict[str, Any]:
    """Measure one cold index build and two uncached tail reads per synthetic clip."""
    for tool in ("ffmpeg", "ffprobe", "git"):
        if shutil.which(tool) is None:
            raise ResearchGitError(f"{tool} is required for video seek evaluation")
    try:
        from PIL import Image
    except ImportError:
        raise ResearchGitError("Pillow is required for video seek evaluation") from None
    cases = []
    for fixture in _CASES:
        try:
            with tempfile.TemporaryDirectory(prefix="xsci-seek-eval-") as directory:
                cases.append(_case(Path(directory), *fixture))
        except (OSError, ResearchGitError):
            raise ResearchGitError(
                f"could not evaluate the {fixture[0]}s synthetic video without fallback"
            ) from None
    comparison = [
        {
            "duration_seconds": case["duration_seconds"],
            "time_base": case["time_base"],
            "sequential": case["sequential"]["frames"],
            "indexed": case["indexed"]["frames"],
        }
        for case in cases
    ]
    report = {
        "protocol_kind": VIDEO_SEEK_EVAL_PROTOCOL,
        "completed": all(case["completed"] for case in cases),
        "fixture": {
            "codec": "ffv1",
            "fps": _FPS,
            "gop": _GOP,
            "pillow": Image.__version__,
            "ffmpeg": _version("ffmpeg"),
            "ffprobe": _version("ffprobe"),
        },
        "cases": cases,
        "comparison_hash": canonical_content_hash(comparison),
        "limitations": (
            "Synthetic frames only. Each arm decodes once without frame reuse or fallback. "
            "Decode time includes FFmpeg startup, scaling and PNG writes. Total read time "
            "includes source verification, decoding, RGB hashing and indexed lookup when "
            "applicable. Index reuse time is part of the indexed total. First index build "
            "is separate. Sequential runs first. OS caches and machine load affect timings."
        ),
    }
    report["report_hash"] = canonical_content_hash(report)
    return report
