"""Local FFmpeg scene-change cues on a registered video's presentation timeline."""

from __future__ import annotations

import re
from fractions import Fraction
from pathlib import Path
from typing import Any

from .research_git import ResearchGitError
from .research_vcs import ResearchRepository
from .video_evidence import _VideoArtifacts, _number, _run_media_tool
from .video_extractors import _store_markers, _window
from .video_retrieval import _point_end

SHOT_PRODUCER = "xscientist.ffmpeg-scene"
_FRAME = re.compile(r"frame:(\d+)\s+pts:(\d+)\s+pts_time:\S+")
_SCORE = re.compile(r"lavfi\.scene_score=(0(?:\.\d+)?|1(?:\.0+)?)")


def _first_tick(seconds: float, time_base: Fraction) -> int:
    """Round-trip the same float representation used by decoded frame refs."""
    tick = Fraction(seconds) // time_base
    return tick + int(float(tick * time_base) < seconds)


def _scene_markers(
    report: str,
    *,
    time_base: Fraction,
    start: float,
    end: float,
    threshold: float,
    limit: int,
) -> list[dict[str, Any]]:
    """Use integer PTS instead of FFmpeg's rounded display time."""
    lines = report.strip().splitlines()
    if len(lines) % 2 or len(lines) > 2 * limit:
        raise ResearchGitError("FFmpeg returned incomplete or excessive scene metadata")
    markers = []
    for offset in range(0, len(lines), 2):
        frame = _FRAME.fullmatch(lines[offset].strip())
        score = _SCORE.fullmatch(lines[offset + 1].strip())
        if not frame or not score or frame[1] != str(offset // 2) or len(frame[2]) > 19:
            raise ResearchGitError("FFmpeg returned invalid scene metadata")
        timestamp = float(int(frame[2]) * time_base)
        if (
            not start <= timestamp < end
            or (markers and timestamp <= markers[-1]["start_seconds"])
            or float(score[1]) + 0.000001 < threshold
        ):
            raise ResearchGitError(
                "FFmpeg scene metadata falls outside the requested scan"
            )
        markers.append(
            {
                "start_seconds": timestamp,
                "end_seconds": _point_end(timestamp, end),
                "text": f"Visual change candidate (FFmpeg scene score {score[1]}).",
            }
        )
    return markers


def extract_video_shots(
    repo: str | Path,
    asset_id: str,
    *,
    start_seconds: float = 0,
    end_seconds: float | None = None,
    threshold: float = 0.3,
    max_candidates: int = 32,
    commit: bool = True,
) -> dict[str, Any]:
    """Index sparse visual changes. A scene score cannot identify a semantic event."""
    threshold = _number(threshold, "threshold", positive=True)
    if threshold > 1:
        raise ResearchGitError("scene threshold must be in (0, 1]")
    if type(max_candidates) is not int or not 1 <= max_candidates <= 128:
        raise ResearchGitError("max_candidates must be between 1 and 128")
    repository = ResearchRepository(repo)
    asset, start, end = _window(
        repository, asset_id, start_seconds, end_seconds, commit
    )
    payload = asset["payload"]
    media = payload["media"]
    source = _VideoArtifacts(repository).path(payload["content_hash"])
    if not re.fullmatch(r"[1-9]\d{0,9}/[1-9]\d{0,9}", media["time_base"]):
        raise ResearchGitError("scene detection requires a positive video time base")
    time_base = Fraction(media["time_base"])
    if max(time_base.numerator, time_base.denominator) >= 2**31:
        raise ResearchGitError("video time base exceeds FFmpeg limits")
    start_pts = _first_tick(start, time_base)
    end_pts = _first_tick(end, time_base)
    if end_pts >= 2**53:
        raise ResearchGitError("video timestamp exceeds exact FFmpeg selection range")
    version_info = _run_media_tool("ffmpeg", ["-version"], timeout=10)
    version = re.match(r"ffmpeg version ([A-Za-z0-9_.+-]{1,48})(?:\s|$)", version_info)
    if not version:
        raise ResearchGitError("FFmpeg did not report a usable version")
    # Seeing the preceding frame lets the detector flag a change right at start.
    # The extra hit distinguishes a truncated scan from a full set of candidates.
    limit = max_candidates + 1
    filters = (
        f"settb=expr={time_base.numerator}/{time_base.denominator},"
        f"setpts=PTS-STARTPTS,trim=end_pts={end_pts},"
        f"select='gte(scene,{threshold})*gte(pts,{start_pts})',trim=end_frame={limit},"
        "metadata=mode=print:key=lavfi.scene_score:file=-"
    )
    report = _run_media_tool(
        "ffmpeg",
        [
            "-hide_banner",
            "-nostdin",
            "-v",
            "error",
            "-protocol_whitelist",
            "file,pipe",
            "-i",
            str(source),
            "-map",
            f"0:{media['stream_index']}",
            "-an",
            "-sn",
            "-dn",
            "-vf",
            filters,
            "-frames:v",
            str(limit),
            "-fps_mode",
            "passthrough",
            "-f",
            "null",
            "-",
        ],
        timeout=120,
    )
    detected = _scene_markers(
        report,
        time_base=time_base,
        start=start,
        end=end,
        threshold=threshold,
        limit=limit,
    )
    segments = detected[:max_candidates]
    operation = {
        "status": "indexed" if segments else "no_candidates",
        "asset_id": asset["object_id"],
        "start_seconds": start,
        "end_seconds": end,
        "threshold": threshold,
        "max_candidates": max_candidates,
        "segment_count": len(segments),
        "candidate_seconds": [row["start_seconds"] for row in segments],
        "truncated": len(detected) > len(segments),
        "tool_version": version[1],
        "coverage_kind": "scene_change_candidates",
        "continuous_coverage_established": False,
    }
    if not segments:
        return {"operation": operation}
    saved = _store_markers(
        repository.path,
        asset["object_id"],
        segments,
        kind="shot",
        producer=SHOT_PRODUCER,
        version=f"{version[1]} threshold={threshold} limit={max_candidates} sparse-us-v1",
        commit=commit,
    )
    saved["operation"] = operation
    return saved
