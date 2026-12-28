"""Opt-in, content-bound PTS and keyframe indexes for precise video seeks."""

from __future__ import annotations

import hashlib
import math
import re
import shutil
import struct
import subprocess
import tempfile
from array import array
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from threading import Timer
from typing import Any, Sequence

from ai_scientist.protocol.canonical_json import (
    canonical_content_hash,
    canonical_json_bytes,
)
from ai_scientist.protocol.video import video_payload_issues
from ai_scientist.utils.safe_files import BoundedFileError, read_bounded_regular_file

from .research_commands import _ensure_direct_save_is_safe
from .research_git import ResearchGitError
from .research_vcs import ResearchRepository
from .video_evidence import (
    TIME_ORIGIN,
    _asset,
    _save,
    _video_objects,
    _VideoArtifacts,
    _first_tick,
)

VIDEO_TIMELINE_PROTOCOL = "xscientist.video-timeline.v1"
_MAX_FRAMES = 1_000_000
_MAX_TICKS = 2**53 - 1  # FFmpeg filter expressions represent PTS as doubles.
_ROW = struct.Struct(">qB")  # int64 display PTS in stream ticks, then one keyframe flag
_FIELDS = (
    "protocol_kind",
    "source_content_hash",
    "time_origin",
    "time_base",
    "stream_index",
    "probe_version",
    "first_pts",
    "frame_count",
    "keyframe_count",
)


@dataclass(frozen=True)
class FrameSeek:
    absolute_time: str
    first_pts: int
    time_base: Fraction
    expected_pts: tuple[int, ...]


@dataclass
class _Timeline:
    record: dict[str, Any]
    pts: array
    keyframes: array

    @property
    def time_base(self) -> Fraction:
        return Fraction(self.record["payload"]["time_base"])

    def resolve_pts(self, targets: Sequence[float], end: float) -> tuple[int, ...]:
        """Map ordered targets to actual normalized display ticks, retaining repeats."""
        base = self.time_base
        first = self.pts[0]
        expected = []
        for value in targets:
            ticks = first + _first_tick(value, base)
            position = bisect_left(self.pts, ticks)
            if position == len(self.pts):
                break
            normalized = self.pts[position] - first
            if float(normalized * base) >= end:
                break
            expected.append(normalized)
        return tuple(expected)

    def seek(self, targets: Sequence[float], end: float) -> FrameSeek | None:
        """Resolve first-at-or-after targets using actual decoded ticks, never FPS."""
        base = self.time_base
        first = self.pts[0]
        start_ticks = first + _first_tick(targets[0], base)
        index = bisect_right(self.keyframes, start_ticks) - 1
        if index < 0 or self.keyframes[index] <= max(0, first):
            return None
        # Round down to a microsecond so that the demuxer cannot seek past the keyframe.
        micros = math.floor(self.keyframes[index] * base * 1_000_000)
        seconds, fraction = divmod(micros, 1_000_000)
        expected = tuple(dict.fromkeys(self.resolve_pts(targets, end)))
        if not expected:
            return None
        return FrameSeek(f"{seconds}.{fraction:06d}", first, base, expected)


def _probe_frames(source: Path, media: dict[str, Any]) -> tuple[str, bytearray]:
    """Stream a bounded ffprobe dump. No unrestricted JSON capture or temporary log."""
    binary = shutil.which("ffprobe")
    if not binary:
        raise ResearchGitError("ffprobe is required to build a video timeline")
    command = [
        binary,
        "-v",
        "error",
        "-protocol_whitelist",
        "file,pipe",
        "-select_streams",
        str(media["stream_index"]),
        "-show_program_version",
        "-show_entries",
        "program_version=version:stream=index,time_base:frame=key_frame,pts:frame_side_data=",
        "-of",
        "compact=p=1:nk=1",
        str(source),
    ]
    stream = f"stream|{media['stream_index']}|{media['time_base']}".encode()
    frames = bytearray()
    try:
        with subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        ) as process:
            timer = Timer(900, process.kill)
            timer.start()
            try:
                output = process.stdout
                assert output is not None
                version = output.readline(256).strip()
                if not version.startswith(b"program_version|"):
                    raise ResearchGitError("missing timeline probe version")
                for _ in range(2 * _MAX_FRAMES + 2):
                    raw = output.readline(256)
                    if not raw:
                        raise ResearchGitError("incomplete video timeline")
                    line = raw.strip()
                    if line == stream:
                        break
                    if not line:
                        continue
                    match = re.fullmatch(rb"frame\|([01])\|(-?\d{1,16})\|*", line)
                    if not match or len(frames) >= _MAX_FRAMES * _ROW.size:
                        raise ResearchGitError(
                            "invalid frame PTS or timeline exceeds 1000000 frames"
                        )
                    frames.extend(_ROW.pack(int(match[2]), int(match[1])))
                else:
                    raise ResearchGitError(
                        "video timeline probe exceeded its output limit"
                    )
                if output.read(1) or process.wait() or not frames:
                    raise ResearchGitError(
                        "ffprobe did not return one complete video timeline"
                    )
                return version.split(b"|", 1)[1].decode("utf-8"), frames
            finally:
                timer.cancel()
                if process.poll() is None:
                    process.kill()
    except (OSError, ValueError) as exc:
        raise ResearchGitError("ffprobe could not produce a video timeline") from exc


def _points(body: bytes | bytearray | memoryview) -> tuple[array, array]:
    pts, keys = array("q"), array("q")
    if not body or len(body) % _ROW.size or len(body) > _MAX_FRAMES * _ROW.size:
        raise ResearchGitError("invalid video timeline size")
    for tick, key in _ROW.iter_unpack(body):
        if key > 1 or abs(tick) > _MAX_TICKS or (pts and tick <= pts[-1]):
            raise ResearchGitError(
                "video timeline requires strictly increasing display PTS"
            )
        pts.append(tick)
        if key:
            keys.append(tick)
    if pts[-1] - pts[0] > _MAX_TICKS:
        raise ResearchGitError(
            "video timeline timestamps exceed exact filter precision"
        )
    return pts, keys


def _header(payload: dict[str, Any]) -> bytes:
    return canonical_json_bytes({key: payload[key] for key in _FIELDS}) + b"\n"


def _find_timeline(
    repository: ResearchRepository, asset: dict[str, Any], artifacts: _VideoArtifacts
) -> _Timeline | None:
    candidates = [
        row
        for row in _video_objects(repository, "source_snapshot")
        if row["payload"].get("protocol_kind") == VIDEO_TIMELINE_PROTOCOL
        and row["payload"].get("source_id") == asset["object_id"]
        and row["state"] in {"completed", "verified", "promoted"}
    ]
    if not candidates:
        return None
    row = max(candidates, key=lambda item: (item["created_at"], item["object_id"]))
    payload = row["payload"]
    source = asset["payload"]
    if (
        video_payload_issues("source_snapshot", payload)
        or payload["source_content_hash"] != source["content_hash"]
        or payload["stream_index"] != source["media"]["stream_index"]
        or payload["time_base"] != source["media"]["time_base"]
        or {"type": "derived_from", "target": asset["object_id"]}
        not in row["relations"]
    ):
        raise ResearchGitError("video timeline source binding mismatch")
    artifacts.path(source["content_hash"])
    try:
        raw = read_bounded_regular_file(
            artifacts.path(payload["content_hash"]),
            maximum=4096 + _ROW.size * _MAX_FRAMES,
            label="video_timeline",
        )
    except BoundedFileError as exc:
        raise ResearchGitError("video timeline artifact is unavailable") from exc
    header = _header(payload)
    if (
        not raw.startswith(header)
        or "sha256:" + hashlib.sha256(raw).hexdigest() != payload["content_hash"]
    ):
        raise ResearchGitError("video timeline content binding mismatch")
    pts, keys = _points(memoryview(raw)[len(header) :])
    if (
        len(pts) != payload["frame_count"]
        or len(keys) != payload["keyframe_count"]
        or pts[0] != payload["first_pts"]
    ):
        raise ResearchGitError("video timeline points do not match the index")
    return _Timeline(row, pts, keys)


def index_video_timeline(
    repo: str | Path, asset_id: str, *, commit: bool = True
) -> dict[str, Any]:
    """Index decoded presentation times once, or reuse a verified local index."""
    repository = ResearchRepository(repo)
    _ensure_direct_save_is_safe(repository, commit=commit)
    asset = _asset(repository, asset_id)
    artifacts = _VideoArtifacts(repository)
    source_hash = asset["payload"]["content_hash"]
    source = artifacts.path(source_hash)
    existing = _find_timeline(repository, asset, artifacts)
    with tempfile.TemporaryDirectory(prefix="xsci-video-timeline-") as temporary:
        files = []
        if existing:
            payload = existing.record["payload"]
        else:
            media = asset["payload"]["media"]
            version, body = _probe_frames(source, media)
            pts, keys = _points(body)
            payload = {
                "protocol_kind": VIDEO_TIMELINE_PROTOCOL,
                "source_id": asset["object_id"],
                "source_content_hash": source_hash,
                "time_origin": TIME_ORIGIN,
                "time_base": media["time_base"],
                "stream_index": media["stream_index"],
                "probe_version": version,
                "first_pts": pts[0],
                "frame_count": len(pts),
                "keyframe_count": len(keys),
            }
            raw = _header(payload) + body
            digest = "sha256:" + hashlib.sha256(raw).hexdigest()
            payload.update(
                title=f"Video timeline {digest[7:19]}",
                content_hash=digest,
                artifact_hashes=sorted({source_hash, digest}),
            )
            payload["source_hash"] = canonical_content_hash(payload)
            path = Path(temporary) / "timeline.bin"
            path.write_bytes(raw)
            files.append(
                (
                    path,
                    f"video-timelines/{digest[7:]}.bin",
                    "application/octet-stream",
                    digest,
                )
            )
        saved = _save(
            repository,
            "source_snapshot",
            payload,
            files=files,
            relations=[{"type": "derived_from", "target": asset["object_id"]}],
            commit=commit,
        )
        saved["operation"] = {
            "cache_hit": existing is not None,
            **{
                key: payload[key]
                for key in _FIELDS
                if key not in {"protocol_kind", "source_content_hash"}
            },
        }
        return saved
