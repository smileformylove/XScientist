"""Align monotonic event times to authorized video windows and sampled frames."""

from __future__ import annotations

import math
import re
from bisect import bisect_left
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from .research_git import ResearchGitError

_REFERENCE = re.compile(r"rso-[0-9a-f]{16}")
_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
_DRIFT = Fraction(1000, 1_000_000)
_SLACK_SECONDS = Fraction(2, 1000)


def _clock(value: Any) -> int:
    if type(value) is not int or not 0 <= value < 2**63:
        raise ResearchGitError("expected a nonnegative 64-bit monotonic clock reading")
    return value


def _seconds(value: Any) -> Fraction:
    if (
        type(value) not in (float, int)
        or value < 0
        or (type(value) is int and value >= 2**53)
        or not math.isfinite(value)
    ):
        raise ResearchGitError("expected a finite nonnegative video time")
    # Use the serialized decimal value so exact thresholds and ties such as
    # 0.1 / 0.2 / 0.3 remain exact throughout the comparison.
    return Fraction(str(value))


def _reference(value: Any) -> str:
    if not isinstance(value, str) or not _REFERENCE.fullmatch(value):
        raise ResearchGitError("invalid video alignment object reference")
    return value


@dataclass(frozen=True)
class _Window:
    start_ns: int
    end_ns: int
    start: Fraction
    end: Fraction

    def project(self, clock: int) -> Fraction:
        # Subtract in integer nanoseconds before scaling, even above 2**53.
        progress = Fraction(clock - self.start_ns, self.end_ns - self.start_ns)
        return self.start + progress * (self.end - self.start)


def _windows(rows: list[dict], duration: Fraction) -> list[_Window]:
    if not isinstance(rows, list) or not 1 <= len(rows) <= 32:
        raise ResearchGitError("expected 1 to 32 authorized video windows")
    result = []
    for row in rows:
        if not isinstance(row, dict) or set(row) != {
            "start_ns",
            "end_ns",
            "start_seconds",
            "end_seconds",
        }:
            raise ResearchGitError("invalid video window fields")
        window = _Window(
            _clock(row["start_ns"]),
            _clock(row["end_ns"]),
            _seconds(row["start_seconds"]),
            _seconds(row["end_seconds"]),
        )
        if (
            window.start_ns >= window.end_ns
            or not window.start < window.end <= duration
            or (
                result
                and (
                    window.start_ns < result[-1].end_ns or window.start < result[-1].end
                )
            )
        ):
            raise ResearchGitError(
                "video windows must be ordered, disjoint and within duration"
            )
        elapsed = Fraction(window.end_ns - window.start_ns, 1_000_000_000)
        if abs(window.end - window.start - elapsed) > elapsed * _DRIFT + _SLACK_SECONDS:
            raise ResearchGitError("video window exceeds the permitted clock drift")
        result.append(window)
    return result


def _frame_index(frames: list[dict], duration: Fraction) -> dict[Fraction, dict]:
    if not isinstance(frames, list) or len(frames) > 512:
        raise ResearchGitError("expected up to 512 sampled video frames")
    index = {}
    for frame in frames:
        if not isinstance(frame, dict) or set(frame) != {
            "evidence_id",
            "timestamp_seconds",
            "artifact_hash",
        }:
            raise ResearchGitError("expected a full-frame video reference")
        timestamp = _seconds(frame["timestamp_seconds"])
        evidence_id = _reference(frame["evidence_id"])
        digest = frame["artifact_hash"]
        if (
            timestamp >= duration
            or not isinstance(digest, str)
            or not _DIGEST.fullmatch(digest)
        ):
            raise ResearchGitError("invalid video alignment frame")
        existing = index.get(timestamp)
        if existing is not None and existing["artifact_hash"] != digest:
            raise ResearchGitError("conflicting video frame hashes for a timestamp")
        if existing is None or evidence_id < existing["evidence_id"]:
            index[timestamp] = frame
    return index


def align_video_events(
    windows: list[dict],
    events: list[dict],
    frames: list[dict],
    *,
    duration_seconds: float,
    tolerance_ms: int = 100,
) -> list[dict]:
    """Return one restricted alignment per event, without copying event metadata.

    Input frame references must have already been checked against one source.
    The host separately validates the event authority and expiry. Both time axes
    use half-open windows. Each result can cite only a frame in the same window.
    """
    duration = _seconds(duration_seconds)
    if not duration:
        raise ResearchGitError("video alignment requires a positive duration")
    if type(tolerance_ms) is not int or not 0 <= tolerance_ms <= 1000:
        raise ResearchGitError(
            "video alignment tolerance must be 0 to 1000 integer milliseconds"
        )
    if not isinstance(events, list) or not 1 <= len(events) <= 128:
        raise ResearchGitError("expected 1 to 128 video events")
    spans = _windows(windows, duration)
    by_time = _frame_index(frames, duration)
    times = sorted(by_time)
    previous = -1
    cursor = 0
    results = []
    for event in events:
        if not isinstance(event, dict):
            raise ResearchGitError("invalid video alignment event")
        _reference(event.get("step_ref"))
        clock = _clock(event.get("monotonic_ns"))
        if clock < previous:
            raise ResearchGitError("video events must be in monotonic order")
        previous = clock
        while cursor < len(spans) and clock >= spans[cursor].end_ns:
            cursor += 1
        row = {
            "status": "outside_window",
            "video_seconds": None,
            "frame_ref": None,
            "offset_ms": None,
        }
        results.append(row)
        if cursor == len(spans) or clock < spans[cursor].start_ns:
            continue
        span = spans[cursor]
        projected = span.project(clock)
        # Rounding for JSON must never move an authorized time across the
        # exclusive upper boundary. Selection and offsets use the exact value.
        shown = min(float(projected), math.nextafter(float(span.end), -math.inf))
        row.update(status="missing_frame", video_seconds=shown)
        position = bisect_left(times, projected)
        neighbors = [
            t
            for t in times[max(position - 1, 0) : position + 1]
            if span.start <= t < span.end
        ]
        if neighbors:
            timestamp = min(neighbors, key=lambda t: (abs(t - projected), t))
            offset_ms = (timestamp - projected) * 1000
            if abs(offset_ms) <= tolerance_ms:
                row.update(
                    status="matched",
                    frame_ref=dict(by_time[timestamp]),
                    offset_ms=float(offset_ms),
                )
    return results
