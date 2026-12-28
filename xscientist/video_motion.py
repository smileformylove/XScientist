"""Plan a bounded explicit schedule from low-resolution luma probes."""

from __future__ import annotations

from bisect import bisect_left
from itertools import pairwise
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from ai_scientist.protocol.canonical_json import canonical_content_hash

from .research_git import ResearchGitError


def _pixels(path):
    # FFmpeg emits a binary PGM with this exact header and a byte per pixel.
    header = b"P5\n48 32\n255\n"
    with path.open("rb") as stream:
        raw = stream.read(len(header) + 48 * 32 + 1)
    if len(raw) != len(header) + 48 * 32 or not raw.startswith(header):
        raise ResearchGitError("invalid grayscale motion probe")
    return raw[len(header) :]


def _schedule(times, deltas, count, start, end):
    count = min(count, len(times))
    center = median(deltas) if deltas else 0
    mad = median(abs(v - center) for v in deltas) if deltas else 0
    threshold = max(0.01, center + 1.5 * mad)
    from .video_evidence import _uniform_selection

    # The grid is a subset of the probe schedule. On sparse streams fill
    # duplicate grid slots with the most distant unused displayed frames.
    indices = {bisect_left(times, t) for t in _uniform_selection(start, end, count)}
    indices.discard(len(times))
    while len(indices) < count:
        indices.add(
            max(
                range(len(times)),
                key=lambda i: min(abs(times[i] - times[j]) for j in indices),
            )
        )
    selected = sorted(indices)
    cadence = (end - start) / count
    peaks = []
    moved = set()
    for i in sorted(range(1, len(times)), key=lambda i: -deltas[i - 1]):
        if len(peaks) >= count // 4 or deltas[i - 1] <= threshold:
            break
        if any(abs(times[i] - times[j]) < cadence for j in peaks):
            continue
        # Snap one slot to the first probe after a change. Keep its left
        # neighbor as a witness and never sacrifice the start of the clip.
        j = min(range(count), key=lambda j: abs(times[selected[j]] - times[i]))
        if j == 0 or j in moved or abs(times[selected[j]] - times[i]) > cadence / 2:
            continue
        left = times[selected[j - 1]]
        right = times[selected[j + 1]] if j + 1 < count else end
        if (
            not left < times[i] < right
            or max(times[i] - left, right - times[i]) > 1.5 * cadence
        ):
            continue
        selected[j] = i
        moved.add(j)
        peaks.append(i)
    return selected, sorted(peaks), threshold


def motion_plan(
    source: Path, content_hash: str, selector: dict, time_base: str, count: int
):
    from .video_evidence import _extract_frames, _stream_time_base

    start, end = selector["start_seconds"], selector["end_seconds"]
    with TemporaryDirectory(prefix="xsci-motion-") as tmp:
        frames, _ = _extract_frames(
            source,
            Path(tmp),
            start=start,
            end=end,
            count=count * 8,
            stream_index=selector["stream_index"],
            stream_base=_stream_time_base(time_base),
            probe=True,
        )
        times = [t for _, t in frames]
        if (
            not times
            or times != sorted(set(times))
            or not start <= times[0] <= times[-1] < end
        ):
            raise ResearchGitError("motion probes require distinct ordered timestamps")
        pixels = [_pixels(path) for path, _ in frames]
    deltas = [
        sum(abs(x - y) for x, y in zip(a, b)) / (255 * len(a))
        for a, b in pairwise(pixels)
    ]
    chosen, peaks, threshold = _schedule(times, deltas, count, start, end)
    plan = {
        "strategy": "luma_change_v2",
        "source_content_hash": content_hash,
        "selector": selector,
        "frame_budget": count,
        "probe_count": len(frames),
        "probe_hash": canonical_content_hash({"times": times, "deltas": deltas}),
        "threshold": threshold,
        "peaks": [
            {
                "probe_before": times[i - 1],
                "before": times[chosen[chosen.index(i) - 1]],
                "after": times[i],
                "change": deltas[i - 1],
            }
            for i in peaks
        ],
        "requested_seconds": [times[i] for i in chosen],
    }
    return {**plan, "plan_hash": canonical_content_hash(plan)}
