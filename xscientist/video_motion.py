"""Plan a bounded explicit schedule from low-resolution luma probes."""

from __future__ import annotations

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
    # Preserve at least half the slots for coverage. Suppress nearby peaks
    # in seconds, since distinct frames can be irregularly spaced.
    peaks = []
    separation = (end - start) / count
    for i in sorted(range(1, len(times)), key=lambda i: -deltas[i - 1]):
        if len(peaks) >= count // 4 or deltas[i - 1] <= threshold:
            break
        if all(abs(times[i] - times[j]) >= separation for j in peaks):
            peaks.append(i)
    selected = {p for i in peaks for p in (i - 1, i)}
    # Use the original uniform grid on static material. Otherwise preserve
    # both ends of the window and fill the largest remaining holes.
    if not peaks:
        for j in range(count):
            t = start + j * (end - start) / count
            i = min(range(len(times)), key=lambda i: abs(times[i] - t))
            selected.add(i)
    else:
        selected.update((0, len(times) - 1))
    while len(selected) < count:
        selected.add(
            max(
                range(len(times)),
                key=lambda i: min(abs(times[i] - times[j]) for j in selected),
            )
        )
    return sorted(selected), sorted(peaks), threshold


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
        "strategy": "luma_change_v1",
        "source_content_hash": content_hash,
        "selector": selector,
        "frame_budget": count,
        "probe_count": len(frames),
        "probe_hash": canonical_content_hash({"times": times, "deltas": deltas}),
        "threshold": threshold,
        "peaks": [
            {"before": times[i - 1], "after": times[i], "change": deltas[i - 1]}
            for i in peaks
        ],
        "requested_seconds": [times[i] for i in chosen],
    }
    return {**plan, "plan_hash": canonical_content_hash(plan)}
