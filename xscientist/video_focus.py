"""Allocate a bounded set of request times around ranked video cues."""

from __future__ import annotations

from typing import Any

from .research_git import ResearchGitError
from .video_evidence import _frame_limit, _number, _uniform_selection


def _interval(row: dict, start: float, end: float) -> tuple[float, float] | None:
    if not isinstance(row, dict):
        raise ResearchGitError("expected a video interval")
    left = _number(row.get("start_seconds"), "start_seconds")
    right = _number(row.get("end_seconds"), "end_seconds")
    if left >= right:
        raise ResearchGitError("video interval must be ordered")
    return (max(start, left), min(end, right)) if left < end and right > start else None


def event_sampling(
    cues: list[dict],
    *,
    start: float,
    end: float,
    max_frames: int,
    relations: list[dict],
) -> dict[str, Any]:
    """Plan request times, without claiming decoded frames or continuous coverage."""
    _frame_limit(max_frames)
    start, end = _number(start, "start"), _number(end, "end")
    if start >= end or not isinstance(cues, list) or not cues:
        raise ResearchGitError(
            "event sampling requires ranked cues and an ordered interval"
        )
    onsets = []
    for cue in cues:
        window = _interval(cue, start, end)
        index = cue.get("segment_index")
        if type(index) is not int or index < 0:
            raise ResearchGitError("invalid video cue segment index")
        if window is not None:
            onsets.append((index, window[0]))
    if not onsets:
        raise ResearchGitError("no video cues intersect the requested interval")

    windows: dict[str, list[tuple[float, float]]] = {"supports": [], "refutes": []}
    if not isinstance(relations, list):
        raise ResearchGitError("expected related video hits")
    for hit in relations:
        if not isinstance(hit, dict) or not isinstance(hit.get("relations"), list):
            raise ResearchGitError("invalid related video hit")
        window = _interval(hit.get("selector"), start, end)
        if window is not None:
            for relation in hit["relations"]:
                if not isinstance(relation, dict):
                    raise ResearchGitError("invalid video relation")
                kind = relation.get("type")
                if kind in ("supports", "refutes"):
                    windows[kind].append(window)

    first = onsets[0][1]
    points = [first]
    # Avoid spending two ordinary slots on nearly identical requests. Short
    # intervals scale down to the microsecond precision of local event markers.
    width = end - start
    separation = max(1e-6, min(0.02, width / (4 * max_frames)))

    def distance(t: float) -> float:
        return min(abs(t - point) for point in points)

    def add(t: float, spacing: float = separation) -> bool:
        if len(points) == max_frames or not start <= t < end or distance(t) < spacing:
            return False
        points.append(t)
        return True

    def covers(kind: str, t: float) -> bool:
        return any(left <= t < right for left, right in windows[kind])

    def missing() -> list[str]:
        return [
            kind
            for kind in windows
            if windows[kind] and not any(covers(kind, t) for t in points)
        ]

    # A shared overlap can retain both sides under a two-frame budget. Prefer
    # the ranked cue onset when it covers just as many outstanding relations.
    candidates = [t for _, t in onsets]
    for intervals in windows.values():
        for left, right in intervals:
            candidates.extend((left, left + (right - left) / 2))
    for kind in windows:
        pending = missing()
        if kind not in pending or len(points) == max_frames:
            continue
        eligible = [t for t in candidates if covers(kind, t) and distance(t) >= 1e-6]
        if eligible:
            best = max(eligible, key=lambda t: sum(covers(k, t) for k in pending))
            add(best, spacing=1e-6)

    # Keep the first event's temporal context even if the index has many hits.
    extras = iter(t for _, t in onsets[1:])

    def next_onset() -> bool:
        return any(add(t) for t in extras)

    next_onset()
    add(max(start, round(first - 0.1, 9)))
    add(round(first + 0.1, 9))
    # Alternate distant coarse samples with further ranked events. Ties favor
    # earlier times, and the half-open grid never proposes the end boundary.
    grid = _uniform_selection(start, end, max_frames)
    while len(points) < max_frames:
        coarse = add(max(grid, key=distance))
        if not next_onset() and not coarse:
            break
    selected = dict.fromkeys(index for index, t in onsets if t in points)
    return {
        "target_seconds": sorted(points),
        "selected_segments": list(selected),
        "omitted_relations": missing(),
    }
