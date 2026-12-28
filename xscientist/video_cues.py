"""Task-relevant time locators from explicitly selected video text indexes."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from typing import Any

from ai_scientist.utils.semantic_memory import semantic_overlap

from .research_git import ResearchGitError
from .research_vcs import ResearchRepository
from .video_evidence import _VideoArtifacts, _video_text_excerpt
from .video_retrieval import VIDEO_TEXT_PROTOCOL, _text_segments


def video_cues(
    repository: ResearchRepository,
    index_ref: str,
    assets: Collection[str],
    artifacts: _VideoArtifacts,
    *,
    query: str,
    start: float = 0,
    end: float | None = None,
    limit: int = 8,
) -> tuple[list[dict[str, Any]], int]:
    """Bind a small, diverse set of cues to an authorized source before disclosure."""
    item = repository.get(repository.resolve(index_ref, kind="source_snapshot"))
    payload = item["payload"]
    if (
        payload.get("protocol_kind") != VIDEO_TEXT_PROTOCOL
        or payload["source_id"] not in assets
    ):
        raise ResearchGitError("video index does not belong to a targeted asset")
    _, segments = _text_segments(repository, item, artifacts)
    candidates = {
        i: semantic_overlap(query, segment["text"])
        for i, segment in enumerate(segments)
        if segment["end_seconds"] > start
        and (end is None or segment["start_seconds"] < end)
    }
    count = len(candidates)
    # Favor task matches. Break ties by the distance to already selected points
    # so a long series of generic scene-change labels spans the recording.
    selected: list[dict[str, Any]] = []
    while candidates and len(selected) < limit:

        def priority(index: int) -> tuple[float, float, int]:
            time = segments[index]["start_seconds"]
            distance = min(
                (abs(time - row["start_seconds"]) for row in selected), default=0
            )
            return candidates[index], distance, -index

        index = max(candidates, key=priority)
        segment = segments[index]
        selected.append(
            {
                "index_ref": item["object_id"],
                "asset_id": payload["source_id"],
                "text_kind": payload["text_kind"],
                "segment_index": index,
                "start_seconds": segment["start_seconds"],
                "end_seconds": segment["end_seconds"],
                "excerpt": _video_text_excerpt(segment["text"], 64),
                "score": candidates.pop(index),
                "verification_status": "unverified_source_text",
            }
        )
    return selected, count


def scoped_cues(
    indexes: Sequence[tuple[list[dict[str, Any]], int]], targets: Sequence[str]
) -> dict[str, Any]:
    """Share a fixed eight-slot budget fairly across visible indexes."""
    eligible = [
        (rows, count)
        for rows, count in indexes
        if rows and rows[0]["asset_id"] in targets
    ]
    if not eligible:
        return {}
    rows = [
        items[i]
        for i in range(max(len(items) for items, _ in eligible))
        for items, _ in eligible
        if i < len(items)
    ][:8]
    return {"cues": rows, "omitted_cues": sum(n for _, n in eligible) - len(rows)}
