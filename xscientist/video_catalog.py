"""Discover structured video observations without decoding or model calls."""

from __future__ import annotations

import heapq
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ai_scientist.protocol.canonical_json import canonical_content_hash
from ai_scientist.utils.semantic_memory import estimate_text_tokens, semantic_overlap

from .research_git import ResearchGitError
from .research_vcs import ResearchRepository
from .video_evidence import (
    TIME_ORIGIN,
    _VideoArtifacts,
    _asset,
    _number,
    _video_objects,
)
from .video_inspection import STRUCTURED_INSPECTION_PROTOCOL, inspection_regions
from .video_observation import VIDEO_OBSERVATION_PROTOCOL, _load_video_observation


def _candidates(repository: ResearchRepository, selected: set[str]):
    records = _video_objects(repository, "context_snapshot")
    inspections = {
        record["object_id"]: record["payload"]
        for record in records
        if record["payload"].get("protocol_kind") == STRUCTURED_INSPECTION_PROTOCOL
    }
    for record in records:
        payload = record["payload"]
        if (
            record["state"] != "completed"
            or payload.get("protocol_kind") != VIDEO_OBSERVATION_PROTOCOL
        ):
            continue
        inspection = inspections.get(payload["inspection_ref"])
        # Check every source seen by the model, even for single-source citations.
        if selected and (
            not inspection
            or not {item["source_id"] for item in inspection["items"]} <= selected
        ):
            continue
        yield record, inspection


def list_video_observations(
    repo: str | Path,
    *,
    asset_ids: Sequence[str] = (),
    limit: int = 32,
) -> dict[str, Any]:
    """List the newest observations whose entire inspection is in scope.

    Scope and rank the receipts before reading their CAS bytes. Shared originals
    and frames are verified once per query, including when reused across calls.
    """
    if type(limit) is not int or not 1 <= limit <= 128:
        raise ResearchGitError("video observation limit must be between 1 and 128")
    if (
        not isinstance(asset_ids, Sequence)
        or isinstance(asset_ids, (str, bytes))
        or len(asset_ids) > 32
        or any(not isinstance(value, str) or not value.strip() for value in asset_ids)
    ):
        raise ResearchGitError("provide at most 32 video asset IDs")
    repository = ResearchRepository(repo)
    selected = {_asset(repository, value)["object_id"] for value in asset_ids}
    candidates = [record for record, _ in _candidates(repository, selected)]
    candidates.sort(key=lambda row: (row["created_at"], row["object_id"]), reverse=True)

    observations = []
    artifacts = _VideoArtifacts(repository) if candidates else None
    for record in candidates[:limit]:
        ref = record["object_id"]
        observation, inspection = _load_video_observation(
            repository, ref, artifacts=artifacts
        )
        evidence_sources = {
            item["evidence_id"]: item["source_id"] for item in inspection["items"]
        }
        assets = set(evidence_sources.values())
        if selected and not assets <= selected:
            raise ResearchGitError(
                "video inspection changed while listing observations"
            )
        seconds = {key: set() for key in sorted(assets)}
        for item in inspection["items"]:
            seconds[item["source_id"]].update(
                frame["timestamp_seconds"] for frame in item["frames"]
            )
        observations.append(
            {
                "observation_ref": ref,
                "created_at": record["created_at"],
                "asset_ids": sorted(assets),
                "evidence_sources": evidence_sources,
                "sampled_seconds": {
                    key: sorted(times) for key, times in seconds.items()
                },
                "workflow_reusable": len(assets) == 1,
                **inspection_regions(inspection),
                **{
                    key: observation[key]
                    for key in (
                        "inspection_ref",
                        "findings",
                        "gaps",
                        "coverage_kind",
                        "audio_inspected",
                        "scientific_status",
                    )
                },
            }
        )
    report = {
        "protocol_kind": "xscientist.video-observation-catalog.v1",
        "time_origin": TIME_ORIGIN,
        "observations": observations,
        "match_count": len(candidates),
        "omitted_count": len(candidates) - len(observations),
    }
    report["catalog_hash"] = canonical_content_hash(report)
    return report


def _event_matches(
    segments: list[dict], query: str, points: set[float]
) -> dict[float, dict]:
    """Join only cited points to their best matching, possibly overlapping cue."""
    matches = {}
    active = []
    index = 0
    # Validated text indexes are ordered by start. Sweep both lists once, so a
    # long transcript does not require a scan for every frame of every finding.
    for point in sorted(points):
        while index < len(segments) and segments[index]["start_seconds"] <= point:
            segment = segments[index]
            if point < segment["end_seconds"]:
                score = semantic_overlap(query, segment["text"])
                if score > 0:
                    heapq.heappush(active, (-score, index))
            index += 1
        while active and segments[active[0][1]]["end_seconds"] <= point:
            heapq.heappop(active)
        if active:
            negative_score, selected = active[0]
            matches[point] = {
                "segment_index": selected,
                "start_seconds": segments[selected]["start_seconds"],
                "end_seconds": segments[selected]["end_seconds"],
                "timestamp_seconds": point,
                "score": -negative_score,
            }
    return matches


def _matching_findings(
    observation: dict, query: str, start: float, end: float, events: dict
) -> list[dict]:
    hits = []
    for index, finding in enumerate(observation["findings"]):
        points = sorted({row["timestamp_seconds"] for row in finding["frame_refs"]})
        # Never clip away a citation to make a comparison fit a narrower window.
        if points[0] < start or points[-1] >= end:
            continue
        score = semantic_overlap(query, finding["statement"])
        event = max(
            (events[point] for point in points if point in events),
            key=lambda row: row["score"],
            default=None,
        )
        if score > 0 or event:
            hits.append(
                {
                    **finding,
                    "finding_index": index,
                    "statement_score": score,
                    **({"event_match": event} if event else {}),
                }
            )
    return hits


def _finding_key(finding: dict, regions: dict) -> tuple:
    # Evidence aliases can refer to identical pixels. Preserve contrary wording,
    # different frame times and distinct crops, even on uniform video frames.
    return finding["statement"], frozenset(
        (
            row["timestamp_seconds"],
            row["artifact_hash"],
            regions.get(row["evidence_id"]),
        )
        for row in finding["frame_refs"]
    )


def search_video_observations(
    repo: str | Path,
    asset_id: str,
    query: str,
    *,
    start_seconds: float = 0,
    end_seconds: float | None = None,
    event_index_id: str | None = None,
    limit: int = 4,
    budget_tokens: int = 4096,
) -> dict[str, Any]:
    """Find replayable receipts by statement or by a cue at a cited frame.

    Only matching findings are displayed. Charge the full observation, including
    unrelated findings and gaps, against a single-asset offline workflow view.
    """
    from .video_retrieval import VIDEO_TEXT_PROTOCOL, _text_segments
    from .video_workflow import VideoReview, _observation_view

    if not isinstance(query, str) or not query.strip() or len(query) > 512:
        raise ResearchGitError("video observation query must contain 1-512 characters")
    if type(limit) is not int or not 1 <= limit <= 4:
        raise ResearchGitError("video observation search limit must be between 1 and 4")
    if type(budget_tokens) is not int or not 1 <= budget_tokens <= 8192:
        raise ResearchGitError("video replay budget must be between 1 and 8192 tokens")
    repository = ResearchRepository(repo)
    asset = _asset(repository, asset_id)
    asset_id = asset["object_id"]
    source = asset["payload"]
    duration = source["media"]["duration_seconds"]
    start = _number(start_seconds, "start_seconds")
    end = duration if end_seconds is None else _number(end_seconds, "end_seconds")
    if not start < end <= duration:
        raise ResearchGitError("observation interval must be inside the video duration")
    artifacts = _VideoArtifacts(repository)
    artifacts.path(source["content_hash"])
    candidates = list(_candidates(repository, {asset_id}))
    events = {}
    if event_index_id is not None:
        event_index_id = repository.resolve(event_index_id, kind="source_snapshot")
        index = repository.get(event_index_id)
        if (
            index["payload"].get("protocol_kind") != VIDEO_TEXT_PROTOCOL
            or index["payload"]["source_id"] != asset_id
        ):
            raise ResearchGitError("video index does not belong to the selected asset")
        _, segments = _text_segments(repository, index, artifacts)
        points = {
            row["timestamp_seconds"]
            for record, _ in candidates
            for finding in record["payload"]["findings"]
            for row in finding["frame_refs"]
            if start <= row["timestamp_seconds"] < end
        }
        events = _event_matches(segments, query, points)

    ranked = []
    for record, inspection in candidates:
        hits = _matching_findings(record["payload"], query, start, end, events)
        if hits:
            rank = (
                max(hit["statement_score"] for hit in hits),
                max(hit.get("event_match", {}).get("score", 0) for hit in hits),
                record["created_at"],
                record["object_id"],
            )
            ranked.append((rank, record, inspection, hits))
    ranked.sort(key=lambda row: row[0], reverse=True)

    review = VideoReview(
        repository,
        [asset_id],
        client=None,
        model=None,
        observation_refs=(),
        max_calls=1,
        max_frames=1,
        max_decodes=0,
    )
    observations = []
    seen = set()
    budget_skips = 0
    for _, record, inspection, hits in ranked:
        if len(observations) == limit:
            break
        regions = {
            item["evidence_id"]: tuple(sorted(item["region"]["roi"].items()))
            for item in inspection["items"]
            if "region" in item
        }
        fresh = {}
        for hit in hits:
            key = _finding_key(hit, regions)
            if key not in seen:
                fresh.setdefault(key, hit)
        if not fresh:
            continue
        ref = record["object_id"]
        replay = _observation_view(ref, record["payload"], inspection)
        review.results.append({**replay, "reused": True})
        if estimate_text_tokens(review.view([asset_id])) > budget_tokens:
            review.results.pop()
            budget_skips += 1
            continue
        # Open CAS frames only for the bounded set that will actually be shown.
        payload, checked = _load_video_observation(repository, ref, artifacts=artifacts)
        if payload != record["payload"] or checked != inspection:
            raise ResearchGitError("video observation changed during retrieval")
        seen.update(fresh)
        observations.append(
            {
                "observation_ref": ref,
                "inspection_ref": payload["inspection_ref"],
                "asset_ids": [asset_id],
                "findings": list(fresh.values()),
                "omitted_finding_count": len(payload["findings"]) - len(fresh),
                "gaps": payload["gaps"],
                "coverage_kind": payload["coverage_kind"],
                "audio_inspected": payload["audio_inspected"],
                "scientific_status": payload["scientific_status"],
                **inspection_regions(checked),
            }
        )
    report = {
        "protocol_kind": "xscientist.video-observation-search.v1",
        "asset_id": asset_id,
        "source_content_hash": source["content_hash"],
        "query_hash": canonical_content_hash(query),
        "selector": {
            "start_seconds": start,
            "end_seconds": end,
            "stream_index": source["media"]["stream_index"],
            "time_origin": TIME_ORIGIN,
        },
        "event_index_ref": event_index_id,
        "observations": observations,
        "observation_refs": [row["observation_ref"] for row in observations],
        "match_count": len(ranked),
        "omitted_count": len(ranked) - len(observations),
        "skipped_for_budget": budget_skips,
        "budget_tokens": budget_tokens,
        "estimated_replay_tokens": (
            estimate_text_tokens(review.view([asset_id])) if observations else 0
        ),
        "workflow_replays_full_observation": True,
        "limitations": (
            "Matches are unverified. Timed text only locates cited frames. "
            "Gaps apply to the full observation. Workflow replay includes omitted "
            "findings. The budget estimates a single-asset offline video view."
        ),
    }
    report["search_hash"] = canonical_content_hash(report)
    return report
