"""Discover structured video observations without decoding or model calls."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ai_scientist.protocol.canonical_json import canonical_content_hash

from .research_git import ResearchGitError
from .research_vcs import ResearchRepository
from .video_evidence import TIME_ORIGIN, _VideoArtifacts, _asset, _video_objects
from .video_inspection import STRUCTURED_INSPECTION_PROTOCOL, inspection_regions
from .video_observation import VIDEO_OBSERVATION_PROTOCOL, _load_video_observation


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
    records = _video_objects(repository, "context_snapshot")
    # Include every source seen by the model, even for gaps or findings that
    # cite only one of the videos supplied together.
    sources = {
        record["object_id"]: {item["source_id"] for item in record["payload"]["items"]}
        for record in records
        if record["payload"].get("protocol_kind") == STRUCTURED_INSPECTION_PROTOCOL
    }
    candidates = []
    for record in records:
        payload = record["payload"]
        if (
            record["state"] != "completed"
            or payload.get("protocol_kind") != VIDEO_OBSERVATION_PROTOCOL
        ):
            continue
        if selected:
            assets = sources.get(payload["inspection_ref"])
            if not assets or not assets <= selected:
                continue
        candidates.append(record)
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
