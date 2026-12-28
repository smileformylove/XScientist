"""Content-addressed regions derived from verified, timestamped frame evidence."""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path
from typing import Any, Mapping

from ai_scientist.protocol.canonical_json import canonical_content_hash

from .research_commands import _ensure_direct_save_is_safe
from .research_git import ResearchGitError
from .research_vcs import ResearchRepository
from .video_evidence import VIDEO_EVIDENCE_V2, _VideoArtifacts, _save, _video_evidence
from .video_region import crop_frame, normalize_roi, verify_crop

_SPACE = "normalized_sampled_frame_top_left"


def _full_frame_parent(
    repository: ResearchRepository, parent_id: str
) -> dict[str, Any]:
    parent = repository.get(parent_id)
    selector = parent["payload"].get("selector")
    if parent["kind"] != "evidence" or not isinstance(selector, dict):
        raise ResearchGitError("video crop requires a full-frame evidence parent")
    # Check this before entering the general evidence validator. Never recurse
    # through a crop chain, even if its references form a cycle.
    if "region" in selector:
        raise ResearchGitError("nested video crops are not allowed")
    _video_evidence(repository, parent)
    return parent["payload"]


def _provenance(source_id: str, parent_id: str) -> list[dict[str, str]]:
    return [
        {"type": "derived_from", "target": source_id},
        {"type": "derived_from", "target": parent_id},
    ]


def validate_crop(
    repository: ResearchRepository, item: Mapping[str, Any], artifacts: _VideoArtifacts
) -> None:
    """Check a schema-validated region against its full-frame parent and CAS pixels."""
    payload = item["payload"]
    selector = payload["selector"]
    region = selector["region"]
    if (
        payload["protocol_kind"] != VIDEO_EVIDENCE_V2
        or region["coordinate_space"] != _SPACE
    ):
        raise ResearchGitError("invalid video crop coordinate space")
    roi = normalize_roi(region["roi"])
    parent_id = region["parent_evidence_id"]
    parent = _full_frame_parent(repository, parent_id)
    expected = _provenance(parent["source_id"], parent_id)
    if len(item["relations"]) != len(expected) or any(
        edge not in item["relations"] for edge in expected
    ):
        raise ResearchGitError("video crop parent provenance mismatch")
    if (
        payload["source_id"] != parent["source_id"]
        or payload["source_content_hash"] != parent["source_content_hash"]
        or selector != {**parent["selector"], "region": region}
        or payload["sampling"] != parent["sampling"]
        or [row["timestamp_seconds"] for row in payload["frames"]]
        != [row["timestamp_seconds"] for row in parent["frames"]]
    ):
        raise ResearchGitError("video crop source or sampling mismatch")
    artifacts.path(parent["source_content_hash"])
    for original, cropped in zip(parent["frames"], payload["frames"], strict=True):
        verify_crop(
            artifacts.frame_bytes(original["artifact_hash"]),
            roi,
            artifacts.frame_bytes(cropped["artifact_hash"]),
        )


def crop_video_evidence(
    repo: str | Path,
    evidence_id: str,
    *,
    roi: Mapping[str, float],
    commit: bool = True,
) -> dict[str, Any]:
    """Derive every sampled frame without decoding video or copying any findings."""
    normalized = normalize_roi(roi)
    repository = ResearchRepository(repo)
    _ensure_direct_save_is_safe(repository, commit=commit)
    parent_id = repository.resolve(evidence_id, kind="evidence")
    parent = _full_frame_parent(repository, parent_id)
    artifacts = _VideoArtifacts(repository)
    artifacts.path(parent["source_content_hash"])
    region = {
        "roi": normalized,
        "coordinate_space": _SPACE,
        "parent_evidence_id": parent_id,
    }
    frames = []
    files = {}
    with tempfile.TemporaryDirectory(prefix="xsci-video-crop-") as directory:
        for frame in parent["frames"]:
            data = crop_frame(artifacts.frame_bytes(frame["artifact_hash"]), normalized)
            digest = "sha256:" + hashlib.sha256(data).hexdigest()
            frames.append(
                {
                    "timestamp_seconds": frame["timestamp_seconds"],
                    "artifact_hash": digest,
                }
            )
            if digest not in files:
                path = Path(directory) / f"{digest[7:]}.png"
                path.write_bytes(data)
                files[digest] = (path, f"video-frames/{path.name}", "image/png", digest)
        payload = {
            "protocol_kind": VIDEO_EVIDENCE_V2,
            "result": "Region cropped from sampled frames for inspection.",
            "source_id": parent["source_id"],
            "source_content_hash": parent["source_content_hash"],
            "selector": {**parent["selector"], "region": region},
            "frames": frames,
            "sampling": parent["sampling"],
            "artifact_hashes": sorted({parent["source_content_hash"], *files}),
            "verification_status": "unverified_observation",
        }
        payload["evidence_hash"] = canonical_content_hash(payload)
        return _save(
            repository,
            "evidence",
            payload,
            files=list(files.values()),
            relations=_provenance(parent["source_id"], parent_id),
            commit=commit,
        )
