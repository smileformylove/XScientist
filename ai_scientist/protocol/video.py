"""Validation shared by video producers, Research VCS and context consumers."""

from __future__ import annotations

from typing import Any, Mapping

from jsonschema import ValidationError

from .canonical_json import canonical_content_hash
from .schemas import validate_record_schema

VIDEO_PROTOCOLS = {
    "xscientist.video-asset.v1": ("source_snapshot", "video_asset", "source_hash"),
    "xscientist.video-timeline.v1": (
        "source_snapshot",
        "video_timeline",
        "source_hash",
    ),
    "xscientist.video-evidence.v1": ("evidence", "video_evidence", "evidence_hash"),
    "xscientist.video-evidence.v2": ("evidence", "video_evidence", "evidence_hash"),
    "xscientist.video-text-index.v1": (
        "source_snapshot",
        "video_text_index",
        "source_hash",
    ),
    "xscientist.video-inspection.v1": (
        "context_snapshot",
        "video_inspection",
        "context_hash",
    ),
    "xscientist.video-inspection.v2": (
        "context_snapshot",
        "video_inspection",
        "context_hash",
    ),
    "xscientist.video-observation.v1": (
        "context_snapshot",
        "video_observation",
        "context_hash",
    ),
}


def video_payload_issues(kind: str, payload: Mapping[str, Any]) -> list[str]:
    protocol = payload.get("protocol_kind")
    spec = VIDEO_PROTOCOLS.get(protocol) if isinstance(protocol, str) else None
    if spec is None:
        return ["unknown video payload protocol"]
    expected_kind, schema, commitment = spec
    issues = []
    if kind != expected_kind:
        issues.append("video payload has an incompatible research object kind")
    try:
        validate_record_schema(schema, dict(payload))
    except ValidationError as exc:
        return [*issues, f"video payload schema invalid: {exc.message}"]
    try:
        expected = canonical_content_hash(
            {k: v for k, v in payload.items() if k != commitment}
        )
    except (TypeError, ValueError):
        return [*issues, "video payload requires finite canonical JSON values"]
    if payload[commitment] != expected:
        issues.append("video payload commitment mismatch")
    if schema == "video_asset":
        if payload["artifact_hashes"] != [payload["content_hash"]]:
            issues.append("video asset artifact binding mismatch")
        return issues
    if schema in {"video_text_index", "video_timeline"}:
        if set(payload["artifact_hashes"]) != {
            payload["content_hash"],
            payload["source_content_hash"],
        }:
            issues.append(f"{schema.replace('_', ' ')} artifact binding mismatch")
        if (
            schema == "video_timeline"
            and payload["keyframe_count"] > payload["frame_count"]
        ):
            issues.append("video timeline has more keyframes than frames")
        return issues
    if schema == "video_observation":
        from ai_scientist.utils.privacy import redact_sensitive_payload

        if redact_sensitive_payload(payload) != payload:
            issues.append("video observation contains private values")
        for finding in payload["findings"]:
            if any(
                frame["artifact_hash"] not in payload["artifact_hashes"]
                for frame in finding["frame_refs"]
            ):
                issues.append("video observation artifact binding mismatch")
        return issues
    if schema == "video_inspection":
        for item in payload["items"]:
            times = [frame["timestamp_seconds"] for frame in item["frames"]]
            if times != sorted(set(times)):
                issues.append(
                    "video inspection frame times must be strictly increasing"
                )
        keys = {
            (
                item["source_content_hash"],
                item["stream_index"],
                frame["timestamp_seconds"],
                frame["artifact_hash"],
            )
            for item in payload["items"]
            for frame in item["frames"]
        }
        artifacts = {
            digest
            for item in payload["items"]
            for digest in [
                item["source_content_hash"],
                *(frame["artifact_hash"] for frame in item["frames"]),
            ]
        }
        if payload["frame_count"] != len(keys):
            issues.append("video inspection frame count mismatch")
        if set(payload["artifact_hashes"]) != artifacts:
            issues.append("video inspection artifact binding mismatch")
        if (payload["trace_status"] == "captured") != bool(
            payload["provider_receipt_refs"]
        ):
            issues.append("video inspection trace status mismatch")
        if len({item["evidence_id"] for item in payload["items"]}) != len(
            payload["items"]
        ):
            issues.append("video inspection evidence references must be unique")
        preparation = payload.get("preparation")
        if preparation is None:
            return issues
        retries = preparation.get("seek_retries", 0)
        successful = preparation["decode_operations"] - retries
        if (
            not retries <= successful <= preparation["decoded_frames"]
            or (preparation["decode_operations"] == 0)
            != (preparation["decoded_frames"] == 0)
            or sum(
                preparation[key]
                for key in ("decoded_frames", "cached_frames", "existing_frame_refs")
            )
            < payload["frame_count"]
        ):
            issues.append("video inspection preparation accounting mismatch")
        return issues
    start, end = (
        payload["selector"]["start_seconds"],
        payload["selector"]["end_seconds"],
    )
    times = [row["timestamp_seconds"] for row in payload["frames"]]
    requested = payload["sampling"]["requested_seconds"]
    if not start < end or any(t < start or t >= end for t in [*times, *requested]):
        issues.append("video evidence frames must be inside an ordered interval")
    if times != sorted(set(times)) or requested != sorted(set(requested)):
        issues.append("video evidence timestamps must be strictly increasing")
    region = payload["selector"].get("region")
    if region:
        from fractions import Fraction

        roi = region["roi"]
        if any(
            Fraction(str(roi[axis])) + Fraction(str(roi[size])) > 1
            for axis, size in (("x", "width"), ("y", "height"))
        ):
            issues.append("video region lies outside the sampled frame")
    uniform = payload["sampling"]["policy"] == "uniform_first_frame_at_or_after"
    if uniform and requested != [
        start + (end - start) * index / len(requested)
        for index in range(len(requested))
    ]:
        issues.append("video evidence sampling policy mismatch")
    if not uniform and any(
        not any(
            (i == 0 or times[i - 1] < target) and target <= time + 1e-9
            for target in requested
        )
        for i, time in enumerate(times)
    ):
        issues.append("video frame has no corresponding explicit target")
    if len(times) > len(requested):
        issues.append("video evidence exceeds the requested frame count")
    expected_artifacts = {
        payload["source_content_hash"],
        *(row["artifact_hash"] for row in payload["frames"]),
    }
    if set(payload["artifact_hashes"]) != expected_artifacts:
        issues.append("video evidence artifact binding mismatch")
    return issues


def video_text_segment_issues(body: Any, *, duration: float) -> list[str]:
    try:
        validate_record_schema("video_text_segments", body)
        canonical_content_hash(body)
    except (ValidationError, TypeError, ValueError) as exc:
        return [
            f"invalid video text segments: {exc.message if isinstance(exc, ValidationError) else str(exc)}"
        ]
    segments = body["segments"]
    starts = [row["start_seconds"] for row in segments]
    issues = []
    if starts != sorted(starts):
        issues.append("video text segments must be ordered by start time")
    if any(
        not row["start_seconds"] < row["end_seconds"] <= duration
        or not row["text"].strip()
        for row in segments
    ):
        issues.append(
            "video text segments require nonempty text inside the source duration"
        )
    return issues
