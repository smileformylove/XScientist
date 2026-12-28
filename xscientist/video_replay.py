"""Read-only alignment of host step receipts to explicitly authorized local footage."""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from math import isclose
from pathlib import Path
from typing import Any

from ai_scientist.protocol.canonical_json import canonical_content_hash
from ai_scientist.protocol.research_vcs import research_payload_issues
from ai_scientist.protocol.schemas import schema_validator
from ai_scientist.utils.safe_files import BoundedFileError, read_bounded_regular_file

from .research_git import ResearchGitError
from .research_run import ResearchRunLedger
from .research_vcs import ResearchRepository
from .video_alignment import align_video_events
from .video_evidence import _VideoArtifacts, _asset, _video_evidence

GRANT_PROTOCOL = "xscientist.video-replay-grant.v1"
REPLAY_PROTOCOL = "xscientist.video-replay.v1"


def _unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("ambiguous replay grant")
    return fields


def _read_grant(path: str | Path) -> dict[str, Any]:
    try:
        payload = json.loads(
            read_bounded_regular_file(path, maximum=131072, label="video_replay_grant"),
            object_pairs_hook=_unique_fields,
        )
        if not schema_validator("video_replay_grant").is_valid(payload):
            raise ValueError("invalid grant")
        canonical_content_hash(payload)
    except (BoundedFileError, ValueError, TypeError, OverflowError, RecursionError):
        raise ResearchGitError(
            "expected a bounded, valid local video replay grant"
        ) from None
    if payload["revoked"] or payload["expires_at_unix"] <= time.time():
        raise ResearchGitError("video replay grant is revoked or expired")
    return payload


def _clocked_run(
    repository: ResearchRepository, run_id: str
) -> tuple[list[dict[str, Any]], str, str]:
    steps = ResearchRunLedger(repository).history(run_id)
    if not 1 <= len(steps) <= 128:
        raise ResearchGitError("replay requires a run with 1 to 128 recorded steps")
    clock_id = steps[0]["payload"].get("clock", {}).get("clock_id")
    if clock_id is None or any(
        step["payload"].get("clock", {}).get("clock_id") != clock_id for step in steps
    ):
        raise ResearchGitError("replay requires one recorded run clock")
    ids = []
    previous_ns = -1
    for step in steps:
        parents = [edge for edge in step["relations"] if edge["type"] == "supersedes"]
        expected = [{"type": "supersedes", "target": ids[-1]}] if ids else []
        stamp = int(step["payload"]["clock"]["monotonic_ns"])
        if parents != expected or not previous_ns <= stamp < 2**63:
            raise ResearchGitError("invalid recorded run clock or predecessor chain")
        previous_ns = stamp
        ids.append(step["object_id"])
    return steps, clock_id, canonical_content_hash(ids)


def video_replay_template(
    repo: str | Path, asset_id: str, run_id: str
) -> dict[str, Any]:
    """Prepare a disabled grant. Never infer recording boundaries from run duration."""
    repository = ResearchRepository(repo)
    asset = _asset(repository, asset_id)
    steps, clock_id, snapshot = _clocked_run(repository, run_id)
    return {
        "protocol_kind": GRANT_PROTOCOL,
        "run_id": steps[0]["payload"]["run_id"],
        "clock_id": clock_id,
        "run_snapshot_hash": snapshot,
        "asset_id": asset["object_id"],
        "source_content_hash": asset["payload"]["content_hash"],
        "revoked": True,
        "expires_at_unix": 0,
        "windows": [],
    }


def _check_action(repository: ResearchRepository, step: dict[str, Any]) -> None:
    payload = step["payload"]
    ref = payload["action_ref"]
    if ref is None:
        return
    action = repository.get(ref)
    receipt = action["payload"]
    if (
        action["kind"] != "research_action"
        or research_payload_issues("research_action", receipt)
        or {"type": "consumes", "target": ref, "role": "action"}
        not in step["relations"]
        or any(
            payload[key] != receipt[key]
            for key in ("status", "input_hash", "output_hash")
        )
    ):
        raise ResearchGitError("video replay action does not match its step receipt")


def _frame_refs(
    repository: ResearchRepository,
    source_id: str,
    evidence_ids: Sequence[str],
    artifacts: _VideoArtifacts,
) -> list[dict[str, Any]]:
    if (
        not isinstance(evidence_ids, Sequence)
        or isinstance(evidence_ids, (str, bytes))
        or not 1 <= len(evidence_ids) <= 32
    ):
        raise ResearchGitError("replay requires 1 to 32 video evidence IDs")
    frames = []
    for evidence_id in evidence_ids:
        item = repository.get(repository.resolve(evidence_id, kind="evidence"))
        payload = item["payload"]
        if (
            payload.get("source_id") != source_id
            or not isinstance(payload.get("selector"), dict)
            or "region" in payload["selector"]
        ):
            raise ResearchGitError(
                "replay requires full frames from the selected video"
            )
        _video_evidence(repository, item, artifacts)
        frames.extend(
            {"evidence_id": item["object_id"], **row} for row in payload["frames"]
        )
    return frames


def replay_video_run(
    repo: str | Path,
    asset_id: str,
    run_id: str,
    *,
    evidence_ids: Sequence[str],
    grant_path: str | Path,
    allow_replay: bool = False,
    tolerance_ms: int = 100,
) -> dict[str, Any]:
    """Return only scoped references. No capture, decoding, model calls or graph writes."""
    if allow_replay is not True:
        raise ResearchGitError(
            "video replay needs explicit permission with --allow-replay"
        )
    grant = _read_grant(grant_path)
    repository = ResearchRepository(repo)
    asset = _asset(repository, asset_id)
    source = asset["payload"]
    if (
        grant["run_id"] != run_id
        or grant["asset_id"] != asset["object_id"]
        or grant["source_content_hash"] != source["content_hash"]
    ):
        raise ResearchGitError(
            "video replay grant does not match the selected run and asset"
        )
    steps, clock_id, snapshot = _clocked_run(repository, run_id)
    if grant["run_snapshot_hash"] != snapshot:
        raise ResearchGitError("video replay grant does not cover this run snapshot")
    if grant["clock_id"] != clock_id:
        raise ResearchGitError("video replay grant uses a different run clock")
    windows = [
        {**row, "start_ns": int(row["start_ns"]), "end_ns": int(row["end_ns"])}
        for row in grant["windows"]
    ]
    stamps = [
        {
            "step_ref": row["object_id"],
            "monotonic_ns": int(row["payload"]["clock"]["monotonic_ns"]),
        }
        for row in steps
    ]
    artifacts = _VideoArtifacts(repository)
    frames = _frame_refs(repository, asset["object_id"], evidence_ids, artifacts)
    matches = align_video_events(
        windows,
        stamps,
        frames,
        duration_seconds=source["media"]["duration_seconds"],
        tolerance_ms=tolerance_ms,
    )
    signals = {s["step_ref"]: s for s in grant.get("signals", [])}
    if len(signals) != len(grant.get("signals", [])):
        raise ResearchGitError("duplicate video replay signal")
    artifacts.path(source["content_hash"])
    events = []
    checked = set()
    for row, match in zip(steps, matches, strict=True):
        if match["status"] == "outside_window":
            continue
        _check_action(repository, row)
        payload = row["payload"]
        event = {
            "step_ref": row["object_id"],
            "step_type": payload["step_type"],
            "step_status": payload["status"],
            "action_ref": payload["action_ref"],
            **match,
        }
        frame = match["frame_ref"]
        if frame and frame["artifact_hash"] not in checked:
            artifacts.frame_bytes(frame["artifact_hash"])
            checked.add(frame["artifact_hash"])
        signal = signals.pop(row["object_id"], None)
        if signal:
            if signal["frame_ref"] != frame:
                raise ResearchGitError(
                    "video replay signal does not cite the matched frame"
                )
            event.update(
                observed_status=signal["observed_status"],
                conflict=signal["observed_status"] != payload["status"],
            )
            if "state_hash" in signal:
                event["state_hash"] = signal["state_hash"]
        events.append(event)
    if signals:
        raise ResearchGitError("video replay signal falls outside the authorized steps")
    missing = sum(item["status"] == "missing_frame" for item in events)
    conflicts = sum(item.get("conflict", False) for item in events)
    report = {
        "protocol_kind": REPLAY_PROTOCOL,
        "grant_hash": canonical_content_hash(grant),
        "asset_id": asset["object_id"],
        "source_content_hash": source["content_hash"],
        "run_id": run_id,
        "clock_id": clock_id,
        "run_snapshot_hash": snapshot,
        "tolerance_ms": tolerance_ms,
        "events": events,
        "omitted_count": len(steps) - len(events),
        "matched_count": len(events) - missing,
        "missing_count": missing,
        "conflict_count": conflicts,
        "needs_review": not events or bool(missing or conflicts),
        "scientific_promotion_allowed": False,
        "raw_content_included": False,
        "limitations": (
            "Times locate step receipts, not action starts. A nearby frame does not "
            "prove execution or causation. External state signals are unverified. "
            "Only authorized windows were compared."
        ),
    }
    report["report_hash"] = canonical_content_hash(report)
    validate_replay_report(report)
    # Recheck immediately before release, including revocation during slow CAS reads.
    if _read_grant(grant_path) != grant:
        raise ResearchGitError("video replay grant changed during verification")
    return report


def validate_replay_report(report: dict[str, Any]) -> None:
    """Check exported report consistency. Only a fresh replay verifies local authority and CAS bytes."""
    try:
        valid = schema_validator("video_replay").is_valid(report) and (
            report["report_hash"]
            == canonical_content_hash(
                {key: value for key, value in report.items() if key != "report_hash"}
            )
        )
    except (ValueError, TypeError, RecursionError, OverflowError):
        valid = False
    if not valid:
        raise ResearchGitError("invalid video replay report or commitment")
    events = report["events"]
    refs = {row["step_ref"] for row in events}
    times = [row["video_seconds"] for row in events]
    missing = sum(row["status"] == "missing_frame" for row in events)
    conflicts = sum(row.get("conflict", False) for row in events)
    if (
        not 1 <= len(events) + report["omitted_count"] <= 128
        or len(refs) != len(events)
        or times != sorted(times)
        or report["matched_count"] != len(events) - missing
        or report["missing_count"] != missing
        or report["conflict_count"] != conflicts
        or report["needs_review"] != (not events or bool(missing or conflicts))
    ):
        raise ResearchGitError("inconsistent video replay accounting")
    for row in events:
        if row["status"] == "missing_frame":
            continue
        offset = row["offset_ms"]
        if (
            abs(offset) > report["tolerance_ms"]
            or not isclose(
                row["frame_ref"]["timestamp_seconds"],
                row["video_seconds"] + offset / 1000,
                rel_tol=5e-16,
                abs_tol=1e-9,
            )
            or (
                "observed_status" in row
                and row["conflict"] != (row["observed_status"] != row["step_status"])
            )
        ):
            raise ResearchGitError("inconsistent video replay event")
