"""Offline sampling regression. Only the fixture builder and scorer see flash labels."""

from __future__ import annotations

import json
import shutil
import tempfile
from fractions import Fraction
from pathlib import Path
from typing import Any

from ai_scientist.protocol.canonical_json import canonical_content_hash

from .research_git import ResearchGitError
from .research_vcs import ResearchRepository
from .video_evidence import (
    _extract_frames,
    _probe_video,
    _run_media_tool,
    prepare_video_evidence_prompt,
    record_video_evidence,
    register_video_asset,
)
from .video_focus import event_sampling
from .video_inspection import _sent_pack
from .video_observation import parse_video_response
from .video_retrieval import search_video_evidence

VIDEO_POLICY_EVAL_PROTOCOL = "xscientist.video-policy-eval.v1"
_FPS = 20
_DURATION = 4
_STREAM_BASE = Fraction(1, 1000)
_POLICIES = ("uniform", "triggered", "ranked_event")
_LIMITS = {"frames": 12, "decodes": 2, "calls": 2}
# Each coarse log window is paired with the *same* set of offsets, including
# events outside the window and an empty control. Positions are zero-based.
_TRIGGERS = ((24, 32), (44, 52))
_FLASHES = ((-14, 6), (2, 1), (3, 1), (5, 3), (10, 2), (0, 0))


def _render(path: Path, onset: int, length: int) -> None:
    filters = []
    if length:
        filters = [
            "-vf",
            f"drawbox=color=white:t=fill:enable='between(n,{onset},{onset + length - 1})'",
        ]
    _run_media_tool(
        "ffmpeg",
        [
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=c=black:s=32x32:r={_FPS}:d={_DURATION}",
            *filters,
            "-c:v",
            "ffv1",
            str(path),
        ],
        timeout=20,
    )
    if _probe_video(path)["time_base"] != str(_STREAM_BASE):
        raise ResearchGitError("unexpected time base for video evaluation fixture")


def _bright_points(frames: list[tuple[Path, float]]) -> list[float]:
    from PIL import Image

    points = []
    for path, timestamp in frames:
        with Image.open(path) as image:
            if image.convert("L").getpixel((image.width // 2, image.height // 2)) > 240:
                points.append(timestamp)
    return points


def _schedule(
    policy: str, trigger: tuple[float, float]
) -> list[tuple[float, float, int, list[float] | None]]:
    """Give the ranked policy only the same coarse log window as the two-pass arm."""
    budget = _LIMITS["frames"]
    if policy == "uniform":
        return [(0, _DURATION, budget, None)]
    if policy == "triggered":
        return [(0, _DURATION, budget - 4, None), (*trigger, 4, None)]
    if policy != "ranked_event":
        raise ResearchGitError("unknown video evaluation policy")
    cue = {"segment_index": 0, "start_seconds": trigger[0], "end_seconds": trigger[1]}
    plan = event_sampling(
        [cue], start=0, end=_DURATION, max_frames=budget, relations=[]
    )
    targets = plan["target_seconds"]
    if not 1 <= len(targets) <= budget:
        raise ResearchGitError("event sampling exceeded the evaluation frame budget")
    return [(0, _DURATION, len(targets), targets)]


def _sample(source: Path, policy: str, trigger: tuple[float, float]) -> dict[str, Any]:
    """Charge attempted decodes and actual local observation batches separately."""
    requested: list[float] = []
    sampled: list[float] = []
    bright: list[float] = []
    decodes = calls = 0
    error = None
    try:
        for start, end, count, targets in _schedule(policy, trigger):
            with tempfile.TemporaryDirectory(dir=source.parent) as directory:
                decodes += 1
                frames, times = _extract_frames(
                    source,
                    Path(directory),
                    start=start,
                    end=end,
                    count=count,
                    stream_index=0,
                    stream_base=_STREAM_BASE,
                    requested_seconds=targets,
                )
                requested.extend(times)
                sampled.extend(timestamp for _, timestamp in frames)
                calls += 1
                bright.extend(_bright_points(frames))
    except (OSError, ResearchGitError):
        error = "sampling_failed"
    return {
        "requested_seconds": requested,
        "sampled_seconds": sampled,
        "bright_seconds": bright,
        "frames": len(sampled),
        # Within one trial we decode one stream from one immutable file.
        "repeated_frames": len(sampled) - len(set(sampled)),
        "decodes": decodes,
        "calls": calls,
        "error_code": error,
    }


def _summary(cases: list[dict[str, Any]], policy: str) -> dict[str, Any]:
    positives = negatives = false_positives = failures = 0
    errors = []
    usage = dict.fromkeys((*_LIMITS, "repeated_frames"), 0)
    for case in cases:
        result = case["samples"][policy]
        for key in usage:
            usage[key] += result[key]
        if result["error_code"] is not None:
            failures += 1
            continue
        interval = case["flash_interval_seconds"]
        if interval is None:
            negatives += 1
            false_positives += bool(result["bright_seconds"])
        else:
            positives += 1
            start, end = interval
            hits = [t for t in result["bright_seconds"] if start <= t < end]
            if hits:
                errors.append(min(hits) - start)
    return {
        **usage,
        "failures": failures,
        "positive_cases": positives,
        "negative_cases": negatives,
        "event_hits": len(errors),
        "event_recall": len(errors) / positives if positives else None,
        "false_positives": false_positives,
        "false_positive_rate": false_positives / negatives if negatives else None,
        "mean_onset_error_seconds": (
            round(sum(errors) / len(errors), 9) if errors else None
        ),
    }


def _protocol_probes(root: Path, source: Path) -> dict[str, bool]:
    """Exercise real relation retrieval and citation validation outside trial budgets."""
    repo = ResearchRepository.init(
        root / "study",
        question="Flash test",
        git_user_name="Offline evaluation",
        git_user_email="video@example.invalid",
    )
    asset = register_video_asset(repo.path, source, commit=False)["object"].object_id
    target = repo.record(
        "hypothesis", {"statement": "Indicator flashes", "falsifier": "No light"}
    ).object_id
    ids = []
    for relation, text in (
        ("supports", "indicator flash"),
        ("refutes", "no illumination"),
    ):
        saved = record_video_evidence(
            repo.path,
            asset,
            start_seconds=0,
            end_seconds=2,
            max_frames=2,
            result=text,
            commit=False,
            **{relation: [target]},
        )
        ids.append(saved["object"].object_id)
    hits = search_video_evidence(
        repo.path, "indicator flash", target_id=target, limit=2
    )["results"]
    manifest = _sent_pack(
        prepare_video_evidence_prompt(
            repo.path, ids[:1], message="Flash?", max_frames=1
        )
    )
    [sent] = manifest["items"][0]["frames"]
    [omitted] = [
        frame for frame in repo.get(ids[0])["payload"]["frames"] if frame != sent
    ]

    def accepted(frame: dict[str, Any]) -> bool:
        finding = {
            "statement": "Pixel check",
            "frame_refs": [{"evidence_id": ids[0], **frame}],
        }
        try:
            parse_video_response(
                json.dumps({"findings": [finding], "gaps": []}), manifest
            )
        except ResearchGitError:
            return False
        return True

    return {
        "zero_overlap_counterevidence_recalled": (
            {hit["object_id"] for hit in hits} == set(ids)
            and any(hit["object_id"] == ids[1] and hit["score"] == 0 for hit in hits)
        ),
        "submitted_frame_accepted": accepted(sent),
        "omitted_frame_rejected": not accepted(omitted),
        "invalid_time_rejected": not accepted({**sent, "timestamp_seconds": 99}),
        "invalid_hash_rejected": not accepted(
            {**sent, "artifact_hash": "sha256:" + "0" * 64}
        ),
    }


def evaluate_video_policies() -> dict[str, Any]:
    """Compare three policies using synthetic FFV1 clips and actual decoded PNGs."""
    for tool in ("ffmpeg", "ffprobe", "git"):
        if shutil.which(tool) is None:
            raise ResearchGitError(f"{tool} is required for video policy evaluation")
    try:
        from PIL import Image
    except ImportError as exc:
        raise ResearchGitError(
            "Pillow is required for video policy evaluation"
        ) from exc

    cases = []
    with tempfile.TemporaryDirectory(prefix="xsci-video-eval-") as directory:
        root = Path(directory)
        for begin, end in _TRIGGERS:
            trigger = (begin / _FPS, end / _FPS)
            for offset, length in _FLASHES:
                onset = begin + offset
                source = root / f"case-{len(cases)}.mkv"
                _render(source, onset, length)
                cases.append(
                    {
                        "trigger_window_seconds": list(trigger),
                        "flash_interval_seconds": (
                            [onset / _FPS, (onset + length) / _FPS] if length else None
                        ),
                        "samples": {
                            policy: _sample(source, policy, trigger)
                            for policy in _POLICIES
                        },
                    }
                )
        probes = _protocol_probes(root, root / "case-0.mkv")

    policies = {key: _summary(cases, key) for key in _POLICIES}
    version = _run_media_tool("ffmpeg", ["-version"], timeout=10)
    report = {
        "protocol_kind": VIDEO_POLICY_EVAL_PROTOCOL,
        "completed": all(probes.values())
        and not any(row["failures"] for row in policies.values()),
        "case_count": len(cases),
        "limits_per_case": dict(_LIMITS),
        "fixture": {
            "fps": _FPS,
            "time_base": str(_STREAM_BASE),
            "duration_seconds": _DURATION,
            "ffmpeg": version.splitlines()[0],
            "pillow": Image.__version__,
        },
        "cases": cases,
        "policies": policies,
        "probes": probes,
        "provider_calls": 0,
        "provider_cost": None,
        "model_accuracy": None,
        "limitations": (
            "Synthetic sampling only. Uniform uses 12 frames, triggered uses 8 then 4 "
            "inside the supplied coarse window. Ranked event uses the same cue "
            "and one nonuniform pass. Calls count local pixel batches. "
            "Decode attempts and repeated timestamps are counted per case. Rates exclude "
            "failed trials and onset error covers hits only. Protocol probes are separate "
            "from policy budgets. No model or scientific claim was evaluated."
        ),
    }
    report["report_hash"] = canonical_content_hash(report)
    return report
