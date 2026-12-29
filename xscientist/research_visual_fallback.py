"""Protect a deployed visual baseline using only evidence observable at inference."""

from __future__ import annotations

import math

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest

from .research_git import ResearchGitError
from .research_local_repair import _detector_cache, _measure
from .research_transfer_evaluation import _HASH, _fields, _valid
from .research_visual_measurement import _read_rgb
from .research_visual_review import _number
from .research_visual_semantics import _ROLES


def _reconstruction_error(source, render):
    from PIL import ImageChops, ImageStat

    total = sum(ImageStat.Stat(ImageChops.difference(source, render)).sum2)
    if not total:
        return 0, None
    mse = total / (3 * source.width * source.height)
    return total, 10 * math.log10(255**2 / mse)


def lock_visual_fallback(
    *,
    source_hash,
    baseline_hash,
    detector,
    min_gain_db=0.0,
    min_confidence=0.5,
    min_iou=0.35,
):
    """Freeze the incumbent, observable metric, detector and margins before a trial."""
    detector_hash = getattr(detector, "detector_hash", None)
    if not (
        callable(detector)
        and all(_valid(h, _HASH) for h in (source_hash, baseline_hash, detector_hash))
        and source_hash != baseline_hash
        and _number(min_gain_db, 255)
        and all(_number(x, 1) and x > 0 for x in (min_confidence, min_iou))
    ):
        raise ResearchGitError("invalid fallback pins or policy")
    spec = dict(
        source_hash=source_hash,
        baseline_hash=baseline_hash,
        min_gain_db=min_gain_db,
        min_confidence=min_confidence,
        min_iou=min_iou,
    )
    plan = dict(
        protocol_kind="xscientist.visual-fallback-protocol.v1",
        spec=spec,
        detector_hash=detector_hash,
    )
    return {**plan, "protocol_hash": digest(plan)}


def evaluate_visual_fallback(
    protocol, images, *, detector, expected_protocol_hash, candidate_hash
):
    """Return a pinned render choice. The host retains both artifacts.

    Use only if the target itself is an input to the task. No target annotations
    or host-reported scores are accepted. Absent source anchors permit a
    pixel-only decision. A detector overflow retains the baseline. Invalid
    evidence raises rather than silently asserting a usable baseline.
    """
    _fields(protocol, "protocol_kind", "spec", "detector_hash", "protocol_hash")
    _fields(
        protocol["spec"],
        "source_hash",
        "baseline_hash",
        "min_gain_db",
        "min_confidence",
        "min_iou",
    )
    plan = lock_visual_fallback(**protocol["spec"], detector=detector)
    if (
        plan != protocol
        or plan["protocol_hash"] != expected_protocol_hash
        or not _valid(candidate_hash, _HASH)
    ):
        raise ResearchGitError("fallback protocol or candidate pin mismatch")
    _fields(images, *_ROLES)
    paths = images.copy()
    spec = plan["spec"]
    pins = dict(
        source=spec["source_hash"],
        baseline=spec["baseline_hash"],
        candidate=candidate_hash,
    )
    detect = _detector_cache(detector)
    reasons = []
    with _read_rgb(paths["source"], expected_hash=pins["source"])[0] as source:
        size = source.size
        with _read_rgb(paths["baseline"], expected_hash=pins["baseline"], size=size)[
            0
        ] as base:
            base_error, base_db = _reconstruction_error(source, base)
            if not base_error:
                raise ResearchGitError("baseline cannot be a pixel copy of the source")
        with _read_rgb(paths["candidate"], expected_hash=pins["candidate"], size=size)[
            0
        ] as proposal:
            new_error, new_db = _reconstruction_error(source, proposal)
            if not new_error:
                gain = None
                reasons.append("source_copy")
            else:
                # Subtracting rounded PSNRs can let a tie clear the margin.
                # Equal image dimensions cancel in the error ratio.
                gain = 10 * math.log10(base_error / new_error)
                if gain <= spec["min_gain_db"]:
                    reasons.append("insufficient_gain")
        rows = [r for r in detect(source) if r["confidence"] >= spec["min_confidence"]]
    rows.sort(key=lambda r: (-r["confidence"], r["label"], r["box"]))
    audit = None
    lost = []
    if len(rows) > 32:
        reasons.append("too_many_anchors")
    elif rows:
        anchors = [
            dict(part=f"object{i}", label=r["label"], box=r["box"])
            for i, r in enumerate(rows)
        ]
        audit = _measure(paths, pins, anchors, detect, spec)
        lost = [
            r["part"]
            for r in audit["rows"]
            if r["baseline"]["status"] == "matched"
            and r["candidate"]["status"] != "matched"
        ]
        if lost:
            reasons.append("lost_match")
    if getattr(detector, "detector_hash", None) != plan["detector_hash"]:
        raise ResearchGitError("fallback detector changed")
    # Detector callbacks might have replaced a file since its measurement.
    for role in _ROLES:
        _read_rgb(paths[role], expected_hash=pins[role], size=size)[0].close()
    selected = "baseline" if reasons else "candidate"
    report = dict(
        protocol_kind="xscientist.visual-fallback.v1",
        protocol_hash=expected_protocol_hash,
        candidate_hash=candidate_hash,
        baseline_psnr_db=base_db,
        candidate_psnr_db=new_db,
        gain_db=gain,
        source_anchors=len(rows),
        pixel_only=not rows,
        semantics=audit,
        lost=lost,
        reasons=reasons,
        selected=selected,
        selected_hash=pins[selected],
        scientific_promotion_allowed=False,
    )
    return {**report, "report_hash": digest(report)}
