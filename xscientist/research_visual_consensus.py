"""Independent visual vetoes and conservative object labels for generated code.

The host supplies distinct, identified detectors. Hashes do not establish that
models are independent. A confirmed class at a location is not evidence that
a code fragment implements that object or can edit it in isolation.
"""

from __future__ import annotations

import math

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest

from .research_git import ResearchGitError
from .research_transfer_evaluation import _HASH, _distinct, _fields, _valid
from .research_visual_fallback import evaluate_visual_fallback, lock_visual_fallback
from .research_visual_measurement import _read_rgb
from .research_visual_review import _number
from .research_visual_semantics import _ROLES, _detect, _iou, _matches


def _identities(detectors):
    if type(detectors) not in (list, tuple) or len(detectors) < 2:
        raise ResearchGitError("expected at least two visual detectors")
    hashes = [getattr(d, "detector_hash", None) for d in detectors]
    if not all(map(callable, detectors)) or not _distinct(hashes, _HASH):
        raise ResearchGitError("expected distinct identified visual detectors")
    return hashes


def _agree(a, b, threshold):
    return a["label"] == b["label"] and _iou(a["box"], b["box"]) >= threshold


def _groups(models, threshold):
    """Form mutual one-to-one matches. IoU agreement is not transitive."""

    def unique(hit, rows):
        found = [r for r in rows if _agree(hit, r["source"], threshold)]
        return found[0] if len(found) == 1 else None

    for first in models[0]:
        group = [unique(first["source"], rows) for rows in models]
        if all(group) and all(
            unique(r["source"], rows) is match
            for r in group
            for match, rows in zip(group, models)
        ):
            yield group


def _fuse(hits):
    # Round the mean rectangle outwards, with exclusive right and bottom.
    box = [
        (math.floor if i < 2 else math.ceil)(math.fsum(axis) / len(hits))
        for i, axis in enumerate(zip(*(r["box"] for r in hits)))
    ]
    return dict(
        label=hits[0]["label"],
        box=box,
        confidence=min(r["confidence"] for r in hits),
    )


def _summarize(models, threshold, roles):
    objects = {role: [] for role in roles}
    lost = []
    for group in _groups(models, threshold):
        matched = {}
        for role in roles:
            hits = [row[role] for row in group]
            if all(r["status"] == "matched" for r in hits) and all(
                _agree(a, b, threshold) for i, a in enumerate(hits) for b in hits[:i]
            ):
                matched[role] = _fuse(hits)
                objects[role].append(matched[role])
        if "baseline" in matched and "candidate" not in matched:
            lost.append(matched["source"])
    for rows in objects.values():
        rows.sort(key=lambda r: (-r["confidence"], r["label"], r["box"]))
    return objects, lost


def consensus_objects(
    path, *, expected_hash, detectors, min_confidence=0.5, min_iou=0.35
):
    """Return unanimous object boxes on one image, without task annotations.

    Omit ambiguous assignments. An empty list, including when the 32-anchor
    budget is exceeded, is inconclusive. For source-verified render labels
    use the multi-image report from evaluate_visual_consensus.
    """
    hashes = _identities(detectors)
    if not _valid(expected_hash, _HASH) or not all(
        _number(x, 1) and x > 0 for x in (min_confidence, min_iou)
    ):
        raise ResearchGitError("invalid consensus image pin or thresholds")
    models = []
    for detector in tuple(detectors):
        with _read_rgb(path, expected_hash=expected_hash)[0] as image:
            rows = _detect(detector, image)
        targets = [r for r in rows if r["confidence"] >= min_confidence]
        spec = dict(targets=targets, min_confidence=min_confidence, min_iou=min_iou)
        hits = _matches(spec, rows) if len(targets) <= 32 else []
        models.append([dict(source=h) for h in hits if h["status"] == "matched"])
    if hashes != _identities(detectors):
        raise ResearchGitError("consensus detector changed")
    _read_rgb(path, expected_hash=expected_hash)[0].close()
    return _summarize(models, min_iou, ("source",))[0]["source"]


def _byte_count(value):
    return type(value) is int and 0 < value < 2**53


def lock_visual_consensus(
    *,
    source_hash,
    baseline_hash,
    detectors,
    min_confidence=0.5,
    min_iou=0.35,
    min_gain_db=0.0,
    db_per_kib=0.0,
    baseline_bytes=None,
    max_loss_db=0.0,
    require_anchors=False,
):
    """Pin model order, margins and any exchange rate for smaller code.

    The host must measure complete code bytes, including the semantic layer.
    Code size can offset a reconstruction loss only within max_loss_db.
    require_anchors additionally requires at least one shared source object.
    """
    hashes = _identities(detectors)
    if (
        not _number(db_per_kib, 255)
        or not _number(max_loss_db, 255)
        or type(require_anchors) is not bool
        or (baseline_bytes is not None or db_per_kib)
        and not _byte_count(baseline_bytes)
    ):
        raise ResearchGitError("invalid consensus budget or policy")
    spec = dict(
        source_hash=source_hash,
        baseline_hash=baseline_hash,
        min_confidence=min_confidence,
        min_iou=min_iou,
        min_gain_db=min_gain_db,
    )
    plans = [lock_visual_fallback(**spec, detector=d) for d in detectors]
    plan = dict(
        protocol_kind="xscientist.visual-consensus-protocol.v1",
        detector_hashes=hashes,
        models=plans,
        spec=dict(
            **spec,
            db_per_kib=db_per_kib,
            baseline_bytes=baseline_bytes,
            max_loss_db=max_loss_db,
            require_anchors=require_anchors,
        ),
    )
    return {**plan, "protocol_hash": digest(plan)}


def evaluate_visual_consensus(
    protocol,
    images,
    *,
    expected_protocol_hash,
    candidate_hash,
    detectors,
    candidate_bytes=None,
):
    """Recompute the frozen visual gates, including every model's own veto.

    The single-model reports retain their original PSNR-only margins. At the
    ensemble level only that margin is replaced by a size-adjusted comparison.
    A lost match vetoes even when another model has no such source anchor.
    A source copy, anchor overflow or lost spatial consensus cannot be offset.
    Absence of anchors permits a pixel-and-size decision by default.
    """
    _fields(
        protocol, "protocol_kind", "spec", "models", "detector_hashes", "protocol_hash"
    )
    _fields(
        protocol["spec"],
        "source_hash",
        "baseline_hash",
        "min_confidence",
        "min_iou",
        "min_gain_db",
        "db_per_kib",
        "baseline_bytes",
        "max_loss_db",
        "require_anchors",
    )
    plan = lock_visual_consensus(**protocol["spec"], detectors=detectors)
    if (
        protocol != plan
        or expected_protocol_hash != plan["protocol_hash"]
        or digest({k: v for k, v in protocol.items() if k != "protocol_hash"})
        != expected_protocol_hash
    ):
        raise ResearchGitError("visual consensus protocol mismatch")
    spec = plan["spec"]
    base = spec["baseline_bytes"]
    if (
        base is None
        and candidate_bytes is not None
        or base is not None
        and not _byte_count(candidate_bytes)
    ):
        raise ResearchGitError("expected paired code byte counts")
    _fields(images, *_ROLES)
    paths = images.copy()
    models = [
        evaluate_visual_fallback(
            p,
            paths,
            detector=d,
            expected_protocol_hash=p["protocol_hash"],
            candidate_hash=candidate_hash,
        )
        for p, d in zip(plan["models"], tuple(detectors))
    ]
    if _identities(detectors) != plan["detector_hashes"]:
        raise ResearchGitError("consensus detector changed")
    rows = [
        [
            r
            for r in (m["semantics"] or {}).get("rows", [])
            if r["source"]["status"] == "matched"
        ]
        for m in models
    ]
    objects, lost = _summarize(rows, spec["min_iou"], _ROLES)
    reasons = sorted(
        {
            reason
            for m in models
            for reason in m["reasons"]
            if reason != "insufficient_gain"
        }
    )
    if spec["require_anchors"] and not objects["source"]:
        reasons.append("missing_consensus")
    if lost:
        reasons.append("lost_consensus")
    gain = models[0]["gain_db"]
    saved = base - candidate_bytes if base is not None else 0
    net = None if gain is None else gain + saved * spec["db_per_kib"] / 1024
    if net is not None:
        if net <= spec["min_gain_db"]:
            reasons.append("insufficient_gain")
        elif gain < -spec["max_loss_db"]:
            reasons.append("excessive_loss")
    selected = "baseline" if reasons else "candidate"
    report = dict(
        protocol_kind="xscientist.visual-consensus.v1",
        protocol_hash=expected_protocol_hash,
        detector_hashes=plan["detector_hashes"],
        candidate_hash=candidate_hash,
        baseline_bytes=base,
        candidate_bytes=candidate_bytes,
        gain_db=gain,
        net_gain_db=net,
        models=models,
        objects=objects,
        lost_consensus=lost,
        pixel_only=all(m["pixel_only"] for m in models),
        reasons=reasons,
        selected=selected,
        selected_hash=spec["baseline_hash"] if reasons else candidate_hash,
        scientific_promotion_allowed=False,
    )
    return {**report, "report_hash": digest(report)}
