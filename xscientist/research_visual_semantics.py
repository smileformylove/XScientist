"""Detect source-anchored objects in two renders, independently of the generator.

A host supplies a trusted detector, never predictions or a module path in a
model response. A miss is inconclusive. A match is evidence of a class at a
location, not proof of identity, editability or independent execution.
"""

from __future__ import annotations

import hashlib
import io
import re
from copy import deepcopy

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from ai_scientist.utils.safe_files import read_bounded_regular_file
from .research_git import ResearchGitError
from .research_transfer_evaluation import _HASH, _NAME, _distinct, _fields, _valid
from .research_visual_measurement import _read_rgb
from .research_visual_review import _IMAGES, _number

_LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9 _.:/+-]{0,95}")
_ROLES = ("source", "baseline", "candidate")
_WEIGHTS = "a79551df90c79834bcd3bb3845ef9d966b5449a3a9b2833ae8404778ca5d65d2"


def ssdlite_detector(weights_path):
    """Load Torchvision SSDLite320 MobileNet V3 COCO V1 from a local checkpoint only."""
    if (
        not weights_path
        or "://" in str(weights_path)
        or str(weights_path).startswith(("//", "\\\\"))
    ):
        raise ResearchGitError("expected a local SSDLite checkpoint")
    try:
        data = read_bounded_regular_file(
            weights_path, maximum=32 * 1024**2, label="SSDLite"
        )
    except (TypeError, OSError, ValueError):
        raise ResearchGitError("cannot read local SSDLite checkpoint") from None
    if hashlib.sha256(data).hexdigest() != _WEIGHTS:
        raise ResearchGitError("expected SSDLite320 MobileNet V3 COCO V1 weights")
    try:
        import torch
        import torchvision
        from torchvision.models.detection import (
            SSDLite320_MobileNet_V3_Large_Weights,
            ssdlite320_mobilenet_v3_large,
        )

        weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
        labels = weights.meta["categories"]
        transform = weights.transforms()
        with torch.random.fork_rng(devices=[]):
            model = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None)
        model.load_state_dict(
            torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        )
        model.eval()
    except Exception:
        raise ResearchGitError(
            "compatible CPU torch and torchvision are required for SSDLite"
        ) from None

    def recognize(image):
        with torch.inference_mode():
            result = model([transform(image)])[0]
        return [
            {"label": labels[label], "box": box, "confidence": score}
            for label, box, score in zip(
                result["labels"].tolist(),
                result["boxes"].tolist(),
                result["scores"].tolist(),
            )
            if labels[label] != "N/A" and box[0] < box[2] and box[1] < box[3]
        ]

    recognize.detector_hash = digest(
        [
            "torchvision.ssdlite320_mobilenet_v3_large.coco_v1.cpu",
            str(torch.__version__),
            str(torchvision.__version__),
            _WEIGHTS,
            labels,
        ]
    )
    return recognize


def _box(box, size=(2**53 - 1, 2**53 - 1)):
    if not (
        type(box) is list
        and len(box) == 4
        and all(_number(x, 2**53 - 1) for x in box)
        and box[0] < box[2] <= size[0]
        and box[1] < box[3] <= size[1]
    ):
        raise ResearchGitError("invalid semantic detection box")


def lock_visual_semantics(spec, *, detector):
    """Pin the images, detector and anchors.

    Boxed targets require both renders to match the supplied box as well as
    the source detection. Re-lock older boxed plans before recomputing them.
    """
    _fields(spec, *_IMAGES, "targets", "min_confidence", "min_iou")
    targets = spec["targets"]
    identity = getattr(detector, "detector_hash", None)
    if not callable(detector) or not _valid(identity, _HASH):
        raise ResearchGitError("expected an identified visual detector")
    if not all(_valid(spec[k], _HASH) for k in _IMAGES):
        raise ResearchGitError("invalid semantic image hash")
    if not all(
        _number(spec[k], 1) and spec[k] > 0 for k in ("min_confidence", "min_iou")
    ):
        raise ResearchGitError("expected semantic thresholds in (0, 1]")
    if type(targets) is not list or not 1 <= len(targets) <= 32:
        raise ResearchGitError("expected 1 to 32 semantic targets")
    for target in targets:
        if type(target) is dict and "box" in target:
            _fields(target, "part", "label", "box")
            _box(target["box"])
        else:
            _fields(target, "part", "label")
        if not _valid(target["label"], _LABEL):
            raise ResearchGitError("invalid semantic label")
    if not _distinct([t["part"] for t in targets], _NAME):
        raise ResearchGitError("expected distinct semantic part identities")
    # A boxed plan must not share its hash with the former source-only rule.
    version = "v2" if any("box" in t for t in targets) else "v1"
    plan = dict(
        protocol_kind=f"xscientist.visual-semantics-protocol.{version}",
        spec=deepcopy(spec),
        detector_hash=identity,
    )
    return {**plan, "protocol_hash": digest(plan)}


def _iou(a, b):
    def area(r):
        return (r[2] - r[0]) * (r[3] - r[1])

    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    return overlap / (area(a) + area(b) - overlap) if overlap else 0.0


def _detect(detector, image):
    try:
        rows = detector(image)
    except Exception:
        raise ResearchGitError("visual detector failed") from None
    if type(rows) is not list or len(rows) > 1000:
        raise ResearchGitError("expected up to 1000 object detections")
    for row in rows:
        _fields(row, "label", "confidence", "box")
        if not _valid(row["label"], _LABEL) or not _number(row["confidence"], 1):
            raise ResearchGitError("invalid detection label or confidence")
        _box(row["box"], image.size)
    return deepcopy(rows)


def _match(spec, detections, target, source_box):
    same = [row for row in detections if row["label"] == target["label"]]
    if not same:
        return {"status": "undetected"}
    strong = [row for row in same if row["confidence"] >= spec["min_confidence"]]
    if not strong:
        return {
            "status": "low_confidence",
            "confidence": max(row["confidence"] for row in same),
        }
    target_box = target.get("box")

    def aligned(row):
        # IoU is not transitive. Filter on both anchors before deciding
        # whether multiple detections are ambiguous or one can be used.
        return all(
            _iou(box, row["box"]) >= spec["min_iou"]
            for box in (source_box, target_box)
            if box is not None
        )

    eligible = [row for row in strong if aligned(row)]
    if len(eligible) > 1 or not eligible and len(strong) > 1:
        return {"status": "ambiguous"}
    if not eligible and any(aligned(row) for row in same):
        return {"status": "low_confidence"}
    best = (eligible or strong)[0]
    anchor = source_box if source_box is not None else target_box
    hit = dict(
        **best,
        status="matched" if eligible else "spatial_mismatch",
        iou=_iou(anchor, best["box"]) if anchor is not None else None,
    )
    if target_box is not None:
        hit["target_iou"] = _iou(target_box, best["box"])
    return hit


def _matches(spec, detections, anchors=None):
    hits = []
    assignments = {}
    for i, target in enumerate(spec["targets"]):
        if anchors is not None and anchors[i]["status"] != "matched":
            hits.append({"status": "unanchored"})
            continue
        source_box = anchors[i]["box"] if anchors is not None else None
        hit = _match(spec, detections, target, source_box)
        hits.append(hit)
        if hit["status"] == "matched":
            key = (target["label"], *hit["box"])
            assignments.setdefault(key, []).append(hit)
    for group in assignments.values():
        if len(group) > 1:
            for hit in group:
                hit["status"] = "ambiguous"
    return hits


def evaluate_visual_semantics(protocol, images, *, detector, expected_protocol_hash):
    """Recompute from three bounded, equal-size RGB8 files with a pinned detector."""
    _fields(protocol, "protocol_kind", "protocol_hash", "spec", "detector_hash")
    plan = lock_visual_semantics(protocol["spec"], detector=detector)
    if protocol != plan or expected_protocol_hash != plan["protocol_hash"]:
        raise ResearchGitError("visual semantics protocol hash mismatch")
    _fields(images, *_ROLES)
    spec = plan["spec"]
    size = None
    results = {}
    for role in _ROLES:
        image, _ = _read_rgb(
            images[role], expected_hash=spec[role + "_hash"], size=size
        )
        with image:
            size = image.size
            for target in spec["targets"]:
                if "box" in target:
                    _box(target["box"], size)
            results[role] = _matches(
                spec, _detect(detector, image), results.get("source")
            )
    rows = [
        dict(
            part=t["part"],
            label=t["label"],
            **{role: results[role][i] for role in _ROLES},
        )
        for i, t in enumerate(spec["targets"])
    ]
    status = {row["candidate"]["status"] for row in rows}
    decision = "needs_evidence"
    if status == {"matched"}:
        decision = "matched"
    elif "spatial_mismatch" in status:
        decision = "reject"
    report = dict(
        protocol_kind="xscientist.visual-semantics.v1",
        protocol_hash=expected_protocol_hash,
        detector_hash=plan["detector_hash"],
        rows=rows,
        decision=decision,
        baseline_matches=sum(row["baseline"]["status"] == "matched" for row in rows),
        candidate_matches=sum(row["candidate"]["status"] == "matched" for row in rows),
        scientific_promotion_allowed=False,
    )
    return {**report, "report_hash": digest(report)}


def measure_semantic_review(
    protocol,
    images,
    *,
    detector,
    expected_protocol_hash,
    review_protocol,
    expected_review_hash,
):
    """Gate pinned intervention measurements on recomputed candidate detections.

    Supply source/baseline/candidate paths, standalone and edits. Each edit
    names a part, edit file and paired pixel boxes. Caller-provided presence
    flags are forbidden. Missing detections never establish absence.
    """
    from .research_visual_measurement import measure_visual_review
    from .research_visual_review import _verified_spec, _BOXES, _check_boxes

    _fields(images, *_ROLES, "standalone", "edits")
    review = _verified_spec(review_protocol, expected_review_hash)
    _fields(protocol, "protocol_kind", "protocol_hash", "spec", "detector_hash")
    targets = lock_visual_semantics(protocol["spec"], detector=detector)["spec"]
    if any(review[k] != targets[k] for k in _IMAGES) or set(
        review["required_parts"]
    ) != {t["part"] for t in targets["targets"]}:
        raise ResearchGitError("visual and semantic comparisons differ")
    edits = images["edits"]
    if type(edits) is not list or len(edits) > len(review["required_parts"]):
        raise ResearchGitError("invalid semantic edits")
    by_part = {}
    for edit in edits:
        _fields(edit, "part", "edit", *_BOXES)
        name = edit["part"]
        if (
            not _valid(name, _NAME)
            or name not in review["required_parts"]
            or name in by_part
        ):
            raise ResearchGitError("unknown or duplicate edit")
        _check_boxes(edit)
        by_part[name] = edit
    paths = {k: images[k] for k in _ROLES}
    semantics = evaluate_visual_semantics(
        protocol,
        paths,
        detector=detector,
        expected_protocol_hash=expected_protocol_hash,
    )
    parts = []
    for row in semantics["rows"]:
        if row["candidate"]["status"] != "matched":
            continue
        name = row["part"]
        edit = by_part.get(name, {"part": name})
        if "edit" in edit and _iou(edit["part_box"], row["candidate"]["box"]) == 0:
            raise ResearchGitError("edit must overlap the detected part")
        parts.append(dict(edit, present=True))
    result = measure_visual_review(
        review_protocol,
        dict(paths, standalone=images["standalone"], parts=parts),
        expected_protocol_hash=expected_review_hash,
    )
    report = dict(
        protocol_kind="xscientist.semantic-visual-review.v1",
        semantics=semantics,
        review=result,
        decision="reject" if semantics["decision"] == "reject" else result["decision"],
    )
    return {**report, "report_hash": digest(report)}
