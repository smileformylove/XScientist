"""One bounded repair of a render using only automatic source detections.

The trusted host generates an artifact and renders it independently of the
detector. The verifier reads both files and checks their identities. Only the
host can establish that the raster actually came from that artifact.
"""

from __future__ import annotations

import hashlib
import math
from copy import deepcopy

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from ai_scientist.utils.safe_files import BoundedFileError, read_bounded_regular_file
from .research_git import ResearchGitError
from .research_transfer_evaluation import _HASH, _fields, _valid
from .research_visual_measurement import _MAX_BYTES, _difference, _read_rgb
from .research_visual_review import _number
from .research_visual_semantics import (
    _ROLES,
    _detect,
    lock_visual_semantics,
    evaluate_visual_semantics,
)


def _detector_cache(detector):
    """One measurement per distinct RGB raster within this fixed-size trial."""
    identity = getattr(detector, "detector_hash", None)
    if not callable(detector) or not _valid(identity, _HASH):
        raise ResearchGitError("expected an identified detector")
    cache = {}

    def detect(image):
        key = hashlib.sha256(image.tobytes()).digest()
        if key not in cache:
            cache[key] = _detect(detector, image)
        return cache[key]

    detect.detector_hash = identity
    return detect


def _measure(images, pins, anchors, detect, policy):
    spec = dict(
        source_hash=pins["source"],
        baseline_hash=pins["baseline"],
        candidate_hash=pins["candidate"],
        targets=anchors,
        min_confidence=policy["min_confidence"],
        min_iou=policy["min_iou"],
    )
    plan = lock_visual_semantics(spec, detector=detect)
    return evaluate_visual_semantics(
        plan, images, detector=detect, expected_protocol_hash=plan["protocol_hash"]
    )


def _targets(rows, size, policy):
    from PIL import Image

    w, h = size
    pad = policy["padding"]
    targets = []
    with Image.new("L", size) as mask:
        for row in rows:
            source = row["source"]["box"]
            x, y, r, b = source
            box = [
                max(0, math.floor(x) - pad),
                max(0, math.floor(y) - pad),
                min(w, math.ceil(r) + pad),
                min(h, math.ceil(b) + pad),
            ]
            # Charge overlapping regions only once. Never silently crop an
            # oversize object into a smaller, unrelated repair.
            with mask.copy() as trial:
                trial.paste(255, tuple(box))
                if trial.histogram()[255] > policy["max_region_fraction"] * w * h:
                    continue
            mask.paste(255, tuple(box))
            targets.append(
                dict(
                    part=row["part"],
                    label=row["label"],
                    box=box,
                    source_box=source,
                    status=row["candidate"]["status"],
                )
            )
            if len(targets) == policy["max_targets"]:
                break
    return targets


def _pixel_checks(paths, pins, receipt, request, metrics):
    from PIL import ImageChops

    size = tuple(request["size"])
    policy = request["policy"]
    reasons = []

    def read(path, pin):
        return _read_rgb(path, expected_hash=pin, size=size)[0]

    with (
        read(paths["source"], pins["source"]) as source,
        read(paths["candidate"], pins["candidate"]) as candidate,
        read(receipt["image"], receipt["image_hash"]) as output,
    ):
        r, g, b = ImageChops.difference(candidate, output).split()
        mask = ImageChops.lighter(r, ImageChops.lighter(g, b))
        total = size[0] * size[1]
        changed = total - mask.histogram()[0]
        regions = [tuple(t["box"]) for t in request["targets"]]
        if any(mask.crop(box).getbbox() is None for box in regions):
            reasons.append("unchanged_target")
        for box in regions:
            mask.paste(0, box)
        outside = total - mask.histogram()[0]
        metrics.update(
            changed_pixels=changed,
            outside_pixels=outside,
            outside_fraction=outside / total,
        )
        if outside / total > policy["max_outside_fraction"]:
            reasons.append("outside_region")
        if ImageChops.difference(source, output).getbbox() is None:
            return reasons + ["source_copy"]
        before, after = _difference(source, candidate), _difference(source, output)
        metrics.update(
            candidate_psnr_db=before, repair_psnr_db=after, psnr_delta_db=after - before
        )
        if before - after > policy["max_psnr_drop_db"]:
            reasons.append("quality_loss")
    return reasons


def _verify(receipt, paths, pins, request, detect, report):
    _fields(receipt, "request_hash", "image", "image_hash", "artifact", "artifact_hash")
    # Detach the manifest before any detector callback can change its pins.
    receipt = receipt.copy()
    if not (
        receipt["request_hash"] == request["request_hash"]
        and _valid(receipt["artifact_hash"], _HASH)
        and _valid(receipt["image_hash"], _HASH)
        and type(receipt["artifact"]) is str
    ):
        return ["invalid_receipt"]
    policy = request["policy"]
    payload = read_bounded_regular_file(
        receipt["artifact"], maximum=policy["byte_budget"], label="repair"
    )
    if (
        not payload
        or receipt["artifact_hash"] in (*pins.values(), receipt["image_hash"])
        or "sha256:" + hashlib.sha256(payload).hexdigest() != receipt["artifact_hash"]
    ):
        return ["invalid_artifact"]
    metrics = {"bytes": len(payload)}
    reasons = _pixel_checks(paths, pins, receipt, request, metrics)
    after = _measure(
        dict(paths, candidate=receipt["image"]),
        dict(pins, candidate=receipt["image_hash"]),
        request["anchors"],
        detect,
        policy,
    )
    # A detector may have replaced either output after it was first read.
    # Only publish measurements and identities for a still-verifiable pair.
    if payload != read_bounded_regular_file(
        receipt["artifact"], maximum=policy["byte_budget"], label="repair"
    ):
        return ["invalid_artifact"]
    _read_rgb(
        receipt["image"],
        expected_hash=receipt["image_hash"],
        size=tuple(request["size"]),
    )[0].close()
    report.update(
        artifact_hash=receipt["artifact_hash"],
        repair_hash=receipt["image_hash"],
        metrics=metrics,
        after=after,
    )

    def matched(result, role):
        return {r["part"] for r in result["rows"] if r[role]["status"] == "matched"}

    old = matched(report["before"], "candidate")
    new = matched(after, "candidate")
    recovered = (new - old) & matched(report["before"], "baseline")
    report.update(recovered=len(recovered), lost=len(old - new))
    if old - new:
        reasons.append("lost_match")
    if any(t["part"] not in recovered for t in request["targets"]):
        reasons.append("incomplete_recovery")
    return reasons


def run_local_repair(
    images,
    *,
    detector,
    repair,
    expected_hashes,
    min_confidence=0.5,
    min_iou=0.35,
    max_targets=3,
    padding=2,
    max_region_fraction=0.75,
    max_outside_fraction=0.0,
    max_psnr_drop_db=0.05,
    byte_budget=98304,
):
    """Try one host-rendered repair of lost baseline matches.

    images and expected_hashes map source/baseline/candidate to paths and
    sha256:... digests. repair(request) receives only data, including targets
    with padded half-open pixel boxes. Return None to skip or a dict with
    request_hash, image and artifact paths, image_hash and artifact_hash.
    Write new files without modifying inputs. Region and outside fractions
    use the whole image area. Misses motivate experiments, not absence claims.
    """
    paths, detect, request, before, reasons = _prepare_repair(
        images,
        detector,
        repair,
        expected_hashes,
        min_confidence=min_confidence,
        min_iou=min_iou,
        max_targets=max_targets,
        padding=padding,
        max_region_fraction=max_region_fraction,
        max_outside_fraction=max_outside_fraction,
        max_psnr_drop_db=max_psnr_drop_db,
        byte_budget=byte_budget,
    )
    return _attempt_repair(
        paths,
        detector,
        detect,
        repair,
        request,
        before,
        reasons,
        kind="xscientist.local-repair.v1",
    )


def _prepare_repair(
    images,
    detector,
    repair,
    expected_hashes,
    *,
    min_confidence,
    min_iou,
    max_targets,
    padding,
    max_region_fraction,
    max_outside_fraction,
    max_psnr_drop_db,
    byte_budget,
):
    _fields(images, *_ROLES)
    _fields(expected_hashes, *_ROLES)
    if not (
        callable(repair)
        and all(_valid(v, _HASH) for v in expected_hashes.values())
        and all(
            _number(x, 1) and x > 0
            for x in (min_confidence, min_iou, max_region_fraction)
        )
        and _number(max_outside_fraction, 1)
        and _number(max_psnr_drop_db, 255)
        and type(max_targets) is int
        and 1 <= max_targets <= 32
        and type(padding) is int
        and 0 <= padding <= 65536
        and type(byte_budget) is int
        and 1 <= byte_budget <= _MAX_BYTES
    ):
        raise ResearchGitError("invalid repair pins or policy")
    paths, pins = images.copy(), expected_hashes.copy()
    detect = _detector_cache(detector)
    policy = dict(
        min_confidence=min_confidence,
        min_iou=min_iou,
        max_targets=max_targets,
        padding=padding,
        max_region_fraction=max_region_fraction,
        max_outside_fraction=max_outside_fraction,
        max_psnr_drop_db=max_psnr_drop_db,
        byte_budget=byte_budget,
    )
    with _read_rgb(paths["source"], expected_hash=pins["source"])[0] as source:
        size = source.size
        strong = [r for r in detect(source) if r["confidence"] >= min_confidence]
    strong.sort(key=lambda r: (-r["confidence"], r["label"], r["box"]))
    anchors = [
        dict(part=f"object{i}", label=r["label"], box=r["box"])
        for i, r in enumerate(strong)
    ]
    before = None
    targets = []
    reasons = []
    if not 1 <= len(anchors) <= 32:
        # Truncating detections would silently remove protection for some matches.
        reasons.append("too_many_anchors" if anchors else "no_source_anchors")
        for role in ("baseline", "candidate"):
            _read_rgb(paths[role], expected_hash=pins[role], size=size)[0].close()
    else:
        before = _measure(paths, pins, anchors, detect, policy)
        regressions = [
            r
            for r in before["rows"]
            if r["baseline"]["status"] == "matched"
            and r["candidate"]["status"] != "matched"
        ]
        targets = _targets(regressions, size, policy) if regressions else []
        if not targets:
            reasons.append("region_budget" if regressions else "no_repair_targets")
    request = dict(
        protocol_kind="xscientist.local-repair-protocol.v1",
        image_hashes=pins,
        detector_hash=detect.detector_hash,
        policy=policy,
        size=list(size),
        anchors=anchors,
        targets=targets,
        before_hash=before["report_hash"] if before else None,
    )
    return paths, detect, request, before, reasons


def _attempt_repair(paths, detector, detect, repair, request, before, reasons, *, kind):
    pins = request["image_hashes"]
    request["request_hash"] = digest(request)
    report = dict(
        protocol_kind=kind,
        request=request,
        before=before,
        after=None,
        metrics={},
        recovered=0,
        lost=0,
        scientific_promotion_allowed=False,
    )
    if request["targets"]:
        try:
            receipt = repair(deepcopy(request))
        except Exception:
            reasons.append("repair_failed")
        else:
            if receipt is None:
                reasons.append("skipped")
            else:
                try:
                    reasons = _verify(receipt, paths, pins, request, detect, report)
                except BoundedFileError as exc:
                    reasons = [
                        (
                            "byte_budget"
                            if exc.reason == "too_large"
                            else "invalid_artifact"
                        )
                    ]
                except (ResearchGitError, TypeError, ValueError, OSError):
                    reasons = ["invalid_receipt"]
    # Detectors run even when there are no repair targets. A fallback to a
    # replaced input cannot be presented as a verified render choice.
    for role in _ROLES:
        _read_rgb(paths[role], expected_hash=pins[role], size=tuple(request["size"]))[
            0
        ].close()
    if getattr(detector, "detector_hash", None) != detect.detector_hash:
        raise ResearchGitError("repair detector changed")
    report.update(
        accepted=not reasons,
        reasons=reasons,
        selected="candidate" if reasons else "repair",
        selected_hash=pins["candidate"] if reasons else report["repair_hash"],
    )
    return {**report, "report_hash": digest(report)}
