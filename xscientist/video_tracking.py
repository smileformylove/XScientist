"""Bounded feature tracking over already decoded video evidence."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from itertools import pairwise
from math import ceil, floor, hypot, isfinite
from typing import Any

from ai_scientist.protocol.canonical_json import canonical_content_hash

from .research_git import ResearchGitError
from .video_region import _bounds, normalize_roi


@dataclass
class _Pair:
    points: Any
    flow: Any
    camera: Any
    inliers: int
    cut: bool


def _validate(images, timestamps, box, image_type):
    if (
        not isinstance(images, Sequence)
        or not isinstance(timestamps, Sequence)
        or not 2 <= len(images) <= 64
        or len(images) != len(timestamps)
        or any(type(t) not in (int, float) or not 0 <= t < 2**53 for t in timestamps)
        or any(float(a) >= float(b) for a, b in pairwise(timestamps))
    ):
        raise ResearchGitError(
            "tracking requires 2–64 frames and increasing video timestamps"
        )
    if any(
        not isinstance(im, image_type)
        or im.mode != "RGB"
        or im.size != images[0].size
        or min(im.size) < 24
        or max(im.size) > 768
        or getattr(im, "is_animated", False)
        for im in images
    ):
        raise ResearchGitError(
            "tracking requires same-size RGB frames of 24–768 pixels per side"
        )
    if box is not None:
        x, y, u, v = _bounds(box)
        w, h = images[0].size
        left, top = floor(x * w), floor(y * h)
        roi = (left, top, ceil(u * w) - left, ceil(v * h) - top)
        if min(roi[2:]) < 6:
            raise ResearchGitError(
                "tracking region must span at least six pixels per side"
            )
        return roi


def _flow(a, b, cv, np):
    """Discard occluded and inconsistent point matches in both directions."""
    pts = cv.goodFeaturesToTrack(a, maxCorners=256, qualityLevel=0.012, minDistance=4)
    if pts is None:
        empty = np.empty((0, 2), dtype=np.float32)
        return empty, empty
    options = dict(winSize=(15, 15), maxLevel=3)
    live, ok, err = cv.calcOpticalFlowPyrLK(a, b, pts, None, **options)
    back, valid, _ = cv.calcOpticalFlowPyrLK(b, a, live, None, **options)
    h, w = a.shape
    keep = (
        (ok[:, 0] == 1)
        & (valid[:, 0] == 1)
        & (err[:, 0] <= 25)
        & (np.linalg.norm(back - pts, axis=2)[:, 0] <= 1.25)
        & (live[:, 0] >= 0).all(axis=1)
        & (live[:, 0] < (w, h)).all(axis=1)
    )
    return pts[keep, 0], (live - pts)[keep, 0]


def _inside(points, box):
    x, y, w, h = box
    return ((points >= (x, y)) & (points < (x + w, y + h))).all(axis=1)


def _global(points, delta, shape, np):
    """Estimate only translation, and only from spatially dispersed matches."""
    h, w = shape
    if len(delta) >= 6:
        shift = np.median(delta, axis=0)
        keep = np.linalg.norm(delta - shift, axis=1) <= max(1.5, 0.004 * hypot(w, h))
        count = int(keep.sum())
        if count >= max(6, 0.5 * len(delta)):
            spread = np.ptp(points[keep], axis=0)
            if (spread >= (w * 0.35, h * 0.35)).all():
                return np.median(delta[keep], axis=0), count
    return None, 0


def _pair(a, b, cv, np):
    points, flow = _flow(a, b, cv, np)
    camera, count = _global(points, flow, a.shape, np)
    # A failed flow fit alone also occurs on smooth or stationary images.
    # Require a broad photometric disagreement before declaring a cut.
    cut = camera is None and float(cv.absdiff(a, b).mean()) > 46
    return _Pair(points, flow, camera, count, cut)


def _moving_group(pair, shape, np):
    """Locate a compact group whose displacement differs from the background."""
    if pair.camera is None:
        return None
    h, w = shape
    diagonal = hypot(w, h)
    residual = np.linalg.norm(pair.flow - pair.camera, axis=1)
    candidates = np.flatnonzero(residual >= max(1.5, 0.006 * diagonal))
    best = 1
    result = None
    for i in candidates:
        nearby = np.linalg.norm(pair.points - pair.points[i], axis=1) < diagonal * 0.16
        similar = np.linalg.norm(pair.flow - pair.flow[i], axis=1) < max(
            1.25, 0.004 * diagonal
        )
        group = nearby & similar
        if group.sum() > best:
            best = int(group.sum())
            result = pair.points[group]
    if result is None:
        return None
    lo = np.maximum(np.floor(result.min(axis=0)) - 4, 0)
    hi = np.minimum(np.ceil(result.max(axis=0)) + 5, (w, h))
    return tuple(map(int, (*lo, *(hi - lo))))


def _seed(pairs, start, shape, np):
    # Look ahead within this shot so a stationary opening does not lock the
    # automatic selection onto the background before a subject starts moving.
    for i in range(start, len(pairs)):
        if pairs[i].cut:
            break
        region = _moving_group(pairs[i], shape, np)
        if region is not None:
            return i, region
    return None, None


def _advance(pair, region, previous, current, anchor, np):
    """Follow the same group, checking its appearance against the initial patch."""
    x, y, w, h = region
    chosen = _inside(pair.points, region)
    flow = pair.flow[chosen]
    if len(flow) < 2:
        return None
    delta = np.median(flow, axis=0)
    keep = np.linalg.norm(flow - delta, axis=1) <= max(1.5, 0.04 * min(w, h))
    if int(keep.sum()) < max(2, len(flow) / 2):
        return None
    delta = np.median(flow[keep], axis=0)
    u, v = x + round(float(delta[0])), y + round(float(delta[1]))
    if u < 0 or v < 0 or u + w > current.shape[1] or v + h > current.shape[0]:
        return None
    patch = current[v : v + h, u : u + w].astype(np.float32)
    old = previous[y : y + h, x : x + w]
    change = float(np.abs(patch - old).mean())
    drift = float(np.abs(patch - anchor).mean())
    if change > 32 or drift > 48:
        return None
    confidence = float(keep.mean()) * (1 - max(change / 64, drift / 96))
    # Exclude the tracked group from the camera fit. A dominant foreground
    # object must never become its own background reference.
    camera, inliers = _global(
        pair.points[~chosen], pair.flow[~chosen], current.shape, np
    )
    return (u, v, w, h), delta, camera, inliers, int(keep.sum()), confidence


def _box(region, width, height):
    x, y, w, h = region
    return dict(
        x=round(x / width, 9),
        y=round(y / height, 9),
        width=round(w / width, 9),
        height=round(h / height, 9),
    )


def _motion(delta, diagonal):
    if delta is None:
        return None
    amount = hypot(*delta) / diagonal
    if not isfinite(amount):
        raise ResearchGitError("nonfinite target motion")
    return round(min(1.0, amount), 6)


def _track(images, timestamps, box, cv, np, image_type):
    initial = _validate(images, timestamps, box, image_type)
    width, height = images[0].size
    diagonal = hypot(width, height)
    grays = [cv.cvtColor(np.asarray(im), cv.COLOR_RGB2GRAY) for im in images]
    pairs = [_pair(a, b, cv, np) for a, b in pairwise(grays)]
    seed, region = (0, initial) if initial else _seed(pairs, 0, grays[0].shape, np)
    frames = []
    identity = 0
    active = None
    for i, (im, timestamp) in enumerate(zip(images, timestamps, strict=True)):
        status = "unavailable"
        camera = relative = None
        matched = inliers = 0
        confidence = 0.0
        if i and pairs[i - 1].cut:
            status = "cut"
            active = None
            if box is None:
                seed, region = _seed(pairs, i + 1, grays[0].shape, np)
        else:
            if i:
                camera, inliers = pairs[i - 1].camera, pairs[i - 1].inliers
            if i == seed:
                identity += 1
                active = region
                x, y, w, h = active
                anchor = grays[i][y : y + h, x : x + w]
                status = "seed"
            elif active is not None:
                result = _advance(
                    pairs[i - 1], active, grays[i - 1], grays[i], anchor, np
                )
                if result is None:
                    active = None
                    status = "lost"
                    if box is None:
                        # A new cluster is a new trajectory, never an implicit
                        # re-identification across an occluded interval.
                        seed, region = _seed(pairs, i + 1, grays[0].shape, np)
                else:
                    active, delta, camera, inliers, matched, confidence = result
                    if camera is not None:
                        relative = _motion(delta - camera, diagonal)
                    status = "tracked"
        frames.append(
            {
                "timestamp_seconds": float(timestamp),
                "pixel_hash": "sha256:" + sha256(im.tobytes()).hexdigest(),
                "box": _box(active, width, height) if active else None,
                "track_id": identity if active else None,
                "status": status,
                "confidence": round(confidence, 6),
                "relative_motion": relative,
                "camera_motion": _motion(camera, diagonal),
                "camera_inliers": inliers,
                "target_inliers": matched,
                "break_before": i > 0 and status != "tracked",
            }
        )
    report = {
        "protocol_kind": "xscientist.video-target-track.v1",
        "strategy": "forward_backward_lk_translation_v1",
        "opencv_version": cv.__version__,
        "numpy_version": np.__version__,
        "selection": "auto" if box is None else "explicit",
        "requested_box": normalize_roi(box) if box is not None else None,
        "image_size": [width, height],
        "frames": frames,
        "tracked_pairs": sum(r["status"] == "tracked" for r in frames),
        "moving_pairs": sum(
            r["relative_motion"] is not None
            and r["relative_motion"] >= 0.01
            and r["confidence"] >= 0.5
            for r in frames
        ),
        "cut_count": sum(r["status"] == "cut" for r in frames),
        "lost_count": sum(r["status"] == "lost" for r in frames),
    }
    return {**report, "track_hash": canonical_content_hash(report)}


def track_video_target(
    images: Sequence[Any],
    timestamps: Sequence[float],
    *,
    box: Mapping[str, float] | None = None,
) -> dict:
    """Track one target in ordered RGB samples from one source, stream and ROI.

    The caller supplies verified image pixels. Motion measures displacement
    per sampled pair in image diagonals. A missing background estimate leaves
    relative motion unknown. Automatic selection looks for a moving group.
    """
    try:
        import cv2
        import numpy as np
        from PIL import Image
    except (ImportError, OSError, RuntimeError):
        raise ResearchGitError(
            "target tracking requires the video-tracking extra"
        ) from None
    try:
        return _track(images, timestamps, box, cv2, np, Image.Image)
    except ResearchGitError:
        raise
    except (cv2.error, ValueError, RuntimeError, OSError):
        raise ResearchGitError("unable to track target in RGB frames") from None
