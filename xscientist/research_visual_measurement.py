"""Measure local RGB8 reconstruction and edit evidence for a pinned review.

Only the caller's image manifest supplies paths. Relative paths are resolved
from the working directory. The protocol and the resulting report have no
filesystem authority. Hashes cover the original encoded bytes. Pixel statistics
use decoded channels with no scaling, EXIF rotation, alignment or color mapping.
"""

from __future__ import annotations

import hashlib
import io
import math

from ai_scientist.utils.safe_files import read_bounded_regular_file

from .research_git import ResearchGitError
from .research_transfer_evaluation import _fields
from .research_visual_review import (
    _BOXES,
    _check_boxes,
    _verified_spec,
    evaluate_visual_review,
)

_MAX_BYTES = 32 * 1024**2
_MAX_PIXELS = 16 * 1024**2
_MAX_EDITS = 32


def _read_rgb(path, *, expected_hash=None, size=None):
    try:
        from PIL import Image
    except ImportError:
        raise ResearchGitError("Pillow is required for visual measurements") from None
    if (
        type(path) is not str
        or not path
        or "://" in path
        or path.startswith(("//", "\\\\"))
    ):
        raise ResearchGitError("expected a local visual image path")
    try:
        data = read_bounded_regular_file(path, maximum=_MAX_BYTES, label="visual image")
    except (ValueError, OSError):
        raise ResearchGitError("cannot read bounded local visual image") from None
    image_hash = "sha256:" + hashlib.sha256(data).hexdigest()
    if expected_hash is not None and image_hash != expected_hash:
        raise ResearchGitError("visual image hash mismatch")
    try:
        with Image.open(io.BytesIO(data), formats=("JPEG", "PNG")) as header:
            # Pillow can silently downconvert 16-bit truecolor PNGs to RGB.
            if (
                header.format not in ("JPEG", "PNG")
                or header.mode != "RGB"
                or "transparency" in header.info
                or getattr(header, "n_frames", 1) != 1
                or header.width * header.height > _MAX_PIXELS
                or (size is not None and header.size != size)
                or (header.format == "PNG" and data[24] != 8)
                or (header.format == "JPEG" and header.bits != 8)
            ):
                raise ValueError
            header.verify()
        with Image.open(io.BytesIO(data), formats=("JPEG", "PNG")) as image:
            image.load()
            return image.copy(), image_hash
    except Exception:
        # Outside codec exceptions may expose filenames or untrusted metadata.
        raise ResearchGitError(
            "expected equal-size, bounded RGB8 JPEG or PNG images"
        ) from None


def _difference(first, second, *, box=None):
    from PIL import ImageChops, ImageStat

    if box is not None:
        first, second = first.crop(box), second.crop(box)
    diff = ImageStat.Stat(ImageChops.difference(first, second))
    count = 3 * first.width * first.height
    if box is not None:
        return sum(diff.sum) / count
    mse = sum(diff.sum2) / count
    if mse == 0:
        raise ResearchGitError("identical pixels have no finite PSNR for this review")
    return 10 * math.log10(255**2 / mse)


def _measure_parts(rows, spec, candidate):
    if type(rows) is not list or len(rows) > _MAX_EDITS:
        raise ResearchGitError("expected up to 32 visual part checks")
    remaining = set(spec["required_parts"])
    parts = []
    for row in rows:
        if (
            type(row) is not dict
            or type(row.get("part")) is not str
            or row["part"] not in remaining
            or type(row.get("present")) is not bool
        ):
            raise ResearchGitError("unexpected, duplicate or unverified visual part")
        remaining.remove(row["part"])
        if "edit" not in row or not row["present"]:
            _fields(row, "part", "present")
            parts.append(row.copy())
            continue
        _fields(row, "part", "present", "edit", *_BOXES)
        _check_boxes(row, candidate.size)
        edited, edit_hash = _read_rgb(row["edit"], size=candidate.size)
        parts.append(
            dict(
                part=row["part"],
                present=True,
                edit_hash=edit_hash,
                part_box=row["part_box"],
                control_box=row["control_box"],
                part_mae=_difference(candidate, edited, box=row["part_box"]),
                control_mae=_difference(candidate, edited, box=row["control_box"]),
            )
        )
    return parts


def measure_visual_review(protocol, images, *, expected_protocol_hash):
    """Resolve explicitly supplied local paths and replay the semantic gate.

    images contains source, baseline, candidate, standalone and parts. A tested
    part has part, present=true, edit, part_box and control_box. Pixel boxes
    are [left, top, right, bottom], with exclusive right/bottom coordinates.
    Presence and standalone status are supplied by the host, not inferred.
    """
    spec = _verified_spec(protocol, expected_protocol_hash)
    _fields(images, "source", "baseline", "candidate", "standalone", "parts")
    source, source_hash = _read_rgb(images["source"], expected_hash=spec["source_hash"])
    for pair in spec.get("regions", {}).values():
        _check_boxes(pair, source.size)
    baseline, baseline_hash = _read_rgb(
        images["baseline"], expected_hash=spec["baseline_hash"], size=source.size
    )
    baseline_db = _difference(source, baseline)
    baseline.close()
    candidate, candidate_hash = _read_rgb(
        images["candidate"], expected_hash=spec["candidate_hash"], size=source.size
    )
    candidate_db = _difference(source, candidate)
    source.close()
    observations = {
        "source_hash": source_hash,
        "baseline_hash": baseline_hash,
        "candidate_hash": candidate_hash,
        "baseline_psnr_db": baseline_db,
        "candidate_psnr_db": candidate_db,
        "standalone": images["standalone"],
        "parts": _measure_parts(images["parts"], spec, candidate),
    }
    return evaluate_visual_review(
        protocol, observations, expected_protocol_hash=expected_protocol_hash
    )
