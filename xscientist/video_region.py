"""Recomputable crops of already sampled PNG frames, with no rescaling.

Coordinates are fractions of the sampled frame, measured right and down from
its top-left corner. Round the left/top edges down and the right/bottom edges
up to select intersecting pixels. The resulting pixel box is half-open.
"""

from __future__ import annotations

import io
import math
import struct
from collections.abc import Mapping
from fractions import Fraction
from typing import Any

from .research_git import ResearchGitError

_FIELDS = ("x", "y", "width", "height")
_MAX_BYTES = 4 * 1024**2
_MAX_DIMENSION = 768
_PNG_HEADER = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"


def _bounds(value: Any) -> tuple[Fraction, Fraction, Fraction, Fraction]:
    if not isinstance(value, Mapping) or set(value) != set(_FIELDS):
        raise ResearchGitError("ROI requires exactly x, y, width and height")
    numbers = [value[key] for key in _FIELDS]
    if any(type(v) not in (int, float) or not 0 <= v <= 1 for v in numbers):
        raise ResearchGitError("ROI coordinates must be finite numbers in [0, 1]")
    # Use the decimal JSON values to avoid adding a pixel for (0.1 + 0.2) * 10.
    x, y, width, height = (Fraction(str(v)) for v in numbers)
    if not width or not height or x + width > 1 or y + height > 1:
        raise ResearchGitError("ROI must have positive area inside the sampled frame")
    return x, y, x + width, y + height


def normalize_roi(value: Any) -> dict[str, float]:
    """Return validated normalized coordinates without importing an image codec."""
    left, top, right, bottom = _bounds(value)
    return {
        "x": float(left),
        "y": float(top),
        "width": float(right - left),
        "height": float(bottom - top),
    }


def _decode(png: bytes, *, cropped: bool = False) -> Any:
    if (
        not isinstance(png, bytes)
        or not 33 <= len(png) <= _MAX_BYTES
        or not png.startswith(_PNG_HEADER)
    ):
        raise ResearchGitError("ROI requires a bounded PNG frame")
    # Reject oversized IHDRs before opening the decoder or reading metadata.
    size = struct.unpack_from(">II", png, 16)
    if not all(1 <= n <= _MAX_DIMENSION for n in size):
        raise ResearchGitError("ROI frame dimensions exceed sampled frame limits")
    try:
        from PIL import Image
    except ImportError:
        raise ResearchGitError("Pillow is required for video region crops") from None
    try:
        with Image.open(io.BytesIO(png), formats=["PNG"]) as check:
            check.verify()
        with Image.open(io.BytesIO(png), formats=["PNG"]) as image:
            if image.size != size or image.n_frames != 1:
                raise ValueError("invalid frame")
            image.load()
            if cropped and (image.mode != "RGB" or image.info):
                raise ValueError("expected a metadata-free RGB crop")
            return image.convert("RGB")
    except Exception:
        # Codec diagnostics can contain file names and untrusted image metadata.
        raise ResearchGitError("invalid video region PNG") from None


def _region(png: bytes, roi: Mapping[str, float]) -> Any:
    left, top, right, bottom = _bounds(roi)
    with _decode(png) as image:
        box = (
            math.floor(left * image.width),
            math.floor(top * image.height),
            math.ceil(right * image.width),
            math.ceil(bottom * image.height),
        )
        region = image.crop(box)
        region.info.clear()
        return region


def crop_frame(png: bytes, roi: Mapping[str, float]) -> bytes:
    """Encode selected RGB pixels as a metadata-free single-frame PNG."""
    with _region(png, roi) as image, io.BytesIO() as output:
        try:
            image.save(output, format="PNG", optimize=False, compress_level=6)
        except Exception:
            raise ResearchGitError("could not encode video region PNG") from None
        if output.tell() > _MAX_BYTES:
            raise ResearchGitError("video region PNG exceeds the frame size limit")
        return output.getvalue()


def verify_crop(
    parent_bytes: bytes, roi: Mapping[str, float], cropped_bytes: bytes
) -> None:
    """Verify size and RGB pixels independently of the PNG compressor version."""
    with (
        _region(parent_bytes, roi) as expected,
        _decode(cropped_bytes, cropped=True) as actual,
    ):
        if expected.size != actual.size or expected.tobytes() != actual.tobytes():
            raise ResearchGitError(
                "video region does not match its parent frame and ROI"
            )
