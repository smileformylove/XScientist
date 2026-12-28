"""Region geometry, deterministic encoding and parent-bound verification."""

from __future__ import annotations

import io
import sys

import pytest

from xscientist.research_git import ResearchGitError
from xscientist.video_region import crop_frame, normalize_roi, verify_crop

_FULL = {"x": 0, "y": 0, "width": 1, "height": 1}


def test_normalize_roi_requires_no_image_dependencies(monkeypatch):
    monkeypatch.setitem(sys.modules, "PIL", None)
    result = normalize_roi({"height": 1, "x": 0.9, "y": -0.0, "width": 0.1})
    assert result == {"x": 0.9, "y": 0, "width": 0.1, "height": 1}
    assert all(type(value) is float for value in result.values())


@pytest.mark.parametrize(
    "value",
    [
        None,
        [0, 0, 1, 1],
        {"x": 0, "y": 0, "width": 1},
        {**_FULL, "extra": 0},
        {**_FULL, "width": True},
        {**_FULL, "x": "0"},
        {**_FULL, "height": 0},
        {**_FULL, "width": 0},
        {**_FULL, "x": -0.01},
        {**_FULL, "height": float("inf")},
        {**_FULL, "y": float("nan")},
        {**_FULL, "y": 0.1},
        {**_FULL, "x": 1, "width": 1e-20},
        {**_FULL, "width": 10**400},
    ],
)
def test_invalid_roi_rejected_before_decoding(value):
    with pytest.raises(ResearchGitError, match="ROI"):
        normalize_roi(value)
    with pytest.raises(ResearchGitError, match="ROI"):
        crop_frame(b"", value)


def _png(image, **options):
    with io.BytesIO() as buffer:
        image.save(buffer, format="PNG", **options)
        return buffer.getvalue()


@pytest.fixture
def grid():
    Image = pytest.importorskip("PIL.Image")
    image = Image.new("RGB", (10, 8))
    image.putdata([(x * 20, y * 30, 23) for y in range(8) for x in range(10)])
    return image


@pytest.mark.parametrize(
    ("roi", "box"),
    [
        (_FULL, (0, 0, 10, 8)),
        ({"x": 0.1, "y": 0.25, "width": 0.2, "height": 0.25}, (1, 2, 3, 4)),
        ({"x": 0.15, "y": 0.2, "width": 0.28, "height": 0.2}, (1, 1, 5, 4)),
        ({"x": 0.99, "y": 0.99, "width": 0.01, "height": 0.01}, (9, 7, 10, 8)),
    ],
)
def test_crop_rounds_outwards_without_rescaling_and_strips_metadata(grid, roi, box):
    from PIL import Image, PngImagePlugin

    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("comment", "private-metadata-canary")
    parent = _png(grid.convert("RGBA"), pnginfo=metadata, dpi=(72, 72))
    result = crop_frame(parent, roi)
    assert result == crop_frame(_png(grid), normalize_roi(roi))
    assert b"private-metadata-canary" not in result
    with Image.open(io.BytesIO(result)) as actual:
        expected = grid.crop(box)
        assert actual.mode == "RGB"
        assert actual.size == expected.size
        assert actual.tobytes() == expected.tobytes()
        assert not actual.info
    assert verify_crop(parent, roi, result) is None


def test_verify_accepts_other_encoding_but_rejects_wrong_pixels_shape_and_alpha(grid):
    parent = _png(grid)
    reencoded = _png(grid, compress_level=0)
    assert reencoded != crop_frame(parent, _FULL)
    verify_crop(parent, _FULL, reencoded)
    changed = grid.copy()
    changed.putpixel((9, 7), (0, 0, 0))
    for invalid in (
        _png(changed),
        _png(grid.resize((8, 10))),
        _png(grid.convert("RGBA")),
    ):
        with pytest.raises(ResearchGitError):
            verify_crop(parent, _FULL, invalid)


def test_invalid_images_are_rejected_in_both_directions(grid):
    from PIL import Image

    parent = _png(grid)
    for invalid in (
        b"/private/file-canary.png",
        parent[:48],
        parent + b"\0" * (4 * 1024**2),
        _png(Image.new("RGB", (769, 1))),
        _png(grid, save_all=True, append_images=[Image.new("RGB", grid.size)]),
    ):
        with pytest.raises(ResearchGitError) as issue:
            crop_frame(invalid, _FULL)
        assert "canary" not in str(issue.value)
        with pytest.raises(ResearchGitError):
            verify_crop(parent, _FULL, invalid)


def test_missing_pillow_reports_an_actionable_error(grid, monkeypatch):
    parent = _png(grid)
    monkeypatch.setitem(sys.modules, "PIL", None)
    with pytest.raises(ResearchGitError, match="Pillow"):
        crop_frame(parent, _FULL)
