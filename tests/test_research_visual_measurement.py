"""Recompute evidence from local fixture bytes, independently of claimed scores."""

import hashlib
import math
import struct
import zlib
from pathlib import Path

import pytest

from xscientist import research_visual_measurement as measurement
from xscientist.research_git import ResearchGitError
from xscientist.research_visual_review import evaluate_visual_review, lock_visual_review

Image = pytest.importorskip("PIL.Image")


def _hash(path):
    return "sha256:" + hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _case(tmp_path):
    images = {}
    spec = {
        "required_parts": ["spoon"],
        "min_part_mae": 10,
        "max_control_mae": 1,
        "regions": {"spoon": {"part_box": [0, 0, 2, 1], "control_box": [2, 0, 4, 1]}},
    }
    for name, value, ext in (
        ("source", 100, "jpg"),
        ("baseline", 60, "png"),
        ("candidate", 80, "png"),
    ):
        path = tmp_path / f"{name}.{ext}"
        Image.new("RGB", (4, 1), (value,) * 3).save(path)
        spec[name + "_hash"] = _hash(path)
        images[name] = str(path)
    path = tmp_path / "edit.png"
    Image.frombytes(
        "RGB", (4, 1), bytes([80, 110, 110, 80, 80, 80, 80, 80, 80, 82, 82, 82])
    ).save(path)
    row = dict(part="spoon", present=True, edit=str(path), **spec["regions"]["spoon"])
    images.update(standalone=True, parts=[row])
    return spec, images


def _measure(spec, images):
    protocol = lock_visual_review(spec)
    return measurement.measure_visual_review(
        protocol, images, expected_protocol_hash=protocol["protocol_hash"]
    )


def test_compute_pooled_channel_psnr_and_equal_area_mae(tmp_path):
    spec, images = _case(tmp_path)
    report = _measure(spec, images)
    assert report["decision"] == "candidate_for_review"
    assert report["psnr_delta_db"] == pytest.approx(20 * math.log10(2))
    observations = report["observations"]
    assert observations["candidate_psnr_db"] == pytest.approx(20 * math.log10(255 / 20))
    part = observations["parts"][0]
    assert part["part_mae"] == 10 and part["control_mae"] == 1
    assert part["edit_hash"] == _hash(images["parts"][0]["edit"])
    assert str(tmp_path) not in str(report)
    protocol = lock_visual_review(spec)
    assert report == evaluate_visual_review(
        protocol, observations, expected_protocol_hash=protocol["protocol_hash"]
    )


def test_receipt_cannot_move_or_omit_pinned_regions(tmp_path):
    spec, images = _case(tmp_path)
    protocol = lock_visual_review(spec)
    observations = _measure(spec, images)["observations"]
    row = observations["parts"][0]
    row["part_box"], row["control_box"] = row["control_box"], row["part_box"]
    with pytest.raises(ResearchGitError, match="region mismatch"):
        evaluate_visual_review(
            protocol, observations, expected_protocol_hash=protocol["protocol_hash"]
        )
    del row["part_box"], row["control_box"]
    with pytest.raises(ResearchGitError):
        evaluate_visual_review(
            protocol, observations, expected_protocol_hash=protocol["protocol_hash"]
        )


def test_unpinned_regions_are_recorded_and_leakage_detected(tmp_path):
    spec, images = _case(tmp_path)
    del spec["regions"]
    first = _measure(spec, images)
    row = images["parts"][0]
    row["part_box"], row["control_box"] = row["control_box"], row["part_box"]
    second = _measure(spec, images)
    assert first["protocol_hash"] == second["protocol_hash"]
    assert first["report_hash"] != second["report_hash"]
    assert second["decision"] == "reject"
    assert "control_leakage:spoon" in second["reasons"]


def test_missing_or_absent_part_never_passes_with_better_pixels(tmp_path):
    spec, images = _case(tmp_path)
    images["parts"] = []
    assert _measure(spec, images)["decision"] == "needs_evidence"
    images["parts"] = [dict(part="spoon", present=False)]
    report = _measure(spec, images)
    assert report["decision"] == "reject" and report["pixel_semantic_conflict"]


@pytest.mark.parametrize(
    "box",
    [
        [1, 0, 3, 1],
        [2, 0, 3, 1],
        [3, 0, 5, 1],
        [2, 0, 4, True],
        [4, 0, 4, 1],
        [-2, 0, 0, 1],
    ],
)
def test_overlapping_unequal_or_invalid_boxes(tmp_path, box):
    spec, images = _case(tmp_path)
    images["parts"][0]["control_box"] = box
    spec["regions"]["spoon"]["control_box"] = box
    with pytest.raises(ResearchGitError):
        _measure(spec, images)


@pytest.mark.parametrize("name", ["source", "baseline", "candidate"])
def test_asset_bytes_must_match_pinned_identity(tmp_path, name):
    spec, images = _case(tmp_path)
    images[name] = images["parts"][0]["edit"]
    with pytest.raises(ResearchGitError, match="image hash"):
        _measure(spec, images)


def test_even_pinned_source_requires_path_not_file_uri(tmp_path):
    spec, images = _case(tmp_path)
    images["source"] = Path(images["source"]).as_uri()
    with pytest.raises(ResearchGitError, match="local visual image"):
        _measure(spec, images)


@pytest.mark.parametrize("key", ["https://example.invalid/unsafe.png", "", None])
def test_local_paths_only(tmp_path, key):
    spec, images = _case(tmp_path)
    images["source"] = key
    with pytest.raises(ResearchGitError, match="local visual image"):
        _measure(spec, images)


def test_check_pins_before_reading_and_refuse_symlinks_and_oversize(
    tmp_path, monkeypatch
):
    spec, images = _case(tmp_path)
    link = tmp_path / "linked.jpg"
    link.symlink_to(images["source"])
    images["source"] = str(link)
    with pytest.raises(ResearchGitError, match="protocol hash"):
        measurement.measure_visual_review(
            lock_visual_review(spec), images, expected_protocol_hash=spec["source_hash"]
        )
    with pytest.raises(ResearchGitError, match="bounded local"):
        _measure(spec, images)
    images["source"] = str(tmp_path / "source.jpg")
    monkeypatch.setattr(measurement, "_MAX_BYTES", 1)
    with pytest.raises(ResearchGitError, match="bounded local"):
        _measure(spec, images)


def _png16():
    # Pillow would otherwise expose this 16-bit-per-channel image as RGB.
    def chunk(tag, data):
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data))
        )

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 4, 1, 16, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(bytes(25)))
        + chunk(b"IEND", b"")
    )


@pytest.mark.parametrize(
    "kind",
    ["L", "RGBA", "RGB16", "transparency", "animated", "size", "GIF", "truncated"],
)
def test_reject_incompatible_images(tmp_path, kind):
    spec, images = _case(tmp_path)
    path = Path(images["parts"][0]["edit"])
    if kind == "RGB16":
        path.write_bytes(_png16())
    elif kind == "transparency":
        Image.new("RGB", (4, 1)).save(path, transparency=(0, 0, 0))
    elif kind == "animated":
        Image.new("RGB", (4, 1)).save(
            path, save_all=True, append_images=[Image.new("RGB", (4, 1), "white")]
        )
    elif kind == "size":
        Image.new("RGB", (2, 2)).save(path)
    elif kind == "GIF":
        Image.new("RGB", (4, 1)).save(path, format="GIF")
    elif kind == "truncated":
        path.write_bytes(path.read_bytes()[:36])
    else:
        Image.new(kind, (4, 1)).save(path)
    with pytest.raises(ResearchGitError, match="RGB8"):
        _measure(spec, images)


def test_reject_undefined_numeric_score_and_excess_pixels(tmp_path, monkeypatch):
    spec, images = _case(tmp_path)
    Image.new("RGB", (4, 1), (100, 100, 100)).save(images["candidate"])
    spec["candidate_hash"] = _hash(images["candidate"])
    with pytest.raises(ResearchGitError, match="finite PSNR"):
        _measure(spec, images)
    monkeypatch.setattr(measurement, "_MAX_PIXELS", 3)
    with pytest.raises(ResearchGitError, match="bounded RGB8"):
        _measure(spec, images)
