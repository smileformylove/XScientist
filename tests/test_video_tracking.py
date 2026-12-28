"""Track one visual feature group without confusing pan or cuts for motion."""

from hashlib import sha256
from unittest.mock import patch
import sys

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash
from xscientist.research_git import ResearchGitError
from xscientist.video_region import normalize_roi
from xscientist.video_tracking import track_video_target

BOX = {"x": 0.25, "y": 0.25, "width": 0.2, "height": 0.2666}


@pytest.fixture
def scene():
    pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    Image = pytest.importorskip("PIL.Image")
    rng = np.random.default_rng(42)
    background = rng.integers(0, 120, (120, 160, 3), dtype=np.uint8)
    patch_pixels = rng.integers(70, 256, (32, 32, 3), dtype=np.uint8)

    def sample(pan=0, displacement=0, *, occluded=False):
        pixels = np.roll(background, pan, axis=1)
        x = 40 + pan + displacement
        if not occluded:
            pixels[30:62, x : x + 32] = patch_pixels
        return Image.fromarray(pixels)

    return sample


def test_optional_dependency_is_lazy_and_fails_closed():
    with patch.dict(sys.modules, {"cv2": None}):
        with pytest.raises(ResearchGitError, match="video-tracking"):
            track_video_target([], [])


@pytest.mark.parametrize("roi", [None, BOX])
def test_camera_and_target_motion_are_separate_and_replayable(scene, roi):
    images = [scene(i * 2, i * 4) for i in range(6)]
    times = [0.0, 0.1, 0.31, 0.62, 0.83, 1.26]
    images[1].info["source"] = "must not leak"
    report = track_video_target(images, times, box=roi)
    assert report == track_video_target(images, times, box=roi)
    assert "must not leak" not in str(report)
    assert (
        canonical_content_hash({k: v for k, v in report.items() if k != "track_hash"})
        == report["track_hash"]
    )
    assert report["moving_pairs"] == report["tracked_pairs"] == 5
    assert not report["lost_count"] and not report["cut_count"]
    frames = report["frames"]
    assert frames[0]["status"] == "seed" and frames[0]["relative_motion"] is None
    for i, row in enumerate(frames):
        assert row["track_id"] == 1 and not row["break_before"]
        assert row["timestamp_seconds"] == times[i]
        assert row["pixel_hash"] == "sha256:" + sha256(images[i].tobytes()).hexdigest()
        assert normalize_roi(row["box"]) == row["box"]
        assert row["box"]["x"] == pytest.approx(
            frames[0]["box"]["x"] + 6 * i / 160, abs=0.01
        )
        if i:
            assert row["status"] == "tracked" and 0.5 <= row["confidence"] <= 1
            assert row["camera_motion"] == pytest.approx(2 / 200, abs=0.001)
            assert row["relative_motion"] == pytest.approx(4 / 200, abs=0.001)
    assert (
        track_video_target(images, [0, 0.1, 0.31, 0.62, 0.83, 1.27], box=roi)[
            "track_hash"
        ]
        != report["track_hash"]
    )


def test_global_translation_does_not_count_as_target_motion(scene):
    images = [scene(i * 4) for i in range(5)]
    auto = track_video_target(images, range(5))
    explicit = track_video_target(images, range(5), box=BOX)
    assert explicit["moving_pairs"] == auto["moving_pairs"] == 0
    assert explicit["tracked_pairs"] == 4
    for row in explicit["frames"][1:]:
        assert row["camera_motion"] == pytest.approx(0.02, abs=0.001)
        assert row["relative_motion"] < 0.001


def test_motion_onset_after_a_static_opening(scene):
    images = [scene()] * 3 + [scene(0, 4), scene(0, 8)]
    report = track_video_target(images, range(len(images)))
    assert [r["status"] for r in report["frames"]] == [
        "unavailable",
        "unavailable",
        "seed",
        "tracked",
        "tracked",
    ]
    assert report["frames"][2]["break_before"]
    assert report["moving_pairs"] == 2


def test_occlusion_never_joins_two_tracks(scene):
    images = [scene(), scene(0, 4), scene(occluded=True), scene(0, 8), scene(0, 12)]
    explicit = track_video_target(images, range(5), box=BOX)
    assert [r["status"] for r in explicit["frames"]] == [
        "seed",
        "tracked",
        "lost",
        "unavailable",
        "unavailable",
    ]
    assert explicit["lost_count"] == 1
    for row in explicit["frames"][2:]:
        assert row["confidence"] == 0.0 and row["box"] is None
        assert row["break_before"] and row["relative_motion"] is None
    auto = track_video_target(images, range(5))
    assert [r["track_id"] for r in auto["frames"]] == [1, 1, None, 2, 2]
    assert auto["frames"][3]["break_before"]


def test_cut_and_featureless_views_abstain(scene):
    from PIL import Image

    white = Image.new("RGB", (160, 120), "white")
    images = [scene(), scene(0, 4), white, white]
    t = track_video_target(images, range(4), box=BOX)
    assert t["cut_count"] == 1
    row = t["frames"][2]
    assert row["status"] == "cut" and row["break_before"]
    assert row["relative_motion"] is None and row["track_id"] is None
    blank = track_video_target([white, white], [0, 1])
    assert blank["tracked_pairs"] == 0 and blank["moving_pairs"] == 0
    assert all(r["relative_motion"] is None for r in blank["frames"])


def test_unknown_camera_is_not_stationary(scene):
    t = track_video_target(
        [scene(), scene()], [0, 1], box={"x": 0, "y": 0, "width": 1, "height": 1}
    )
    row = t["frames"][1]
    assert row["status"] == "tracked"
    assert row["relative_motion"] is None and row["camera_motion"] is None


def test_full_box_that_leaves_the_frame_is_not_clamped(scene):
    t = track_video_target(
        [scene(), scene(3)], [0, 1], box={"x": 0, "y": 0, "width": 1, "height": 1}
    )
    assert t["frames"][1]["status"] == "lost"
    assert t["frames"][1]["box"] is None


@pytest.mark.parametrize(
    "bad_times",
    [
        [0],
        [0, 0],
        [1, 0],
        [0, True],
        [-1, 1],
        [0, float("nan")],
        [0, float("inf")],
        [0, 2**53],
    ],
)
def test_reject_invalid_pts(scene, bad_times):
    with pytest.raises(ResearchGitError, match="timestamps"):
        track_video_target([scene(), scene()], bad_times)


def test_reject_bad_geometry_and_oversize_requests(scene):
    frame = scene()
    for wrong in [
        None,
        frame.convert("RGBA"),
        frame.resize((20, 20)),
        frame.resize((769, 120)),
        frame.resize((160, 100)),
    ]:
        with pytest.raises(ResearchGitError, match="RGB"):
            track_video_target([frame, wrong], [0, 1])
    for region in [
        {},
        {**BOX, "height": True},
        {**BOX, "x": 0.9},
        {**BOX, "width": 0.01},
    ]:
        with pytest.raises(ResearchGitError):
            track_video_target([frame, frame], [0, 1], box=region)
    with pytest.raises(ResearchGitError, match="timestamps"):
        track_video_target([frame] * 65, range(65))
