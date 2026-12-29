"""Micro repairs affect only the requested interiors of automatic detections."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from xscientist.research_git import ResearchGitError
from xscientist.research_micro_repair import run_micro_repair

Image = pytest.importorskip("PIL.Image")
BOX = [3.8, 3.2, 20.2, 16.4]


def _pin(path):
    return "sha256:" + hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _trial(
    tmp_path, *, threshold=20, spill=False, overlap=False, lose=False, paint=200
):
    paths = {}
    for role, red in (("source", 210), ("baseline", 200), ("candidate", 10)):
        with Image.new("RGB", (24, 20), (10, 20, 30)) as image:
            image.paste((red, 20, 30), (4, 4, 20, 16))
            path = tmp_path / f"{role}.png"
            image.save(path)
            paths[role] = str(path)

    def detect(image):
        count = sum(image.getchannel("R").histogram()[101:])
        rows = []
        if count >= threshold:
            rows.append(dict(label="book", confidence=0.8, box=BOX))
            if overlap:
                rows.append(dict(label="cover", confidence=0.7, box=BOX))
        if not lose or count in (0, 192):
            rows.append(dict(label="cup", confidence=0.9, box=[1, 1, 3, 3]))
        return rows

    def repair(request):
        dest = tmp_path / str(request["attempt"])
        program = dest.with_suffix(".json")
        output = dest.with_suffix(".png")
        boxes = [row["box"] for row in request["targets"]]
        program.write_text(json.dumps(dict(boxes=boxes, red=paint, spill=spill)))
        edit = json.loads(program.read_text())
        with Image.open(paths["candidate"]) as canvas:
            for box in edit["boxes"]:
                canvas.paste((edit["red"], 20, 30), tuple(box))
            if edit["spill"]:
                # Still inside the automatic detection but outside the edit.
                y = next(
                    y
                    for y in range(4, 16)
                    if not any(x <= 4 < r and t <= y < b for x, t, r, b in boxes)
                )
                canvas.putpixel((4, y), (11, 20, 30))
            canvas.save(output)
        return dict(
            request_hash=request["request_hash"],
            artifact=str(program),
            artifact_hash=_pin(program),
            image=str(output),
            image_hash=_pin(output),
        )

    detect.detector_hash = digest("synthetic red-object detector")
    return dict(
        images=paths,
        expected_hashes={k: _pin(v) for k, v in paths.items()},
        detector=detect,
        repair=repair,
    )


def test_progressive_proposals_are_pinned_and_start_from_the_same_candidate(tmp_path):
    args = _trial(tmp_path)
    calls = []

    def host(request):
        calls.append(deepcopy(request))
        receipt = args["repair"](request)
        request["targets"].clear()
        request["policy"]["max_region_fraction"] = 1
        return receipt

    result = run_micro_repair(**dict(args, repair=host))
    assert result["accepted"] and result["selected_attempt"] == 2
    assert result["selected_hash"] == _pin(tmp_path / "2.png")
    assert result["metrics"]["changed_pixels"] == 24
    assert result["metrics"]["outside_pixels"] == 0
    assert result["recovered"] == 1 and result["lost"] == 0
    assert not result["scientific_promotion_allowed"]
    assert len(calls) == 2 and calls[0]["previous_report_hash"] is None
    first, second = result["attempts"]
    assert first["reasons"] == ["incomplete_recovery"]
    assert second["request"]["previous_report_hash"] == first["report_hash"]
    assert first["before"] == second["before"]
    for i, attempt in enumerate(result["attempts"]):
        req = attempt["request"]
        assert req == calls[i] and req["attempt"] == i + 1
        assert req["image_hashes"] == args["expected_hashes"]
        assert req["policy"]["max_outside_fraction"] == 0
        assert len(req["targets"]) == i + 1
        for t in req["targets"]:
            assert t["source_box"] == BOX and t["label"] == "book"
            x, y, r, b = t["box"]
            assert 4 <= x < r <= 20 and 4 <= y < b <= 16
            assert t["rgb_gain_sse"] > 0 and t["priority"] > 0
        for obj, key in [(req, "request_hash"), (attempt, "report_hash")]:
            assert obj[key] == digest({k: v for k, v in obj.items() if k != key})
    assert str(tmp_path) not in json.dumps(result)
    assert result.pop("report_hash") == digest(result)


def test_source_error_prioritizes_equal_change_tiles(tmp_path):
    args = _trial(tmp_path)
    p = args["images"]["source"]
    with Image.open(p) as im:
        im.paste((250, 20, 30), (16, 13, 20, 16))
        im.save(p)
    args["expected_hashes"]["source"] = _pin(p)
    r = run_micro_repair(**args, max_attempts=1)
    tile = r["request"]["targets"][0]
    assert tile["box"] == [16, 13, 20, 16]
    assert tile["rgb_gain_sse"] == 12 * (240**2 - 50**2)


def test_overlapping_targets_share_area_and_duplicate_proposals_are_skipped(tmp_path):
    args = _trial(tmp_path, overlap=True, threshold=12)
    result = run_micro_repair(**args, max_region_fraction=12 / 480)
    assert result["accepted"] and result["recovered"] == 2
    assert result["metrics"]["changed_pixels"] == 12
    assert len(result["request"]["targets"]) == 2
    args = _trial(tmp_path, threshold=100)
    r = run_micro_repair(**args, max_target_fraction=0.125)
    assert not r["accepted"] and len(r["attempts"]) == 2
    assert r["metrics"]["changed_pixels"] == 24
    assert r["selected_attempt"] == 0 and r["selected"] == "candidate"


@pytest.mark.parametrize(
    "setup,options,reason",
    [
        (dict(spill=True), {}, "outside_region"),
        (dict(lose=True), {}, "lost_match"),
        (dict(paint=0), dict(max_psnr_drop_db=0), "quality_loss"),
        ({}, dict(byte_budget=1), "byte_budget"),
    ],
)
def test_unsafe_or_failed_edits_preserve_the_original(tmp_path, setup, options, reason):
    args = _trial(tmp_path, threshold=1, **setup)
    r = run_micro_repair(**args, max_attempts=2, **options)
    assert (
        not r["accepted"] and r["selected_hash"] == args["expected_hashes"]["candidate"]
    )
    assert len(r["attempts"]) == 2
    assert all(reason in a["reasons"] for a in r["attempts"])


def test_replay_or_host_failure_cannot_replace_verified_evidence(tmp_path):
    args = _trial(tmp_path)
    first = []

    def host(request):
        if request["attempt"] == 1:
            first.append(args["repair"](request))
            return first[0]
        if request["attempt"] == 2:
            return first[0]
        if request["attempt"] == 3:
            raise RuntimeError("secret")
        return None

    result = run_micro_repair(**dict(args, repair=host))
    assert [a["reasons"] for a in result["attempts"]] == [
        ["incomplete_recovery"],
        ["invalid_receipt"],
        ["repair_failed"],
        ["skipped"],
    ]
    assert "secret" not in json.dumps(result)
    assert result["selected_attempt"] == 0
    assert result["selected_hash"] == args["expected_hashes"]["candidate"]


@pytest.mark.parametrize(
    "limits",
    [
        dict(max_attempts=True),
        dict(max_attempts=0),
        dict(max_attempts=5),
        dict(max_target_fraction=1),
        dict(max_target_fraction=-0.1),
        dict(max_region_fraction=0),
        dict(max_region_fraction=float("nan")),
        dict(byte_budget=True),
    ],
)
def test_validate_limits_before_dispatch(tmp_path, limits):
    with pytest.raises(ResearchGitError):
        run_micro_repair(**_trial(tmp_path), **limits)


def test_no_dispatch_and_pinned_identity(tmp_path):
    args = _trial(tmp_path)
    for opts, why in [
        (dict(max_region_fraction=0.001), "region_budget"),
        (dict(min_confidence=1), "no_source_anchors"),
        (dict(min_confidence=0.85), "no_repair_targets"),
    ]:
        r = run_micro_repair(
            **dict(args, repair=lambda _: pytest.fail("unexpected call")), **opts
        )
        assert not r["attempts"] and r["reasons"] == [why]
        assert r["request"]["targets"] == [] and r["selected_attempt"] == 0

    def swap(request):
        assert request["attempt"] == 1
        Path(args["images"]["candidate"]).write_bytes(b"changed")

    with pytest.raises(ResearchGitError):
        run_micro_repair(**dict(args, repair=swap))
    args = _trial(tmp_path)

    def change_detector(request):
        args["detector"].detector_hash = digest("other")

    with pytest.raises(ResearchGitError, match="detector changed"):
        run_micro_repair(**dict(args, repair=change_detector))


def test_no_annotations_and_no_geometry_for_subpixel_detection(tmp_path):
    args = _trial(tmp_path)
    with pytest.raises(ResearchGitError):
        run_micro_repair(**dict(args, images=dict(args["images"], boxes=[])))

    def tiny(image):
        if image.getpixel((5, 5))[0] > 20:
            return [dict(label="tiny", confidence=1, box=[5.1, 5.1, 5.9, 5.9])]
        return []

    tiny.detector_hash = digest("tiny")
    r = run_micro_repair(**dict(args, detector=tiny))
    assert not r["attempts"] and r["reasons"] == ["no_editable_tiles"]


def test_no_targets_does_not_skip_candidate_revalidation(tmp_path):
    args = _trial(tmp_path, threshold=0)

    def replace(image):
        if image.getpixel((5, 5))[0] == 10:
            Path(args["images"]["candidate"]).write_bytes(b"replacement")
        return args["detector"](image)

    replace.detector_hash = args["detector"].detector_hash
    with pytest.raises(ResearchGitError, match="hash mismatch"):
        run_micro_repair(**dict(args, detector=replace))


@pytest.mark.parametrize("filename", ["1.json", "1.png"])
def test_replaced_output_never_wins_or_pollutes_next_attempt(tmp_path, filename):
    args = _trial(tmp_path, threshold=5)
    output = tmp_path / filename

    def replace(image):
        if output.exists():
            output.write_bytes(b"replacement")
        return args["detector"](image)

    replace.detector_hash = args["detector"].detector_hash
    report = run_micro_repair(**dict(args, detector=replace), max_attempts=2)
    assert report["accepted"] and report["selected_attempt"] == 2
    first, second = report["attempts"]
    assert not first["accepted"] and first["selected"] == "candidate"
    assert not {"artifact_hash", "repair_hash"}.intersection(first)
    assert first["after"] is None and first["metrics"] == {}
    assert second["request"]["previous_report_hash"] == first["report_hash"]
    assert report["selected_hash"] == _pin(tmp_path / "2.png")
    assert report["artifact_hash"] == _pin(tmp_path / "2.json")
