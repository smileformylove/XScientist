"""Automatically detected reference objects constrain two independent renders."""

import hashlib
import json

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from xscientist.research_git import ResearchGitError
from xscientist.research_visual_semantics import (
    evaluate_visual_semantics,
    lock_visual_semantics,
    ssdlite_detector,
)

Image = pytest.importorskip("PIL.Image")
LEFT = [0, 0, 3, 3]
RIGHT = [5, 0, 8, 3]


def _hit(label="coffee cup", confidence=0.8, box=LEFT):
    return dict(label=label, confidence=confidence, box=box)


def _fixture(tmp_path):
    spec = dict(
        targets=[dict(part="mug", label="coffee cup")], min_confidence=0.5, min_iou=0.4
    )
    images = {}
    for i, k in enumerate(("source", "baseline", "candidate")):
        path = tmp_path / (k + ".png")
        Image.new("RGB", (8, 4), (i, 2, 3)).save(path)
        images[k] = str(path)
        spec[k + "_hash"] = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    return spec, images


def _detector(*, source=None, baseline=None, candidate=None):
    def detect(image):
        return (
            [_hit()] if source is None else source,
            [] if baseline is None else baseline,
            [_hit()] if candidate is None else candidate,
        )[image.getpixel((0, 0))[0]]

    detect.detector_hash = digest("fixture")
    return detect


def _review(spec, images, detector):
    plan = lock_visual_semantics(spec, detector=detector)
    return evaluate_visual_semantics(
        plan, images, detector=detector, expected_protocol_hash=plan["protocol_hash"]
    )


def test_independent_recognition(tmp_path):
    spec, images = _fixture(tmp_path)
    report = _review(spec, images, _detector(candidate=[_hit(box=[1, 0, 4, 3])]))
    assert report["decision"] == "matched"
    assert report["rows"][0]["candidate"]["iou"] == 0.5
    assert "target_iou" not in report["rows"][0]["candidate"]
    assert report["candidate_matches"] == 1 and report["baseline_matches"] == 0
    assert report.pop("report_hash") == digest(report)
    assert str(tmp_path) not in json.dumps(report)


@pytest.mark.parametrize("target,source", [(LEFT, [1, 0, 4, 3]), ([1, 0, 4, 3], LEFT)])
def test_renders_must_match_both_target_and_source(tmp_path, target, source):
    spec, images = _fixture(tmp_path)
    spec["targets"][0]["box"] = target
    spec["min_iou"] = 0.5
    drift = [_hit(box=[2, 0, 5, 3])]
    detector = _detector(source=[_hit(box=source)], baseline=drift, candidate=drift)
    report = _review(spec, images, detector)
    row = report["rows"][0]
    assert row["source"]["target_iou"] == 0.5
    for role in ("baseline", "candidate"):
        assert row[role]["status"] == "spatial_mismatch"
        assert row[role]["target_iou"] == (0.2 if target == LEFT else 0.5)
        assert row[role]["iou"] == (0.2 if source == LEFT else 0.5)
    assert report["decision"] == "reject"
    assert report["candidate_matches"] == report["baseline_matches"] == 0


def test_filter_both_anchors_before_resolving_ambiguity(tmp_path):
    spec, images = _fixture(tmp_path)
    spec["targets"][0]["box"] = LEFT
    drift = _hit(box=[2, 0, 5, 3])
    detector = _detector(
        source=[_hit(box=[1, 0, 4, 3])],
        baseline=[drift, _hit(confidence=0.1)],
        candidate=[drift, _hit()],
    )
    report = _review(spec, images, detector)
    row = report["rows"][0]
    assert row["baseline"]["status"] == "low_confidence"
    assert row["candidate"]["target_iou"] == 1
    assert report["decision"] == "matched"


@pytest.mark.parametrize("source", [[], [_hit(confidence=0.4)], [_hit(box=RIGHT)]])
def test_unverified_source_cannot_anchor_either_render(tmp_path, source):
    spec, images = _fixture(tmp_path)
    spec["targets"][0]["box"] = LEFT
    report = _review(spec, images, _detector(source=source, baseline=[_hit()]))
    assert report["decision"] == "needs_evidence"
    for role in ("baseline", "candidate"):
        assert report["rows"][0][role]["status"] == "unanchored"


def test_dual_anchor_rule_requires_a_new_pin_for_boxed_plans(tmp_path):
    spec, images = _fixture(tmp_path)
    detector = _detector()
    original = lock_visual_semantics(spec, detector=detector)
    assert original["protocol_kind"] == "xscientist.visual-semantics-protocol.v1"
    spec["targets"][0]["box"] = LEFT
    boxed = lock_visual_semantics(spec, detector=detector)
    old = dict(boxed, protocol_kind=original["protocol_kind"])
    old.pop("protocol_hash")
    old["protocol_hash"] = digest(old)
    assert boxed["protocol_hash"] != old["protocol_hash"]
    with pytest.raises(ResearchGitError, match="protocol hash mismatch"):
        evaluate_visual_semantics(
            old, images, detector=detector, expected_protocol_hash=old["protocol_hash"]
        )


@pytest.mark.parametrize(
    "candidate,status",
    [
        ([], "undetected"),
        ([_hit(label="chair")], "undetected"),
        ([_hit(confidence=0.49)], "low_confidence"),
        ([_hit(), _hit()], "ambiguous"),
        ([_hit(box=RIGHT)], "spatial_mismatch"),
        ([_hit(box=RIGHT), _hit(confidence=0.1)], "low_confidence"),
    ],
)
def test_no_inference_from_missing_or_ambiguous_objects(tmp_path, candidate, status):
    report = _review(*_fixture(tmp_path), _detector(candidate=candidate))
    assert report["rows"][0]["candidate"]["status"] == status
    assert report["decision"] == (
        "reject" if status == "spatial_mismatch" else "needs_evidence"
    )


def test_multiple_objects_need_unique_anchors(tmp_path):
    spec, images = _fixture(tmp_path)
    detector = _detector(source=[_hit(), _hit(box=RIGHT)])
    assert (
        _review(spec, images, detector)["rows"][0]["candidate"]["status"]
        == "unanchored"
    )
    spec["targets"][0]["box"] = LEFT
    assert _review(spec, images, detector)["decision"] == "matched"
    spec["targets"].append(dict(part="other", label="coffee cup", box=LEFT))
    assert _review(spec, images, detector)["decision"] == "needs_evidence"
    spec["targets"][-1]["box"] = RIGHT
    both = [_hit(), _hit(box=RIGHT)]
    assert (
        _review(spec, images, _detector(source=both, candidate=both[::-1]))[
            "candidate_matches"
        ]
        == 2
    )


@pytest.mark.parametrize(
    "bad",
    [
        None,
        [True],
        [_hit(confidence=True)],
        [_hit(confidence=float("nan"))],
        [_hit(box=[0, 0, 9, 1])],
        [_hit(box=[0, 0, 0, 1])],
        [_hit(label="")],
        [dict(_hit(), present=True)],
    ],
)
def test_invalid_detections(tmp_path, bad):
    def detector(image):
        return bad

    detector.detector_hash = digest("fault")
    with pytest.raises(ResearchGitError):
        _review(*_fixture(tmp_path), detector)


@pytest.mark.parametrize(
    "change", ["protocol", "detector", "candidate", "pin", "presence"]
)
def test_wrong_file_pin_or_detector(tmp_path, change):
    spec, images = _fixture(tmp_path)
    d = _detector()
    p = lock_visual_semantics(spec, detector=d)
    pin = p["protocol_hash"]
    if change == "protocol":
        p["spec"]["min_iou"] = 0.1
        p["protocol_hash"] = digest(
            {k: v for k, v in p.items() if k != "protocol_hash"}
        )
    elif change == "detector":
        d.detector_hash = digest("other detector")
    elif change == "candidate":
        images["candidate"] = images["source"]
    elif change == "presence":
        images["present"] = True
    else:
        pin = digest("other")
    with pytest.raises(ResearchGitError):
        evaluate_visual_semantics(p, images, detector=d, expected_protocol_hash=pin)


def test_local_weight_pin_precedes_loading(tmp_path):
    path = tmp_path / "weights.pth"
    path.write_bytes(b"wrong model")
    for candidate in (path, "https://example.org/model", tmp_path / "missing"):
        with pytest.raises(ResearchGitError):
            ssdlite_detector(candidate)


def test_measured_review_requires_independent_detection(tmp_path):
    from xscientist.research_visual_review import lock_visual_review
    from xscientist.research_visual_semantics import measure_semantic_review

    spec, images = _fixture(tmp_path)
    # The candidate is closer than the baseline in this fixture.
    images["candidate"], images["baseline"] = images["baseline"], images["candidate"]
    spec["candidate_hash"], spec["baseline_hash"] = (
        spec["baseline_hash"],
        spec["candidate_hash"],
    )
    review = lock_visual_review(
        dict(
            source_hash=spec["source_hash"],
            baseline_hash=spec["baseline_hash"],
            candidate_hash=spec["candidate_hash"],
            required_parts=["mug"],
            min_part_mae=2,
            max_control_mae=1,
        )
    )
    rendered = tmp_path / "edit.png"
    edited = Image.new("RGB", (8, 4), (1, 2, 3))
    edited.paste((30, 30, 30), tuple(LEFT))
    edited.save(rendered)
    images.update(
        standalone=True,
        edits=[dict(part="mug", edit=str(rendered), part_box=LEFT, control_box=RIGHT)],
    )

    def detect(image):
        return [_hit()]

    detect.detector_hash = digest("always")

    def run(detector):
        plan = lock_visual_semantics(spec, detector=detector)
        return measure_semantic_review(
            plan,
            images,
            detector=detector,
            expected_protocol_hash=plan["protocol_hash"],
            review_protocol=review,
            expected_review_hash=review["protocol_hash"],
        )

    assert run(detect)["decision"] == "candidate_for_review"
    assert run(_detector())["decision"] == "needs_evidence"
    images["edits"][0]["present"] = True
    with pytest.raises(ResearchGitError):
        run(detect)
