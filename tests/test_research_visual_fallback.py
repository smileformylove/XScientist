"""A deployment decision uses reconstruction and automatic anchors only."""

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from tests.test_research_local_repair import _fixture, _hash
from xscientist.research_git import ResearchGitError
from xscientist.research_visual_fallback import (
    evaluate_visual_fallback,
    lock_visual_fallback,
)

Image = pytest.importorskip("PIL.Image")


def _lock(args, **options):
    pins = args["expected_hashes"]
    return lock_visual_fallback(
        source_hash=pins["source"],
        baseline_hash=pins["baseline"],
        detector=args["detector"],
        **options,
    )


def _run(args, plan=None, pin=None):
    plan = plan or _lock(args)
    result = evaluate_visual_fallback(
        plan,
        args["images"],
        detector=args["detector"],
        expected_protocol_hash=pin or plan["protocol_hash"],
        candidate_hash=args["expected_hashes"]["candidate"],
    )
    assert result["selected_hash"] == args["expected_hashes"][result["selected"]]
    assert not result["scientific_promotion_allowed"]
    assert result["report_hash"] == digest(
        {k: v for k, v in result.items() if k != "report_hash"}
    )
    return result


@pytest.mark.parametrize(
    "value,selected,reason",
    [
        (202, "candidate", None),
        (200, "baseline", "insufficient_gain"),
        (190, "baseline", "insufficient_gain"),
        (205, "baseline", "lost_match"),
    ],
)
def test_deployment_tradeoff(tmp_path, value, selected, reason):
    args = _fixture(tmp_path, candidate=value)
    r = _run(args)
    assert r["selected"] == selected
    if reason:
        assert reason in r["reasons"]
    if value == 205:
        assert r["gain_db"] > 0 and len(r["lost"]) == 1
    if value == 202:
        assert (
            _run(args, _lock(args, min_gain_db=r["gain_db"]))["selected"] == "baseline"
        )


@pytest.mark.parametrize("count", [0, 33])
def test_absent_and_excessive_anchors_are_distinct(tmp_path, count):
    args = _fixture(tmp_path, candidate=202)

    def detect(_):
        return [
            dict(label="cat", box=[1, 1, 3, 4], confidence=0.7) for _ in range(count)
        ]

    detect.detector_hash = digest("test")
    args["detector"] = detect
    r = _run(args)
    assert r["pixel_only"] == (count == 0)
    assert r["selected"] == ("baseline" if count else "candidate")
    assert r["semantics"] is None


def test_reencoded_copy_is_rejected(tmp_path):
    args = _fixture(tmp_path)
    paths = args["images"]
    with Image.open(paths["source"]) as im:
        im.save(paths["candidate"], compress_level=0)
    args["expected_hashes"]["candidate"] = _hash(paths["candidate"])
    assert _run(args)["reasons"] == ["source_copy"]


@pytest.mark.parametrize("role", ["source", "baseline", "candidate"])
def test_replaced_images_fail_closed(tmp_path, role):
    args = _fixture(tmp_path)
    args["expected_hashes"][role] = digest("wrong")
    with pytest.raises(ResearchGitError):
        _run(args)


def test_tampered_policy_and_detector(tmp_path):
    args = _fixture(tmp_path)
    p = _lock(args)
    with pytest.raises(ResearchGitError):
        _run(args, p, digest(3))
    p["spec"]["min_iou"] = 0.4
    with pytest.raises(ResearchGitError):
        _run(args, p)

    def detect(image):
        detect.detector_hash = digest("mutated")
        return []

    detect.detector_hash = digest("initial")
    args["detector"] = detect
    with pytest.raises(ResearchGitError, match="detector changed"):
        _run(args)


def test_callback_replacing_incumbent_aborts(tmp_path):
    args = _fixture(tmp_path)

    def detect(image):
        image.save(args["images"]["baseline"])
        return []

    detect.detector_hash = digest("detector")
    args["detector"] = detect
    with pytest.raises(ResearchGitError, match="hash mismatch"):
        _run(args)


@pytest.mark.parametrize(
    "options",
    [
        dict(min_gain_db=True),
        dict(min_gain_db=-1),
        dict(min_gain_db=float("nan")),
        dict(min_confidence=0),
        dict(min_iou=2),
    ],
)
def test_invalid_policy(tmp_path, options):
    with pytest.raises(ResearchGitError):
        _lock(_fixture(tmp_path), **options)


def test_exact_ten_db_margin_does_not_promote_a_tie(tmp_path):
    args = _fixture(tmp_path)
    for role, color in {
        "source": (0, 0, 0),
        "baseline": (9, 3, 0),
        "candidate": (3, 0, 0),
    }.items():
        path = args["images"][role]
        Image.new("RGB", (1, 1), color).save(path)
        args["expected_hashes"][role] = _hash(path)

    def empty(_):
        return []

    empty.detector_hash = digest("empty")
    args["detector"] = empty
    result = _run(args, _lock(args, min_gain_db=10))
    assert result["gain_db"] == 10
    assert result["reasons"] == ["insufficient_gain"]
    assert _run(args, _lock(args, min_gain_db=9.999))["selected"] == "candidate"


def test_reencoded_baseline_copy_is_invalid(tmp_path):
    args = _fixture(tmp_path)
    paths = args["images"]
    with Image.open(paths["source"]) as im:
        im.save(paths["baseline"], compress_level=0)
    args["expected_hashes"]["baseline"] = _hash(paths["baseline"])
    with pytest.raises(ResearchGitError, match="baseline"):
        _run(args)
