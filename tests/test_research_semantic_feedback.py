"""Selection requires preserving the same anchored subjects, not just a count."""

import hashlib
import json

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from xscientist.research_git import ResearchGitError
from xscientist.research_semantic_feedback import summarize_semantic_failures
from xscientist.research_visual_semantics import (
    evaluate_visual_semantics,
    lock_visual_semantics,
)

Image = pytest.importorskip("PIL.Image")

LEFT = [0, 0, 3, 3]
RIGHT = [5, 0, 8, 3]
CUP = {"part": "private", "label": "coffee cup", "box": LEFT}


def _hit(box=LEFT, confidence=0.8):
    return dict(label="coffee cup", box=box, confidence=confidence)


def _trial(
    tmp_path,
    i=0,
    *,
    source=None,
    baseline=None,
    candidate=None,
    targets=None,
    threshold=0.5,
    detector="fixed",
    same_render=False,
):
    def detect(image):
        hits = (source, baseline, candidate)[image.getpixel((0, 0))[0]]
        return [_hit()] if hits is None else hits

    detect.detector_hash = digest(detector)
    spec = dict(targets=targets or [CUP], min_confidence=threshold, min_iou=0.4)
    images = {}
    for role, key in enumerate(("source", "baseline", "candidate")):
        path = tmp_path / f"{i}-{key}.png"
        color = 1 if same_render and key == "candidate" else role
        Image.new("RGB", (8, 4), (color, i, 5)).save(path)
        images[key] = str(path)
        spec[key + "_hash"] = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    plan = lock_visual_semantics(spec, detector=detect)
    report = evaluate_visual_semantics(
        plan, images, detector=detect, expected_protocol_hash=plan["protocol_hash"]
    )
    return spec["source_hash"], plan, report


def _aggregate(*trials, strict=True):
    reports = {source: report for source, _, report in trials}
    plans = {source: plan for source, plan, _ in trials} if strict else None
    return summarize_semantic_failures(reports, protocols=plans)


def test_identical_renders_retain_matches_without_recovery(tmp_path):
    result = _aggregate(_trial(tmp_path, same_render=True))
    assert result["eligible"] and result["retained"] == 1
    assert result["recoveries"] == result["regressions"] == 0
    assert result["mean_confidence_delta"] == result["mean_iou_delta"] == 0


@pytest.mark.parametrize("change", ["recovery", "confidence", "box", "swap"])
def test_identical_renders_require_the_same_evidence_per_target(tmp_path, change):
    both = [_hit(), _hit(RIGHT)]
    trial = _trial(
        tmp_path,
        same_render=True,
        source=both,
        baseline=both,
        targets=[CUP, dict(CUP, part="other", box=RIGHT)],
    )
    report = trial[2]
    first, second = report["rows"]
    if change == "confidence":
        second["baseline"]["confidence"] = 0.7
    elif change == "box":
        second["baseline"].update(box=[4, 0, 7, 3], iou=0.5, target_iou=0.5)
    else:
        second["baseline"] = {"status": "undetected"}
        report["baseline_matches"] = 1
        if change == "swap":
            first["candidate"] = {"status": "undetected"}
            report.update(candidate_matches=1, decision="needs_evidence")
    report.pop("report_hash")
    report["report_hash"] = digest(report)
    # A standalone report lacks image hashes. The locked plan exposes the tie.
    assert not _aggregate(trial, strict=False)["cohort_verified"]
    with pytest.raises(ResearchGitError):
        _aggregate(trial)


def test_recovery_does_not_cancel_loss_and_unanchored_is_excluded(tmp_path):
    cases = [
        _trial(tmp_path, candidate=[_hit([1, 0, 4, 3], 0.6)]),
        _trial(tmp_path, 1, baseline=[]),
        _trial(tmp_path, 2, candidate=[]),
        _trial(tmp_path, 3, source=[_hit(confidence=0.1)]),
    ]
    row = _aggregate(*cases)
    assert row == _aggregate(*reversed(cases))
    assert row["cohort_verified"] and not row["eligible"]
    assert row["sources"] == row["targets"] == 4
    assert row["anchored_sources"] == row["anchored"] == 3
    assert row["unanchored"] == row["regressed_sources"] == row["regressions"] == 1
    assert row["recoveries"] == row["uncertain_regressions"] == 1
    assert row["spatial_regressions"] == 0
    assert row["reasons"] == ["baseline_match_regression"]
    assert row["baseline_matches"] == row["candidate_matches"] == 2
    assert row["baseline_match_rate"] == row["candidate_match_rate"] == 2 / 3
    assert row["paired_matches"] == row["retained"] == row["paired_target_matches"] == 1
    assert row["retention_rate"] == 0.5
    assert row["mean_confidence_delta"] == pytest.approx(-0.2)
    assert row["mean_iou_delta"] == row["mean_target_iou_delta"] == -0.5
    assert row["status_counts"]["source"]["low_confidence"] == 1
    assert row["status_counts"]["candidate"]["undetected"] == 1
    assert any("confidence" in s for s in row["suggestions"])
    assert any("localization" in s for s in row["suggestions"])
    public = json.dumps(row)
    assert all(
        x not in public for x in ("private", "coffee cup", "sha256:", str(tmp_path))
    )
    assert not row["scientific_promotion_allowed"]


def test_evidence_gaps_and_no_baseline_denominator(tmp_path):
    gap = _trial(tmp_path, source=[])
    row = _aggregate(gap)
    assert not row["eligible"] and row["reasons"] == ["no_source_anchors"]
    assert (
        row["retention_rate"]
        is row["baseline_match_rate"]
        is row["candidate_match_rate"]
        is None
    )
    assert row["mean_confidence_delta"] is row["mean_iou_delta"] is None
    assert row["regressions"] == 0
    assert _aggregate(gap, _trial(tmp_path, 1))["eligible"]
    empty = _aggregate(_trial(tmp_path, 2, baseline=[], candidate=[]))
    assert not empty["eligible"] and empty["reasons"] == ["no_candidate_matches"]
    recovered = _aggregate(_trial(tmp_path, 3, baseline=[]), strict=False)
    assert recovered["eligible"] and recovered["recoveries"] == 1
    assert recovered["retention_rate"] is None and not recovered["cohort_verified"]


@pytest.mark.parametrize(
    "candidate,status",
    [
        ([_hit(RIGHT)], "spatial_mismatch"),
        ([_hit(), _hit()], "ambiguous"),
        ([_hit(confidence=0.3)], "low_confidence"),
    ],
)
def test_multi_target_retention_and_uncertainty(tmp_path, candidate, status):
    # Independent labels keep a valid observation on the same source.
    plate = dict(label="plate", box=RIGHT, confidence=0.9)
    targets = [CUP, dict(part="other", label="plate")]
    trial = _trial(
        tmp_path,
        source=[_hit(), plate],
        baseline=[_hit(), plate],
        candidate=[*candidate, plate],
        targets=targets,
    )
    row = _aggregate(trial)
    assert row["targets"] == 2 and row["sources"] == 1
    assert not row["eligible"] and row["regressions"] == 1
    assert row["status_counts"]["candidate"][status] == 1
    assert row["paired_matches"] == 1 and row["mean_target_iou_delta"] is None
    assert row["spatial_regressions"] == int(status == "spatial_mismatch")
    if status == "ambiguous":
        assert any("unique" in s for s in row["suggestions"])


def test_evaluator_ambiguous_duplicate_assignment_is_an_evidence_gap(tmp_path):
    row = _aggregate(_trial(tmp_path, targets=[CUP, dict(CUP, part="other")]))
    assert row["status_counts"]["source"]["ambiguous"] == 2
    assert row["unanchored"] == 2 and not row["eligible"]


@pytest.mark.parametrize(
    "bad",
    [
        "count",
        "decision",
        "label",
        "confidence",
        "iou",
        "box",
        "part",
        "duplicates",
        "unanchored",
        "status",
        "hash",
        "promotion",
        "protocol",
    ],
)
def test_even_rehashed_invalid_reports_do_not_count(tmp_path, bad):
    source, plan, report = _trial(tmp_path)
    row = report["rows"][0]
    hit = row["candidate"]
    if bad == "count":
        report["baseline_matches"] = True
    if bad == "decision":
        report["decision"] = "reject"
    if bad == "label":
        hit["label"] = "plate"
    if bad == "confidence":
        hit["confidence"] = 0.1
    if bad == "iou":
        hit["target_iou"] = 0.1
    if bad == "box":
        hit["box"] = RIGHT
    if bad == "part":
        row["part"] = "renamed"
    if bad == "duplicates":
        report["rows"].append(row)
    if bad == "unanchored":
        row["source"] = {"status": "undetected"}
    if bad == "status":
        hit["status"] = "present"
    if bad == "promotion":
        report["scientific_promotion_allowed"] = True
    if bad == "protocol":
        report["protocol_hash"] = digest("other")
    if bad == "hash":
        hit["confidence"] = 0.7
    else:
        report.pop("report_hash")
        report["report_hash"] = digest(report)
    with pytest.raises(ResearchGitError):
        _aggregate((source, plan, report))


def test_reject_duplicate_mixed_and_incomplete_cohorts(tmp_path):
    a = _trial(tmp_path)
    b = _trial(tmp_path, 1)
    with pytest.raises(ResearchGitError):
        summarize_semantic_failures({})
    with pytest.raises(ResearchGitError, match="duplicate"):
        summarize_semantic_failures({a[0]: a[2], b[0]: a[2]})
    with pytest.raises(ResearchGitError, match="incomplete"):
        summarize_semantic_failures({a[0]: a[2]}, protocols={a[0]: a[1], b[0]: b[1]})
    with pytest.raises(ResearchGitError):
        _aggregate((a[0], b[1], b[2]))
    with pytest.raises(ResearchGitError, match="mixed"):
        _aggregate(a, _trial(tmp_path, 2, threshold=0.6))
    with pytest.raises(ResearchGitError, match="mixed"):
        _aggregate(a, _trial(tmp_path, 3, detector="other"), strict=False)
