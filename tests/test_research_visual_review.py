"""Regression tests for blinded part and pixel checks on scene reconstructions."""

from copy import deepcopy

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from xscientist.research_git import ResearchGitError
from xscientist.research_visual_review import (
    evaluate_visual_review,
    lock_visual_review,
)


def _scene():
    hashes = {
        "source_hash": digest("photo"),
        "baseline_hash": digest("baseline"),
        "candidate_hash": digest("candidate"),
    }
    spec = dict(
        **hashes, required_parts=["spoon", "cup"], min_part_mae=10, max_control_mae=2
    )
    observations = dict(
        **hashes,
        baseline_psnr_db=11.98,
        candidate_psnr_db=15.99,
        standalone=True,
        parts=[
            dict(
                part=name,
                present=True,
                edit_hash=digest(name),
                part_mae=10,
                control_mae=2,
            )
            for name in spec["required_parts"]
        ],
    )
    return spec, observations


def _review(spec, observations):
    protocol = lock_visual_review(spec)
    return evaluate_visual_review(
        protocol, observations, expected_protocol_hash=protocol["protocol_hash"]
    )


def test_visual_review_binds_measurements_and_is_independent_of_input_order():
    spec, obs = _scene()
    report = _review(spec, obs)
    assert report["decision"] == "candidate_for_review"
    assert report["semantic_pass"] and not report["pixel_semantic_conflict"]
    assert report["psnr_delta_db"] == pytest.approx(4.01)
    spec["required_parts"].reverse()
    obs["parts"].reverse()
    assert _review(spec, obs) == report
    obs["parts"][0]["part_mae"] = 12
    assert _review(spec, obs)["report_hash"] != report["report_hash"]
    assert report["report_hash"] == digest(
        {k: v for k, v in report.items() if k != "report_hash"}
    )


def test_removing_the_spoon_increases_psnr_but_cannot_win():
    spec, obs = _scene()
    obs.update(baseline_psnr_db=15.99, candidate_psnr_db=16.11)
    obs["parts"] = [dict(part="spoon", present=False)]
    report = _review(spec, obs)
    assert report["decision"] == "reject"
    assert report["pixel_semantic_conflict"] and not report["semantic_pass"]
    assert report["reasons"] == ["absent_part:spoon", "unverified_part:cup"]


def test_no_claim_from_incomplete_or_nonlocal_interventions():
    spec, obs = _scene()
    obs["standalone"] = None
    obs["parts"] = [dict(part="spoon", present=True)]
    report = _review(spec, obs)
    assert report["decision"] == "needs_evidence"
    assert not report["semantic_pass"] and not report["pixel_semantic_conflict"]
    assert set(report["reasons"]) == {
        "standalone_unverified",
        "unverified_edit:spoon",
        "unverified_part:cup",
    }
    spec, obs = _scene()
    obs["parts"][0].update(part_mae=9, control_mae=3)
    report = _review(spec, obs)
    assert report["decision"] == "reject"
    assert report["reasons"] == ["insufficient_response:spoon", "control_leakage:spoon"]


def test_standalone_requirement_and_no_credit_for_a_psnr_tie():
    spec, obs = _scene()
    obs["standalone"] = False
    report = _review(spec, obs)
    assert report["decision"] == "reject"
    assert report["reasons"] == ["not_standalone"]
    obs.update(standalone=True, candidate_psnr_db=obs["baseline_psnr_db"])
    report = _review(spec, obs)
    assert report["semantic_pass"] and report["decision"] == "retain_baseline"


@pytest.mark.parametrize(
    "change",
    [
        {"required_parts": []},
        {"required_parts": ["cup", "cup"]},
        {"required_parts": [False]},
        {"min_part_mae": False},
        {"min_part_mae": 256},
        {"min_part_mae": 2},
        {"max_control_mae": -1},
        {"source_hash": digest("candidate")},
        {"baseline_hash": "bad"},
        {"decision": "pass"},
    ],
)
def test_invalid_visual_spec(change):
    spec, _ = _scene()
    with pytest.raises(ResearchGitError):
        lock_visual_review({**spec, **change})


def test_repinning_weaker_requirements_fails_and_inputs_are_detached():
    spec, obs = _scene()
    locked = lock_visual_review(spec)
    pin = locked["protocol_hash"]
    spec["required_parts"].pop()
    assert len(locked["spec"]["required_parts"]) == 2
    weakened = lock_visual_review(spec)
    tampered = deepcopy(locked)
    tampered["spec"]["min_part_mae"] = 3
    for protocol in (weakened, tampered):
        with pytest.raises(ResearchGitError, match="protocol hash"):
            evaluate_visual_review(protocol, obs, expected_protocol_hash=pin)


@pytest.mark.parametrize(
    "change",
    [
        {"source_hash": digest("other")},
        {"candidate_hash": digest("other")},
        {"baseline_hash": digest("other")},
        {"standalone": 1},
        {"candidate_psnr_db": float("nan")},
        {"baseline_psnr_db": float("inf")},
        {"baseline_psnr_db": -1.0},
        {"parts": None},
        {"semantic_pass": True},
    ],
)
def test_mismatched_visual_observations(change):
    spec, obs = _scene()
    with pytest.raises(ResearchGitError):
        _review(spec, {**obs, **change})


@pytest.mark.parametrize(
    "change",
    [
        {"part": "cup"},
        {"part": "other"},
        {"present": False},
        {"present": 1},
        {"edit_hash": digest("candidate")},
        {"edit_hash": digest("cup")},
        {"part_mae": float("nan")},
        {"control_mae": -1},
        {"control_mae": True},
    ],
)
def test_reject_contradictory_or_reused_edit_evidence(change):
    spec, obs = _scene()
    obs["parts"][0].update(change)
    with pytest.raises(ResearchGitError):
        _review(spec, obs)
