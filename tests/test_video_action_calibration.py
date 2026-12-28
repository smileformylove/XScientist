"""Negative groups, pinned reports, strict cutoff and leakage guards."""

from copy import deepcopy
import json
import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from xscientist.research_git import ResearchGitError
from xscientist.video_action_calibration import (
    SEARCH,
    calibrate_action_negatives,
    calibration_threshold,
    load_record,
)


def _example(i, kind, score, space="encoder"):
    report = dict(
        protocol_kind=SEARCH,
        policy=space,
        policy_hash=digest(space),
        calibration_hash=None,
        query_hash=digest(kind),
        candidate_score=score,
        source_content_hash=digest(i),
        frame_refs=[
            {"timestamp_seconds": j, "artifact_hash": digest([i, j])} for j in range(4)
        ],
    )
    pin = digest(report)
    return kind, {**report, "search_hash": pin}, pin


def _rows():
    return [
        _example(i, k, (i + 1) / 10 if k == "missing" else 0.01)
        for i in range(9)
        for k in ("missing", "reverse")
    ]


def test_source_vote_exclusive_threshold_and_pin(tmp_path):
    examples = _rows()
    p = calibrate_action_negatives(examples)
    assert p == calibrate_action_negatives(list(reversed(examples)))
    assert p["exclusive_threshold"] == 0.8 and p["sources_above_threshold"] == 1
    assert p["source_count"] == 9 and p["case_count"] == 18 and p["rank"] == 8
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(p))

    def check(profile, space="encoder", source=9):
        return calibration_threshold(
            profile, p["calibration_hash"], digest(space), digest(source)
        )

    assert check(load_record(path)) == 0.8
    for opts in ({"space": "other"}, {"source": 1}):
        with pytest.raises(ResearchGitError):
            check(p, **opts)
    for bad in (
        {"exclusive_threshold": 0},
        {"rank": 5},
        {"negatives": []},
        {"target_fpr": True},
    ):
        with pytest.raises(ResearchGitError):
            check({**p, **bad})
    with pytest.raises(ResearchGitError):
        calibration_threshold(p, None, digest("encoder"), digest(9))
    assert calibration_threshold(None, None, digest("encoder"), digest(9)) == 0


@pytest.mark.parametrize(
    "bad",
    [
        "hash",
        "overlap",
        "missing",
        "mixed",
        "duplicates",
        "many",
        "label",
        "low",
        "modified",
        "types",
    ],
)
def test_calibration_fails_closed(bad):
    rows = _rows()
    kw = {}
    if bad == "hash":
        rows[1] = ("reverse", rows[1][1], digest(0))
    if bad == "overlap":
        rows.append(("reverse", *rows[0][1:]))
    if bad == "missing":
        rows.pop()
    if bad == "mixed":
        rows[-1] = _example(8, "reverse", 0.1, "second")
    if bad == "duplicates":
        rows += deepcopy(rows)
    if bad == "many":
        rows *= 30
    if bad == "label":
        rows[-1] = ("positive", *rows[-1][1:])
    if bad == "low":
        kw["target_fpr"] = 0.01
    if bad == "modified":
        rows[-1][1]["candidate_score"] = 0
    if bad == "types":
        rows[-1] = _example(8, "reverse", True)
    with pytest.raises(ResearchGitError):
        calibrate_action_negatives(rows, **kw)


@pytest.mark.parametrize("raw", ['{"x":1,"x":0}', "[]", '{"score":NaN}'])
def test_invalid_record(tmp_path, raw):
    p = tmp_path / "bad"
    p.write_text(raw)
    with pytest.raises(ResearchGitError):
        load_record(p)
