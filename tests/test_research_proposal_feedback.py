"""Only aggregate, design-bound, paired observations may enter feedback."""

import json

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from xscientist.research_git import ResearchGitError
from xscientist.research_proposal_feedback import summarize_proposal_feedback
from xscientist.research_proposals import validate_research_proposal


def _design(history=(), *, baseline="fixed", direction="maximize"):
    shared = dict(parent="parent", baseline=baseline, metric="quality", stratum="busy")
    context = dict(
        **shared, direction=direction, min_gain=0.2, components={"rank": "x"}
    )
    spec = dict(
        **shared, hypothesis="private idea", changes={"rank": f"x+{len(history)+1}"}
    )
    return validate_research_proposal(spec, context=context, history=history)


def _row(proposal, source=0, **overrides):
    return {
        "proposal_hash": proposal["proposal_hash"],
        "source_hash": digest(source),
        "parent_score": 20.1,
        "candidate_score": 20.3,
        "baseline_score": 21,
        **overrides,
    }


def test_only_paired_aggregates_in_design_order_without_source_ids_or_prose():
    up = _design()
    missing = _design([up])
    down = _design([up, missing], direction="minimize")
    history = [up, missing, down]
    rows = [_row(down, candidate_score=19.95), _row(up), _row(up, 1)]
    report = summarize_proposal_feedback(history, rows)
    assert report == summarize_proposal_feedback(history, rows[::-1])
    assert len(report) == 2
    assert report[0] == {
        "proposal_hash": up["proposal_hash"],
        "scores_hash": digest(sorted(rows[1:], key=lambda r: r["source_hash"])),
        "sources": 2,
        "mean_gain_vs_parent": 0.2,
        "mean_gain_vs_baseline": -0.7,
        "met_threshold": True,
        "evidence_scope": "caller_supplied_pairs_only",
    }
    assert report[1]["proposal_hash"] == down["proposal_hash"]
    assert report[1]["mean_gain_vs_parent"] == 0.15
    assert report[1]["mean_gain_vs_baseline"] == 1.05
    assert report[1]["met_threshold"] is False
    assert all(row["source_hash"] not in json.dumps(report) for row in rows)
    assert "private idea" not in json.dumps(report)
    assert summarize_proposal_feedback(history) == []


def test_score_digest_tracks_pair_assignments_even_if_the_mean_is_unchanged():
    design = _design(baseline="parent")
    a = _row(design, baseline_score=20.1, candidate_score=20.0)
    b = _row(design, 1, baseline_score=20.1, candidate_score=20.6)
    (first,) = summarize_proposal_feedback([design], [a, b])
    a["candidate_score"], b["candidate_score"] = (
        b["candidate_score"],
        a["candidate_score"],
    )
    (second,) = summarize_proposal_feedback([design], [a, b])
    assert first["mean_gain_vs_parent"] == second["mean_gain_vs_baseline"] == 0.2
    assert first["met_threshold"] is second["met_threshold"] is True
    assert first["scores_hash"] != second["scores_hash"]


@pytest.mark.parametrize(
    "bad",
    [
        {"proposal_hash": digest("unknown")},
        {"proposal_hash": []},
        {"source_hash": "data"},
        {"source_hash": []},
        {"parent_score": True},
        {"candidate_score": float("nan")},
        {"baseline_score": float("-inf")},
        {"parent_score": 2**53},
        {"candidate_score": "20"},
        {"private_text": "no"},
    ],
)
def test_invalid_observations_are_rejected(bad):
    design = _design()
    with pytest.raises(ResearchGitError):
        summarize_proposal_feedback([design], [_row(design, **bad)])


def test_duplicate_or_ambiguous_pairs_and_unverified_history_fail_closed():
    design = _design()
    with pytest.raises(ResearchGitError, match="duplicate"):
        summarize_proposal_feedback(
            [design], [_row(design), _row(design, candidate_score=20)]
        )
    same = _design(baseline="parent")
    with pytest.raises(ResearchGitError, match="equal scores"):
        summarize_proposal_feedback([same], [_row(same)])
    with pytest.raises(ResearchGitError):
        summarize_proposal_feedback([design], None)
    design["prediction"]["threshold"] = 0
    with pytest.raises(ResearchGitError, match="history"):
        summarize_proposal_feedback([design])
