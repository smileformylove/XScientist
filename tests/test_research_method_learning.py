"""Decision replay, leakage, exploration and recovery on distinct sources."""

from copy import deepcopy
import json

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from xscientist.research_git import ResearchGitError
from xscientist.research_method_learning import rank_research_methods


def _outcome(i, method="scaled", gain=0.2, **changes):
    return {
        "method": method,
        "domain": "table",
        "source_hash": digest(i),
        "gain": gain,
        "replication_gain": gain,
        "quality": 1,
        "evidence_id": "rso-" + digest([method, i])[7:23],
        **changes,
    }


def _rank(*history, methods=("raw", "scaled"), domain="table", source=100):
    return rank_research_methods(
        list(methods), list(history), domain=domain, source_hash=digest(source)
    )


def test_cold_start_probe_then_repeat_and_replay():
    methods = ["raw", "scaled", "tree"]
    assert _rank(methods=methods)["order"] == methods
    assert _rank()["reason"] == "cold_start"
    history = [_outcome(1, "raw")]
    probe = _rank(*history, methods=methods)
    assert probe["reason"] == "explore" and probe["selected"] == "scaled"
    history.append(_outcome(2, gain=0.3))
    assert _rank(*history, methods=methods)["selected"] == "tree"
    history.append(_outcome(3, "tree", gain=0))
    assert _rank(*history, methods=methods)["reason"] == "provisional"
    history.append(_outcome(4, gain=0.15))
    before = deepcopy(history)
    report = _rank(*history, methods=methods)
    assert history == before
    assert report["reason"] == "replicated_gain"
    assert report["selected"] == report["order"][0] == "scaled"
    assert report["order"] == [r["method"] for r in report["rows"]]
    assert _rank(*json.loads(json.dumps(history)), methods=methods) == report
    assert (
        digest({k: v for k, v in report.items() if k != "decision_hash"})
        == report["decision_hash"]
    )
    other = _rank(*history, methods=methods, source=101)
    assert other["policy_hash"] == report["policy_hash"]
    assert other["decision_hash"] != report["decision_hash"]
    assert (
        _rank(*history, methods=methods[::-1])["policy_hash"] != report["policy_hash"]
    )
    assert _rank(*history[:-1], methods=methods)["policy_hash"] != report["policy_hash"]


def test_aliases_outside_catalog_and_query_are_not_new_votes():
    row = _outcome(1)
    replay = _rank(
        row,
        dict(row, evidence_id="rso-" + "a" * 16),
        row,
        {"source_hash": digest(100), "label": object()},
        _outcome(1, method="unlisted"),
    )
    original = _rank(row)
    assert replay["policy_hash"] == original["policy_hash"]
    assert replay["rows"] == original["rows"]
    assert replay["selected"] == "raw"
    assert replay["skipped"] == dict(current_source=1, outside_catalog=1, duplicate=2)
    assert _rank(row, source=1)["policy_hash"] == _rank()["policy_hash"]


def test_cross_domain_transfer_is_bounded_and_regressions_override():
    transferred = [_outcome(i, domain="image", gain=1) for i in range(20)]
    report = _rank(*transferred)
    assert report["selected"] == "scaled" and report["reason"] == "transferred_gain"
    assert report["rows"][0]["transfer_sources"] == 6
    assert report["rows"][0]["score"] == pytest.approx(0.25 / 2.25)
    losses = [_outcome(20, gain=-0.01), _outcome(21, gain=-0.01)]
    checked = _rank(*transferred, *losses)
    assert checked["selected"] == "raw" and checked["rows"][1]["demoted"]
    assert _rank(*transferred, *losses, domain="image")["selected"] == "scaled"


def test_failed_replication_and_quality_are_applied_before_preference():
    def pair(**changes):
        return [_outcome(i, **changes) for i in (1, 2)]

    mixed = _rank(*pair(gain=0.8, replication_gain=-0.1))
    assert mixed["selected"] == "raw"
    assert mixed["rows"][1]["score"] == -0.05
    assert mixed["rows"][1]["reason"] == "repeated_harm"
    weak = _rank(*pair(quality=0.49))
    assert weak["selected"] == "raw" and weak["rows"][1]["low_quality"] == 2
    assert weak["rows"][1]["score"] == 0
    assert _rank(*pair(quality=0.5))["rows"][0]["score"] == 0.05
    assert _rank(*pair(replication_gain=0))["rows"][1]["replicated_wins"] == 0


def test_demotion_persists_until_two_fresh_replicated_wins():
    history = [_outcome(i, gain=0.7) for i in range(8)]
    history.append(_outcome(8, gain=-0.05))
    assert _rank(*history)["selected"] == "scaled"
    history += [_outcome(9), _outcome(10, gain=-0.05)]
    report = _rank(*history)
    assert report["rows"][1]["score"] > 0 and report["rows"][1]["demoted"]
    assert report["selected"] == "raw"
    warning = _rank(*history, methods=["scaled"])
    assert warning["reason"] == "all_demoted" and warning["needs_review"]
    history += [_outcome(11), _outcome(12, quality=0.2), _outcome(13, domain="image")]
    assert _rank(*history)["rows"][1]["demoted"]
    recovered = _rank(*history, _outcome(14))
    assert recovered["selected"] == "scaled" and recovered["rows"][0]["recovered"]
    assert recovered["rows"][0]["local_sources"] == 2


@pytest.mark.parametrize(
    "changes",
    [
        {"gain": True},
        {"gain": -1.01},
        {"replication_gain": float("nan")},
        {"replication_gain": None},
        {"quality": float("inf")},
        {"quality": -0.1},
        {"quality": 1.01},
        {"domain": "not valid"},
        {"method": False},
        {"source_hash": "bad"},
        {"evidence_id": "rso-1"},
        {"target_score": 1},
    ],
)
def test_reject_invalid_evidence(changes):
    with pytest.raises(ResearchGitError):
        _rank(_outcome(1, **changes))


def test_conflicts_and_ambiguous_controls_are_rejected():
    row = _outcome(1)
    invalid = [
        dict(row, domain="another"),
        dict(row, quality=0),
        dict(row, evidence_id="rso-" + "b" * 16, gain=0.4),
        _outcome(2, evidence_id=row["evidence_id"]),
        _outcome(1, method="raw", evidence_id=row["evidence_id"]),
    ]
    for conflict in invalid:
        with pytest.raises(ResearchGitError):
            _rank(row, conflict)
    for methods in ([], ["raw", "raw"], ["a\n"], ["a" * 97], [None], "x"):
        with pytest.raises(ResearchGitError):
            rank_research_methods(methods, [], domain="table", source_hash=digest(9))


def test_recovery_history_outlives_scoring_window_and_resets_on_relapse():
    losses = [_outcome(i, gain=-0.1) for i in (1, 2)]
    flat = [_outcome(i, gain=0) for i in range(3, 10)]
    wins = [_outcome(i) for i in (10, 11)]
    old = _rank(*losses, *flat)["rows"][-1]
    assert old["demoted"] and old["regressions"] == 0
    assert old["demotion_evidence_ids"] == [r["evidence_id"] for r in losses]
    recovered = _rank(*losses, *flat, *wins)["rows"][0]
    assert recovered["recovery_evidence_ids"] == [r["evidence_id"] for r in wins]
    more_losses = [_outcome(i, gain=-0.1) for i in (12, 13)]
    relapsed = _rank(*losses, *flat, *wins, *more_losses)["rows"][-1]
    assert relapsed["demoted"] and not relapsed["recovery_evidence_ids"]
    assert relapsed["demotion_evidence_ids"] == [r["evidence_id"] for r in more_losses]


def test_transfer_does_not_imply_same_domain_replication():
    history = [_outcome(1), _outcome(2, domain="image")]
    assert _rank(*history)["reason"] == "transferred_gain"
    assert _rank(*history, _outcome(3))["reason"] == "replicated_gain"
