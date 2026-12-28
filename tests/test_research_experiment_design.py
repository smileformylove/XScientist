"""Replay, abstention, and a predeclared global vs conditional memory contrast."""

from copy import deepcopy
import json

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from xscientist.research_experiment_design import design_research_experiment
from xscientist.research_git import ResearchGitError
from xscientist.research_task_profile import build_task_profile


def _profile(i, *, width=2, modality="tabular", baseline="raw"):
    return build_task_profile(
        [[x] * width for x in range(8)],
        [0, 0, 0, 0, 1, 1, 1, 1],
        source_hash=digest(i),
        modality=modality,
        baseline=baseline,
    )


def _row(i, method="scale", gain=0.1, **changes):
    return {
        "domain": "classification-v1",
        "source_hash": digest(i),
        "method": method,
        "gain": gain,
        "replication_gain": gain,
        "quality": 1,
        "evidence_id": "rso-" + digest([i, method])[7:23],
        "profile": _profile(i),
        **changes,
    }


def _design(*rows, methods=("scale", "tree"), **options):
    return design_research_experiment(
        methods,
        list(rows),
        **{
            "domain": "classification-v1",
            "profile": _profile(0),
            "source_hash": digest(0),
            **options,
        },
    )


def test_retrieval_changes_preferences_without_changing_scorer():
    near = [_row(1), _row(2)]
    far = [
        _row(3, "tree", 0.5, profile=_profile(3, width=64)),
        _row(4, "tree", 0.5, profile=_profile(4, modality="image")),
    ]
    local = _design(*near, *far)
    pooled = _design(*near, *far, memory="global")
    assert local["selected"] == "scale"
    assert pooled["selected"] == "tree"
    assert local["skipped"]["dissimilar"] == 2
    assert [r["similarity"] for r in local["retrieved"]] == [1, 1]
    assert [r["profile_hash"] for r in pooled["retrieved"]] == [
        r["profile"]["profile_hash"] for r in near + far
    ]
    assert local["rows"] == _design(*near, memory="global")["rows"]
    assert _design(*far)["selected"] == "raw"
    blind = _design(*near, *far, memory="none")
    assert blind["selected"] == "raw" and not blind["retrieved"]
    assert blind == _design(memory="none")


@pytest.mark.parametrize("memory", ["conditional", "global"])
def test_unique_compatible_receipts_only(memory):
    row = _row(1)
    legacy = _row(2)
    del legacy["profile"]
    plan = _design(
        row,
        dict(row, evidence_id="rso-" + "a" * 16),
        legacy,
        _row(3, profile=None),
        _row(4, profile=_profile(4, baseline="other")),
        _row(5, domain="classification-v2"),
        {"source_hash": digest(0), "test_labels": object()},
        _row(6, method="unknown"),
        memory=memory,
    )
    assert plan["skipped"] == dict(
        duplicate=1,
        current_source=1,
        outside_catalog=1,
        unprofiled=2,
        other_baseline=1,
        other_domain=1,
        dissimilar=0,
    )
    assert plan["context_hash"] == _design(row, memory=memory)["context_hash"]
    assert plan["selected"] == "raw"
    assert plan["reason"] == "insufficient_support"
    assert not plan["needs_review"] and plan["cost"] == 0


def test_one_pair_at_a_time_then_exploit():
    history = [_row(1), _row(2, "tree", -0.1), _row(3)]
    for i, (method, action) in enumerate(
        [
            ("scale", "explore"),
            ("tree", "explore"),
            ("scale", "replicate"),
            ("scale", "exploit"),
        ]
    ):
        plan = _design(*history[:i], budget=4 - i, phase="learn")
        assert plan["selected"] == method == plan["order"][0]
        assert plan["action"] == action and plan["cost"] == 1
        assert not plan["needs_review"]
    assert _design(*history, phase="learn", memory="none")["selected"] == "scale"
    assert _design(*history)["action"] == "exploit"


@pytest.mark.parametrize("phase", ["learn", "deploy"])
@pytest.mark.parametrize("memory", ["none", "global", "conditional"])
def test_no_budget_waits_even_with_a_leader(phase, memory):
    plan = _design(_row(1), _row(2), phase=phase, memory=memory, budget=0)
    assert plan["selected"] is None and plan["needs_review"]
    assert plan["action"] == "wait" and plan["cost"] == 0


@pytest.mark.parametrize("memory", ["global", "conditional"])
def test_replication_harm_overrides_positive_score_until_recovery(memory):
    def choose(*rows, phase="deploy"):
        return _design(*rows, methods=["scale"], memory=memory, phase=phase)

    history = [_row(1), _row(2, quality=0.49)]
    assert choose(*history)["selected"] == "raw"
    history.append(_row(3))
    assert choose(*history)["selected"] == "scale"
    history.extend([_row(i, replication_gain=-0.01) for i in (4, 5)])
    plan = choose(*history)
    assert plan["rows"][0]["score"] > 0 and plan["rows"][0]["demoted"]
    assert plan["selected"] == "raw" and plan["reason"] == "all_demoted"
    assert choose(*history, phase="learn")["needs_review"]
    assert choose(*history, _row(6))["selected"] == "raw"
    assert choose(*history, _row(6), _row(7))["selected"] == "scale"


def test_replay_binds_query_budget_history_and_catalog():
    history = [_row(1), _row(2)]
    before = deepcopy(history)
    plan = _design(*history)
    assert history == before
    assert plan == _design(*json.loads(json.dumps(history)))
    assert plan["decision_hash"] == digest(
        {k: v for k, v in plan.items() if k != "decision_hash"}
    )
    for other in (
        _design(*history, profile=_profile(0, width=3)),
        _design(*history, source_hash=digest(9), profile=_profile(9)),
        _design(*history, budget=2),
        _design(*history, methods=["tree", "scale"]),
        _design(*history, memory="global"),
        _design(*history, phase="learn"),
        _design(*reversed(history)),
    ):
        assert other["context_hash"] != plan["context_hash"]
        assert other["decision_hash"] != plan["decision_hash"]


@pytest.mark.parametrize(
    "changes",
    [
        {"methods": ["raw"]},
        {"methods": ["tree", "tree"]},
        {"methods": []},
        {"profile": _profile(2)},
        {"budget": False},
        {"budget": -1},
        {"budget": 2**53},
        {"phase": "check"},
        {"memory": "oracle"},
    ],
)
def test_invalid_controls(changes):
    with pytest.raises(ResearchGitError):
        _design(**changes)


@pytest.mark.parametrize(
    "invalid",
    [
        _row(1, profile=_profile(1, width=64)),
        _row(2, profile=_profile(1)),
        _row(2, profile=dict(_profile(2), baseline="tampered")),
        _row(2, evidence_id=_row(1)["evidence_id"]),
        _row(2, gain=float("nan")),
        _row(2, label=1),
    ],
)
def test_invalid_history_fails_closed(invalid):
    with pytest.raises(ResearchGitError):
        _design(_row(1), invalid)
