"""An intervention is a pre-score design, never a measurement receipt."""

from copy import deepcopy
import json

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from xscientist.research_git import ResearchGitError
from xscientist.research_proposals import (
    validate_proposal_context,
    validate_proposal_history,
    validate_research_proposal,
)


def _context(**overrides):
    return {
        "parent": "error",
        "baseline": "error",
        "metric": "psnr",
        "stratum": "low_texture",
        "direction": "maximize",
        "min_gain": 0.2,
        "components": {"priority": "area*contrast**2/cost", "tolerance": "1.4"},
        **overrides,
    }


def _proposal(**overrides):
    return {
        "parent": "error",
        "baseline": "error",
        "metric": "psnr",
        "stratum": "low_texture",
        "hypothesis": "遮挡改变了可见面积。",
        "changes": {
            "priority": "visible(area, mask) * contrast / cost",
            "tolerance": "1 + noise / 20",
        },
        **overrides,
    }


def _accept(history=(), **overrides):
    return validate_research_proposal(
        _proposal(**overrides), context=_context(), history=history
    )


@pytest.mark.parametrize(
    "direction, contrast",
    [("maximize", "candidate_minus_parent"), ("minimize", "parent_minus_candidate")],
)
def test_single_source_of_truth_for_paired_gain(direction, contrast):
    ctx = _context(direction=direction, baseline="fixed")
    proposal = _proposal(baseline="fixed")
    result = validate_research_proposal(proposal, context=ctx)
    assert result["prediction"] == {
        "parent": "error",
        "metric": "psnr",
        "stratum": "low_texture",
        "contrast": contrast,
        "operator": ">=",
        "threshold": 0.2,
    }
    assert result["falsifier"] == dict(result["prediction"], operator="<")
    assert result["proposal_hash"] == digest(
        {k: v for k, v in result.items() if k != "proposal_hash"}
    )
    checked = validate_proposal_context(ctx)
    ctx["components"].clear()
    proposal["changes"].clear()
    assert (
        checked == result["context"] == _context(direction=direction, baseline="fixed")
    )
    assert result["proposal"] == _proposal(baseline="fixed")


def test_signature_detects_relabelled_main_and_changing_only_the_stratum():
    original = _accept()
    ctx = _context(stratum="high_texture", min_gain=0.1)
    revised = _proposal(
        hypothesis="Different claim",
        stratum="high_texture",
        changes={
            "tolerance": "(1.0+noise/(2e1))",
            "priority": " visible(area,mask)*contrast/cost ",
        },
    )
    second = validate_research_proposal(revised, context=ctx)
    assert original["proposal_hash"] != second["proposal_hash"]
    assert original["intervention_hash"] == second["intervention_hash"]
    with pytest.raises(ResearchGitError, match="duplicate intervention"):
        validate_research_proposal(revised, context=ctx, history=[original])
    changed_parent = validate_research_proposal(
        dict(revised, parent="error2"),
        context=dict(ctx, parent="error2"),
        history=[original],
    )
    assert changed_parent["intervention_hash"] != original["intervention_hash"]


def test_history_includes_previously_proposed_single_change_arms():
    first = _accept()
    assert [a["previously_proposed"] for a in first["ablations"]] == [False, False]
    for a in first["ablations"]:
        single = _accept(changes=a["changes"])
        assert single["ablations"] == []
        assert single["intervention_hash"] == a["intervention_hash"]
        with pytest.raises(ResearchGitError, match="duplicate intervention"):
            _accept([first], changes=a["changes"])
        combined = _accept([single])
        assert [c for c in combined["ablations"] if c["previously_proposed"]] == [
            dict(a, previously_proposed=True)
        ]
    # Sharing one ablation still permits a new joint intervention.
    second = _accept(
        [first], changes=dict(first["proposal"]["changes"], tolerance="0.9")
    )
    assert [a["previously_proposed"] for a in second["ablations"]] == [True, False]
    history = [first, second]
    assert validate_proposal_history(json.loads(json.dumps(history))) == history
    assert second["history_hash"] == digest([first["proposal_hash"]])
    with pytest.raises(ResearchGitError, match="history"):
        validate_proposal_history(history[::-1])


def test_even_rehashed_derived_claims_cannot_be_injected():
    original = _accept()
    for path, key, value in (
        ("falsifier", "threshold", 0.15),
        ("prediction", "stratum", "test"),
        ("context", "parent", "wrong"),
        ("proposal", "hypothesis", "edited"),
        ("ablations", "previously_proposed", 0),
    ):
        row = deepcopy(original)
        target = row[path][0] if path == "ablations" else row[path]
        target[key] = value
        if path != "proposal":
            row.pop("proposal_hash")
            row["proposal_hash"] = digest(row)
        with pytest.raises(ResearchGitError):
            validate_proposal_history([row])


@pytest.mark.parametrize(
    "invalid",
    [
        {"min_gain": -1},
        {"min_gain": False},
        {"min_gain": 2**53},
        {"min_gain": float("nan")},
        {"min_gain": float("inf")},
        {"direction": "up"},
        {"stratum": "a b"},
        {"metric": []},
        {"components": {"priority": None}},
        {"components": {}},
        {"components": {str(i): "1" for i in range(17)}},
        {"components": {"": "2"}},
        {"scores": []},
    ],
)
def test_host_context_declares_only_fixed_design_constraints(invalid):
    with pytest.raises(ResearchGitError):
        validate_proposal_context(_context(**invalid))


@pytest.mark.parametrize(
    "invalid",
    [
        {"parent": "v3"},
        {"baseline": "raw"},
        {"metric": "SSIM"},
        {"stratum": "high_texture"},
        {"prediction": "gain over v3"},
        {"min_gain": 0.1},
        {"falsifier": {"threshold": 0.15}},
        {"hypothesis": " "},
        {"hypothesis": "\ud800"},
        {"hypothesis": "a" * 1025},
        {"changes": {}},
        {"changes": {"holdout": "score"}},
        {"changes": {"priority": "area * contrast**2.0 / cost"}},
        {"changes": {"tolerance": "(1.40)", "priority": "area"}},
    ],
)
def test_context_drift_threshold_injection_and_noop_changes(invalid):
    with pytest.raises(ResearchGitError):
        _accept(**invalid)


@pytest.mark.parametrize(
    "value",
    [
        True,
        1,
        "",
        "1e999",
        str(2**53),
        "True",
        "None",
        "0j",
        "1/0",
        "edge/(-0.0)",
        "g(x=3)",
        "a.__class__",
        "x; y",
        "__import__(x)",
        "exec(text)",
        "input(prompt)",
        "f(*args)",
        "(lambda x: x)(a)",
        "x := y",
        "a\n+b",
        "yield a",
        "open(file)",
        "x[0]",
        "x" * 513,
        "x+" * 80 + "x",
        "2#comment",
    ],
)
def test_malformed_executable_or_unbounded_formulas_fail_closed(value):
    with pytest.raises(ResearchGitError, match="formula"):
        _accept(changes={"tolerance": value})


@pytest.mark.parametrize("history", [None, {}, [False], [None] * 129])
def test_history_is_a_bounded_ordered_sequence(history):
    with pytest.raises(ResearchGitError, match="history|128"):
        _accept(history)


def test_budget_keeps_last_accepted_design_replayable(monkeypatch):
    monkeypatch.setattr("xscientist.research_proposals._MAX_REPORTS", 1)
    history = [_accept()]
    assert validate_proposal_history(history) == history
    with pytest.raises(ResearchGitError, match="limit"):
        _accept(history, changes={"priority": "area"})
