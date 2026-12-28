"""Counterfactual reviews freeze all other members and never refill a slot."""

import pytest

from xscientist.research_git import ResearchGitError
from xscientist.research_workflow import _composition_controls


def test_omission_preserves_original_plan_and_remaining_order():
    inputs = {}
    for role in ("inspector", "repair_planner"):
        rows = [{"version_ref": key} for key in ("a", "b", "c")]
        inputs[role] = {"matches": rows, "skills": rows, "requires": {"b": ["a"]}}
    control, full = _composition_controls(inputs, {"budget": 4}, "model", None)
    other, active = _composition_controls(inputs, {"budget": 4}, "model", "b")
    assert control == other and control["responder_bound"]
    for role in inputs:
        assert control["versions"][role] == ["a", "b", "c"]
        assert len(full[role]["skills"]) == 3
        assert [m["version_ref"] for m in active[role]["skills"]] == ["a", "c"]
        assert active[role]["estimated_tokens"] > 0
    for invalid in ("a", "unselected"):
        with pytest.raises(ResearchGitError):
            _composition_controls(inputs, {}, "model", invalid)
    assert _composition_controls(inputs, {"budget": 3}, "model", "b")[0] != control
