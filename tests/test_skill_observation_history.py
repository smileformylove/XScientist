"""Selection epochs, review splits and operating signals stay distinct."""

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from tests.test_skill_lifecycle import _append, _choose, _evaluate, _validated, _version
from xscientist.research_git import ResearchGitError
from xscientist.skill_lifecycle import reduce_skill_history


def _use(events, target, selection, case, outcome="failure"):
    return _append(
        events,
        "observation",
        version_ref=target,
        selection_ref=selection,
        policy="xscientist.skill-health.v1",
        observation={
            "case_hash": digest(case),
            "run_id": f"use-{len(events)}",
            "outcome": outcome,
        },
    )


def test_retirement_withdraws_one_version_and_preserves_rollback():
    events = []
    first = _validated(events)
    second = _validated(events)
    selected = events[-1]["object_id"]
    for case in ("one", "two", "three", "one", "one"):
        _use(events, second, selected, case)
    assert reduce_skill_history(events)["current_ref"] == second
    _use(events, second, selected, "unknown", "inconclusive")
    _use(events, second, selected, "four", "success")
    final = _use(events, second, selected, "five", "success")
    state = reduce_skill_history(events)
    assert state["current_ref"] is state["selection_ref"] is None
    assert state["decisions"][-1] == {
        "event_ref": final,
        "event": "retire",
        "version_ref": second,
        "reason_code": "sustained_failures",
    }
    assert state["versions"][1]["health"]["duplicates"] == 2
    _choose(events, first, "rollback")
    assert reduce_skill_history(events)["current_ref"] == first
    _choose(events, second)
    with pytest.raises(ResearchGitError, match="retired"):
        reduce_skill_history(events)


def test_old_selection_cannot_append_again_after_rollback():
    events = []
    first = _validated(events)
    old = events[-1]["object_id"]
    _validated(events)
    _choose(events, first, "rollback")
    _use(events, first, old, "new-case")
    with pytest.raises(ResearchGitError, match="current selection"):
        reduce_skill_history(events)


@pytest.mark.parametrize("case", [["training", 1], "historical", "holdout"])
def test_seen_inputs_cannot_enter_health_history(case):
    events = []
    first = _validated(events)
    _use(events, first, events[-1]["object_id"], case)
    with pytest.raises(ResearchGitError, match="fresh"):
        reduce_skill_history(events)


def test_live_case_cannot_be_relabelled_as_holdout():
    events = []
    first = _validated(events)
    _use(events, first, events[-1]["object_id"], "operating-case")
    second = _version(events)
    _evaluate(events, second, "holdout", case="operating-case")
    with pytest.raises(ResearchGitError, match="contaminated"):
        reduce_skill_history(events)
