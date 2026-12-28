"""Overlapping skill workflows must not compete for the final observation slot."""

import shutil

import pytest

from tests.test_research_workflow import _delegate, _repo
from tests.test_skill_retirement import _review, _select
from xscientist import skill_lifecycle
from xscientist.research_git import ResearchGitError
from xscientist.research_run import ResearchRunLedger
from xscientist.research_workflow import run_research_workflow
from xscientist.skill_library import SkillLibrary, _pending_order


def test_unlinked_observations_have_no_inferred_recovery_order():
    def stop(ref, *parents):
        return {"object_id": ref, "payload": {"context_refs": list(parents)}}

    stops = {"z": stop("last"), "a": stop("first")}
    assert not _pending_order(stops)[1]
    stops["a"] = stop("first", "last", "unrelated-worker")
    assert _pending_order(stops) == (["z", "a"], True)
    stops["c"] = stop("third", "last")
    assert not _pending_order(stops)[1]


@pytest.mark.skipif(shutil.which("git") is None, reason="Git is required")
def test_active_workflow_reserves_last_observation_slot(tmp_path, monkeypatch):
    repo = _repo(tmp_path)
    library = SkillLibrary(repo)
    ref = _select(library)
    monkeypatch.setattr(skill_lifecycle, "MAX_SKILL_EVENTS", 6)
    assert library.history("calibrate")["remaining_events"] == 2
    target = repo.record("evidence", {"summary": "The meter reads 1.00."}).object_id
    routes = iter(
        [
            _delegate("inspector", target),
            _delegate("judge", target),
            {"action": "stop", "reason": "End review."},
        ]
    )

    def respond(role, _prompt, request):
        if role == "coordinator":
            return next(routes)
        if role == "inspector":
            assert request["skill"]["version_ref"] == ref
            # Interleave two real workflows without timing-dependent threads.
            with pytest.raises(ResearchGitError):
                _review(repo, ref, "inner", target, "Recheck the meter.", invalid=False)
            return {
                "summary": "The measurement matches.",
                "observations": [
                    {"statement": "The meter reads 1.00.", "source_ids": [target]}
                ],
                "gaps": [],
            }
        return {
            "summary": "Confirmed.",
            "verdict": "sufficient",
            "source_ids": [target],
        }

    report = run_research_workflow(
        repo.path,
        run_id="outer",
        task="Review the meter.",
        target_ids=[target],
        responder=respond,
        max_dispatches=2,
        skill_version=ref,
    )
    assert not ResearchRunLedger(repo).history("inner")
    assert report["status"] == "completed"
    (usage,) = report["skill_usage"]
    assert usage["outcome"] == "success"
    state = library.history("calibrate")
    (observation,) = state["versions"][0]["observations"]
    assert observation["run_id"] == "outer"
    assert observation["observation_ref"] == usage["event_ref"]
    assert state["pending_runs"] == []
    assert state["remaining_events"] == 1  # Reserved for withdrawal.
    assert state["operating_available"] is False
