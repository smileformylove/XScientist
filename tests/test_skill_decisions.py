"""Replaying a stop cannot turn a negative judgment into a successful skill use."""

import shutil

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from tests.test_research_workflow import _delegate, _repo
from tests.test_skill_retirement import _select
from xscientist.research_git import ResearchGitError
from xscientist.research_run import ResearchRunLedger
from xscientist.research_workflow import run_research_workflow
from xscientist.skill_library import SkillLibrary


@pytest.mark.skipif(shutil.which("git") is None, reason="Git is required")
def test_completed_stop_cannot_override_needs_evidence(tmp_path):
    repo = _repo(tmp_path)
    library = SkillLibrary(repo)
    ref = _select(library)
    target = repo.record("evidence", {"summary": "The meter reads 1.00."}).object_id
    run_id = "review-missing-reference"
    judgment = {
        "summary": "Calibration requires an independent reference.",
        "verdict": "needs_evidence",
        "source_ids": [target],
    }
    stop = {"action": "stop", "reason": "End review."}
    routes = iter([_delegate("inspector", target), _delegate("judge", target), stop])

    def respond(role, _prompt, request):
        if role == "coordinator":
            return next(routes)
        if role == "judge":
            return judgment
        assert role == "inspector" and request["skill"]["version_ref"] == ref
        return {
            "summary": "The meter reading is available.",
            "observations": [
                {"statement": "The meter reads 1.00.", "source_ids": [target]}
            ],
            "gaps": ["No calibration reference."],
        }

    report = run_research_workflow(
        repo.path,
        run_id=run_id,
        task="Review the meter calibration.",
        target_ids=[target],
        responder=respond,
        max_dispatches=2,
        skill_version=ref,
    )
    assert report["status"] == "blocked"
    (usage,) = report["skill_usage"]
    assert usage["outcome"] == "inconclusive" and usage["event_ref"]
    ledger = ResearchRunLedger(repo)
    steps = ledger.history(run_id)
    judge, coordinator, terminal = steps[-3:]
    for step, decision, result in (
        (judge, "needs_evidence", judgment),
        (coordinator, "stop", stop),
    ):
        payload = step["payload"]
        binding = {"decision": decision, "result_hash": digest(result)}
        assert payload["workflow_decision"] == binding
        assert payload["output_hash"] == digest(binding)
        action = repo.get(payload["action_ref"])["payload"]
        assert action["output_hash"] == payload["output_hash"]

    # Remove only the two uncommitted tail records in this disposable study.
    # Reuse the ledger writer so that the forged stop has valid hashes and edges.
    original = terminal["payload"]
    assert original["error_code"] == "workflow_judgment_required"
    objects = repo.path / ".xscientist" / "objects"
    (objects / "source_snapshot" / f"{usage['event_ref']}.json").unlink()
    (objects / "research_run" / f"{terminal['object_id']}.json").unlink()
    forged = ledger.append(
        run_id,
        "workflow-stop",
        "stop",
        "completed",
        {"last_step_ref": coordinator["object_id"], "reason": stop["reason"]},
        output_value={"status": "completed", "reason": stop["reason"]},
        context_refs=original["context_refs"],
        goal_path=original["goal_path"],
        actor_id=terminal["actor"]["actor_id"],
    )
    assert forged["actor"] == terminal["actor"]
    assert forged["relations"] == terminal["relations"]
    assert forged["payload"]["input_hash"] == original["input_hash"]
    assert forged["payload"]["step_hash"] != original["step_hash"]
    assert ledger.history(run_id) == [*steps[:-1], forged]
    assert library.history("calibrate")["pending_runs"] == [run_id]
    with pytest.raises(ResearchGitError, match="disagrees with the final judgment"):
        library.observe(ref, run_id=run_id, commit=False)
    assert not library.history("calibrate")["versions"][0]["observations"]
