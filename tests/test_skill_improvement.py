"""A failed native review can propose a new procedure without selecting it."""

import json
import shutil

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash
from tests.test_research_workflow import _delegate, _repo
from tests.test_skill_retirement import _select
from xscientist.research_cli import main
from xscientist.research_git import ResearchGitError
from xscientist.research_run import ResearchRunLedger
from xscientist.research_workflow import run_research_workflow
from xscientist.skill_library import SkillLibrary


@pytest.mark.skipif(shutil.which("git") is None, reason="Git is required")
def test_missing_inspector_fields_propose_one_auditable_candidate(tmp_path, capsys):
    repo = _repo(tmp_path)
    library = SkillLibrary(repo)
    ref = _select(library)
    target = repo.record("evidence", {"summary": "The meter reads 1.00."}).object_id
    run_id = "review-incomplete-inspection"
    private = "private-invalid-worker-response"
    routes = iter(
        [
            _delegate("inspector", target),
            {"action": "stop", "reason": "End review."},
        ]
    )

    def respond(role, _prompt, request):
        if role == "coordinator":
            return next(routes)
        assert role == "inspector" and request["skill"]["version_ref"] == ref
        return {"summary": private}

    report = run_research_workflow(
        repo.path,
        run_id=run_id,
        task="Review the meter calibration.",
        target_ids=[target],
        responder=respond,
        max_dispatches=2,
        skill_version=ref,
        auto_improve=True,
    )
    assert report["status"] == "blocked"
    (usage,) = report["skill_usage"]
    assert usage["version_ref"] == ref
    assert usage["outcome"] == "failure"
    new_ref = report["skill_improvement"]["version_ref"]
    assert new_ref != ref
    history = library.history("calibrate")
    parent, child = history["versions"]
    assert history["current_ref"] == parent["version_ref"] == ref
    assert library.export("calibrate")["version_ref"] == ref
    assert history["production_promotion_allowed"] is False
    assert child["parent_ref"] == ref and child["version_ref"] == new_ref
    assert child["status"] == "candidate"
    assert child["evaluations"] == [] and child["ever_selected"] is False
    (failure,) = parent["observations"]
    assert failure["observation_ref"] == usage["event_ref"]
    steps = ResearchRunLedger(repo).history(run_id)
    (failed,) = [step for step in steps if step["payload"]["status"] == "failed"]
    assert failed["payload"]["error_code"] == "workflow_invalid_response"
    assert failed["payload"]["response_issue"] == "missing_fields"
    assert failed["payload"]["output_hash"] == canonical_content_hash(
        {"response_issue": "missing_fields"}
    )
    improvement = child["improvement"]
    assert improvement["issue"] == "missing_fields"
    assert improvement["role"] == "inspector"
    assert improvement["run_id"] == run_id
    assert improvement["observation_ref"] == failure["observation_ref"]
    assert improvement["failed_step_ref"] == failed["object_id"]

    shown = library.show(new_ref)
    assert "observations" in shown["markdown"] and "gaps" in shown["markdown"]
    assert private not in json.dumps([shown, history, report, steps])
    replay = library.improve(ref, run_id=run_id, commit=False)
    assert replay["version_ref"] == new_ref
    capsys.readouterr()
    assert (
        main(
            [
                "skill",
                "improve",
                "--version",
                ref,
                "--run",
                run_id,
                "--repo",
                str(repo.path),
                "--no-commit",
                "--json",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["version_ref"] == new_ref
    assert library.history("calibrate") == history

    # Preserve the Markdown commitment and rehash a plausible but false cause.
    # Replaying the actual failed step must rule out the substituted diagnosis.
    event = repo.get(new_ref)
    row = event["payload"]
    row["improvement"]["issue"] = "invalid_json"
    row.pop("source_hash")
    row["source_hash"] = canonical_content_hash(row)
    snapshots = repo.path / ".xscientist" / "objects" / "source_snapshot"
    (snapshots / f"{new_ref}.json").unlink()
    forged = repo.record(
        "source_snapshot",
        row,
        state="completed",
        actor=event["actor"],
        relations=event["relations"],
    )
    assert forged.created
    with pytest.raises(ResearchGitError):
        library.history("calibrate")
