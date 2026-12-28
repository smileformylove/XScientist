"""A selected skill retires on a full window of real, distinct workflow uses."""

import shutil
from unittest.mock import Mock

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash
from tests.test_research_workflow import _delegate, _repo
from tests.test_skill_distill import reviewed_run
from tests.test_skill_evaluation import record_run
from tests.test_skill_workflow import _activation
from xscientist.research_git import ResearchGitError
from xscientist.research_run import ResearchRunLedger
from xscientist.research_workflow import run_research_workflow
from xscientist.skill_library import SkillLibrary


def _select(library):
    repo = library.repo
    reviewed_run(repo, "training")
    version = library.distill(
        "training",
        skill_id="calibrate",
        domain="measurement",
        producer_id="agent:trainer",
        commit=False,
    )
    ref = version["version_ref"]
    for split in ("historical", "holdout"):
        record_run(repo, f"base-{split}", split, seconds=4)
        record_run(repo, f"trial-{split}", split, skill=_activation(version))
        library.evaluate(
            ref,
            baseline_run=f"base-{split}",
            trial_run=f"trial-{split}",
            split=split,
            evaluator_id="human:auditor",
            commit=False,
        )
    library.decide(
        "select", ref, actor_id="human:owner", reason_code="validated", commit=False
    )
    return ref


def _review(repo, ref, run_id, target, task, *, invalid):
    roles = ["inspector"] if invalid else ["inspector", "judge"]
    routes = iter(
        [
            *(_delegate(role, target) for role in roles),
            {"action": "stop", "reason": "End review."},
        ]
    )

    def respond(role, _prompt, request):
        if role == "coordinator":
            return next(routes)
        if role == "inspector":
            assert request["skill"]["version_ref"] == ref
            if invalid:
                # A rejected response, independent of infrastructure availability.
                return {"summary": "private-invalid-worker-response"}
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

    return run_research_workflow(
        repo.path,
        run_id=run_id,
        task=task,
        target_ids=[target],
        responder=respond,
        max_dispatches=2,
        skill_version=ref,
    )


@pytest.mark.skipif(shutil.which("git") is None, reason="Git is required")
def test_retirement_after_five_distinct_selected_workflows(tmp_path):
    repo = _repo(tmp_path)
    library = SkillLibrary(repo)
    ref = _select(library)
    initial = library.export("calibrate")["markdown"]
    query = {"task": "calibrate", "domain": "measurement"}
    assert [row["version_ref"] for row in library.retrieve(**query)["skills"]] == [ref]
    cases, receipts = [], []
    run_ids = ["review-1", "review-2", "review-3", "z-review-4", "review-5"]
    # All three failures come first, so a premature retirement stops the test.
    for number, run_id in enumerate(run_ids, start=1):
        task = f"Review calibration for meter {number}."
        target = repo.record(
            "evidence", {"summary": f"Meter {number} reads 1.00."}
        ).object_id
        cases.append(canonical_content_hash({"task": task, "targets": [target]}))
        invalid = number <= 3
        report = _review(repo, ref, run_id, target, task, invalid=invalid)
        assert report["status"] == ("blocked" if invalid else "completed")
        (usage,) = report["skill_usage"]
        assert usage["version_ref"] == ref
        assert usage["outcome"] == ("failure" if invalid else "success")
        assert usage["reason_code"] == (
            "invalid_worker_response" if invalid else "reviewed_completion"
        )
        health = usage["health"]
        assert health["case_hashes"] == cases
        assert health["samples"] == number
        assert health["failures"] == min(number, 3)
        assert health["retire"] is (number == 5)
        assert usage["status"] == ("retired" if number == 5 else "reusable")
        receipts.append(usage)
        if number in (1, 5):
            replay = library.observe(ref, run_id=run_id, commit=False)
            assert replay["event_ref"] == usage["event_ref"]

    history = library.history("calibrate")
    (version,) = history["versions"]
    assert history["current_ref"] is None
    assert version["status"] == "retired"
    assert version["retired_by"] == receipts[-1]["event_ref"]
    assert version["health"] == receipts[-1]["health"]
    observations = version["observations"]
    assert len(observations) == 5
    assert "private-invalid-worker-response" not in str(observations)
    for index, (item, usage) in enumerate(zip(observations, receipts, strict=True)):
        assert item["observation_ref"] == usage["event_ref"]
        assert item["case_hash"] == cases[index]
        assert item["run_id"] == run_ids[index]
        assert item["activation_refs"] == [item["step_refs"][2]]
        assert item["outcome"] == usage["outcome"]
        assert item["reason_code"] == usage["reason_code"]

    def assert_unavailable(attempt):
        with pytest.raises(ResearchGitError):
            library.export("calibrate")
        responder = Mock()
        with pytest.raises(ResearchGitError):
            run_research_workflow(
                repo.path,
                run_id=attempt,
                task=task,
                target_ids=[target],
                responder=responder,
                skill_version=ref,
            )
        responder.assert_not_called()
        assert not ResearchRunLedger(repo).history(attempt)

    assert library.show(ref)["markdown"] == initial
    assert_unavailable("after-retirement")

    # Simulate the loss of an uncommitted tail in this disposable repository.
    # The finished workflow still requires an observation before further use.
    assert receipts[-1]["commit"] is None
    event = repo.get(version["retired_by"])
    snapshots = repo.path / ".xscientist" / "objects" / "source_snapshot"
    tail = snapshots / f"{event['object_id']}.json"
    tail.unlink()
    pending = library.history("calibrate")
    assert pending["pending_runs"] == ["review-5"]
    assert pending["operating_available"] is False
    assert_unavailable("while-pending")
    assert library.retrieve(**query)["skills"] == []

    replay = library.observe(ref, run_id="review-5", commit=False)
    assert replay["event_ref"] == event["object_id"]
    assert replay["status"] == "retired"
    restored = library.history("calibrate")
    assert restored["pending_runs"] == []
    assert restored["current_ref"] is None
    assert restored["versions"][0]["retired_by"] == event["object_id"]

    # Two missing observations must replay in usage order even when their
    # run IDs sort in reverse. A skipped predecessor would change both IDs.
    assert receipts[-2]["commit"] is None
    tail.unlink()
    (snapshots / f"{receipts[-2]['event_ref']}.json").unlink()
    pending = library.history("calibrate")
    assert pending["pending_runs"] == ["z-review-4", "review-5"]
    assert pending["operating_available"] is False
    with pytest.raises(ResearchGitError):
        library.observe(ref, run_id="review-5", commit=False)
    fourth = library.observe(ref, run_id="z-review-4", commit=False)
    assert fourth["event_ref"] == receipts[-2]["event_ref"]
    fifth = library.observe(ref, run_id="review-5", commit=False)
    assert fifth["event_ref"] == receipts[-1]["event_ref"]
    assert fifth["status"] == "retired"

    # A rehashed but false observation must still fail workflow replay.
    row = event["payload"]
    row["observation"].update(outcome="failure", reason_code="invalid_worker_response")
    row.pop("source_hash")
    row.pop("content_hash")
    row["content_hash"] = canonical_content_hash(row)
    row["source_hash"] = canonical_content_hash(row)
    tail.unlink()
    forged = repo.record(
        "source_snapshot",
        row,
        state="completed",
        actor=event["actor"],
        relations=event["relations"],
    )
    assert forged.created
    with pytest.raises(ResearchGitError, match="does not match workflow receipts"):
        library.history("calibrate")
