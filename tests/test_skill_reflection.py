"""Scientifically negative results and failed skill activations are distinct."""

import hashlib
import json
import shutil

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash
from ai_scientist.utils.experiment_registry import (
    append_experiment_record,
    build_experiment_record,
)
from tests.test_confirmatory_campaign import _digest, _multi_task_plan, _prepare_data
from tests.test_research_workflow import _repo
from tests.test_skill_retirement import _review, _select
from xscientist.research_cli import main
from xscientist.research_commands import (
    bind_experiment_trajectory,
    confirm_paper_research,
    record_attempt_disposition,
    save_evidence,
    save_experiment,
    save_review,
)
from xscientist.research_git import ResearchGitError, create_checkpoint
from xscientist.skill_library import SkillLibrary
from xscientist.skill_reflection import _experiment_findings, reflect_skill

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="Git is required")


def _negative(repo, *, reported=0.49, measured=0.49):
    root = repo.path
    data = _prepare_data(root)
    plan, draft = _multi_task_plan()
    (root / "research_plan.json").write_text(json.dumps(plan), encoding="utf-8")
    (root / "preregistration.json").write_text(json.dumps(draft), encoding="utf-8")
    create_checkpoint(
        root,
        stage="planning",
        subject="Freeze the multi-task study",
        only_paths=[
            "00_config/data_manifest.json",
            "research_plan.json",
            "preregistration.json",
        ],
    )
    confirmed = confirm_paper_research(
        str(root),
        registered_by="lead-researcher",
        split_hashes={f"task_{i}": _digest(c) for i, c in enumerate("abc")},
        data_manifest_hash=data["manifest_hash"],
        data_snapshot_id=data["snapshot_id"],
    )
    path = root / ".ara-store" / "private-accuracy.json"
    path.write_text(json.dumps({"accuracy": measured}), encoding="utf-8")
    hashes = {"result": "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()}
    attempt = save_experiment(
        str(root),
        summary="The registered accuracy target was missed.",
        status="failed",
        study_phase="confirmatory",
        task_id="task_0",
        plan_id=confirmed["related"][0].object_id,
        preregistration_id=confirmed["object"].object_id,
        producer_id="executor:sealed-runner",
        failure_class="scientific_negative_result",
        result_artifact_hashes=hashes,
    )["object"].object_id
    payload = repo.get(attempt)["payload"]
    record_id = "task-negative"
    row = build_experiment_record(
        record_id=record_id,
        dataset="benchmark-v1",
        metric="accuracy",
        baseline_ref="baseline-a",
        result_summary={"accuracy": 0.49},
        artifacts={"artifact_hashes": hashes},
        error_type="scientific_negative_result",
        error_message="Negative terminal outcome.",
        **{
            key: payload[key]
            for key in (
                "task_id",
                "status",
                "study_phase",
                "preregistration_id",
                "protocol_fidelity_hash",
                "adaptive_state_hash",
                "research_state_hash",
                "post_freeze_adaptation",
                "dataset_split_hash",
                "data_manifest_hash",
                "data_snapshot_id",
                "evidence_role",
                "paired_control_task_id",
                "intervention_variant",
                "stress_condition",
                "producer_id",
            )
        },
    )
    append_experiment_record(root, row)
    binding = bind_experiment_trajectory(
        str(root), record_id=record_id, attempt_id=attempt
    )["object"].object_id
    evidence = save_evidence(
        str(root),
        result_summary="Private accuracy canary.",
        attempt_ids=[attempt],
        metrics={"accuracy": reported},
    )["object"].object_id
    disposition = record_attempt_disposition(
        str(root),
        record_id=record_id,
        disposition="terminal_negative",
        reason="Keep the measured negative outcome.",
        negative_result_artifact=str(path.relative_to(root)),
        negative_result_evidence_id=evidence,
    )["object"].object_id
    return path, evidence, attempt, binding, disposition


@pytest.mark.parametrize("changes", [{"reported": 0.99}, {"measured": 0.99}])
def test_negative_requires_agreement_on_registered_measurement(tmp_path, changes):
    repo = _repo(tmp_path)
    _, evidence, attempt, _, _ = _negative(repo, **changes)
    # The recorder accepted every digest, including an authentic artifact
    # whose value disagrees with the registry. Neither target can attest it.
    gates = repo.objects(kind="gate_decision")
    head = repo.status()["head"]
    for target in (evidence, attempt):
        (result,) = _experiment_findings(repo, head, repo.get(target), gates)
        assert result["code"] == "negative_result_unverified"
        assert "0.99" not in json.dumps(result)


def test_negative_rechecks_registry_even_when_gates_still_agree(tmp_path):
    repo = _repo(tmp_path)
    _, evidence, _, _, _ = _negative(repo)
    gates = repo.objects(kind="gate_decision")
    head = repo.status()["head"]
    item = repo.get(evidence)
    assert (
        _experiment_findings(repo, head, item, gates)[0]["code"]
        == "terminal_negative_preserved"
    )
    registry = repo.path / "experiment_registry.jsonl"
    row = json.loads(registry.read_text(encoding="utf-8"))
    row["result_summary"]["accuracy"] = 0.01
    registry.write_text(json.dumps(row) + "\n", encoding="utf-8")
    (result,) = _experiment_findings(repo, head, item, gates)
    assert result["code"] == "negative_result_unverified"
    assert "0.01" not in json.dumps(result)


def test_retained_negative_outcome_is_not_a_skill_failure(tmp_path):
    repo = _repo(tmp_path)
    path, evidence, attempt, binding, disposition = _negative(repo)
    library = SkillLibrary(repo)
    ref = _select(library)
    run_id = "review-negative"
    review = _review(repo, ref, run_id, evidence, "Review the result.", invalid=False)
    assert review["status"] == "completed"
    before = library.history("calibrate")
    report = reflect_skill(repo, ref, run_id=run_id)
    assert report["workflow_outcome"] == "success"
    assert report["revision_suggestion"] is None
    assert report["health_update_allowed"] is False
    assert report["scientific_conclusion_changed"] is False
    assert report["automatic_revision_allowed"] is False
    assert report["target_refs"] == [evidence]
    assert report["observation_ref"] == review["skill_usage"][0]["event_ref"]
    assert report["activation_refs"] and report["context_refs"]
    (result,) = report["findings"]
    assert result["category"] == "valid_negative_result"
    assert result["code"] == "terminal_negative_preserved"
    assert {attempt, evidence, binding, disposition} <= set(result["source_refs"])
    assert result["next_check"]
    assert report["reflection_hash"] == canonical_content_hash(
        {k: v for k, v in report.items() if k != "reflection_hash"}
    )
    assert reflect_skill(repo, ref, run_id=run_id) == report
    for hidden in (
        "Private accuracy canary",
        "private-accuracy",
        "0.49",
        str(repo.path),
    ):
        assert hidden not in json.dumps(report)
    path.write_text('{"accuracy":1.0}', encoding="utf-8")
    changed = reflect_skill(repo, ref, run_id=run_id)
    assert [item["code"] for item in changed["findings"]] == [
        "negative_result_unverified"
    ]
    assert changed["reflection_hash"] != report["reflection_hash"]
    assert changed["workflow_outcome"] == "success"
    assert library.history("calibrate") == before


def test_claim_review_requires_the_exact_scope_and_declared_independence(tmp_path):
    repo = _repo(tmp_path)
    claim = repo.record(
        "claim",
        {
            "statement": "Private claim canary.",
            "contribution_level": "method_discovery",
        },
        actor={"actor_id": "agent:author", "authority": "research_agent"},
    ).object_id
    unrelated = repo.record("evidence", {"result": "Other study."}).object_id
    repo.commit(stage="review", subject="Record the draft method claim")
    review = save_review(
        str(repo.path),
        summary="Private review canary.",
        evaluates=[claim],
        verifier_id="human:reviewer",
        decision="reject",
        required_failures=["Private failure canary."],
    )
    library = SkillLibrary(repo)
    ref = _select(library)
    run_id = "review-claim"
    _review(repo, ref, run_id, claim, "Check the method.", invalid=False)
    advisory = save_review(
        str(repo.path),
        summary="Favorable opinion.",
        evaluates=[claim],
        verifier_id="human:second-reviewer",
        decision="pass",
        commit=False,
    )
    other = save_review(
        str(repo.path),
        summary="Unrelated criticism.",
        evaluates=[unrelated],
        verifier_id="human:reviewer",
        decision="reject",
        commit=False,
    )
    before = repo.objects()
    report = reflect_skill(repo, ref, run_id=run_id)
    assert repo.objects() == before
    assert report["target_refs"] == [claim]
    assert (
        report["closure_hash"] and report["checkpoint_commit"] == repo.status()["head"]
    )
    checks = {item["code"]: item for item in report["findings"]}
    assert checks["evidence_gap"]["category"] == "evidence"
    assert checks["method_gap"]["category"] == "method"
    assert checks["missing_verified_reproduction"]["category"] == "reproduction"
    assert checks["missing_passing_gate"]["category"] == "independent_evaluation"
    assert review["object"].object_id in checks["local_review_objection"]["source_refs"]
    assert (
        advisory["object"].object_id in checks["local_review_advisory"]["source_refs"]
    )
    assert report["revision_suggestion"] is None
    for hidden in (unrelated, other["object"].object_id, "Private", "human:reviewer"):
        assert hidden not in json.dumps(report)

    # A copied review and hold gate cannot speak for a different actor.
    original = repo.get(review["related"][0].object_id)
    counterfeit = repo.record(
        "review",
        original["payload"],
        state=original["state"],
        relations=original["relations"],
        actor={"actor_id": "agent:author", "authority": "recorder"},
    )
    gate = repo.get(review["object"].object_id)
    repo.record(
        "gate_decision",
        gate["payload"],
        state=gate["state"],
        actor=gate["actor"],
        relations=[
            (
                {**edge, "target": counterfeit.object_id}
                if edge["type"] == "evaluates"
                else edge
            )
            for edge in gate["relations"]
        ],
    )
    changed = reflect_skill(repo, ref, run_id=run_id)
    forged = [
        row["code"]
        for row in changed["findings"]
        if counterfeit.object_id in row["source_refs"]
    ]
    assert forged == ["review_binding_unverified"]
    assert changed["workflow_outcome"] == report["workflow_outcome"] == "success"


def test_only_an_observed_worker_failure_can_suggest_contract_review(tmp_path, capsys):
    repo = _repo(tmp_path)
    target = save_experiment(
        str(repo.path),
        summary="Experiment interrupted.",
        status="failed",
        failure_class="environment_error",
    )["object"].object_id
    library = SkillLibrary(repo)
    ref = _select(library)
    run_id = "review-interrupted-experiment"
    _review(repo, ref, run_id, target, "Inspect the experimental setup.", invalid=True)
    with pytest.raises(ResearchGitError, match="observed run"):
        reflect_skill(repo, ref, run_id="training")
    before = library.history("calibrate")
    report = reflect_skill(repo, ref, run_id=run_id)
    assert report["workflow_outcome"] == "failure"
    assert report["workflow_reason_code"] == "invalid_worker_response"
    assert report["revision_suggestion"] == "review_worker_contract"
    assert report["automatic_revision_allowed"] is False
    assert [row["code"] for row in report["findings"]] == ["attempt_incomplete"]
    assert "private-invalid-worker-response" not in json.dumps(report)
    assert library.reflect(ref, run_id=run_id) == report
    capsys.readouterr()
    assert (
        main(
            [
                "skill",
                "reflect",
                "--repo",
                str(repo.path),
                "--version",
                ref,
                "--run",
                run_id,
                "--json",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out) == report
    assert library.history("calibrate") == before
