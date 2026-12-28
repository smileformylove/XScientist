"""Exercise skill trials, provenance and selection through the native workflow."""

from __future__ import annotations

import json
import shutil
from unittest.mock import Mock

import pytest
from jsonschema import Draft202012Validator

from ai_scientist.protocol.canonical_json import canonical_content_hash
from tests.test_research_workflow import _delegate, _repo
from tests.test_skill_distill import reviewed_run
from tests.test_skill_evaluation import record_run
from xscientist.research_git import ResearchGitError
from xscientist.research_run import ResearchRunLedger
from xscientist.research_workflow import (
    research_workflow_contracts,
    run_research_workflow,
)
from xscientist.skill_library import SkillLibrary

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="Git is required")
_WORKERS = {"inspector", "repair_planner"}
_FIELDS = {"skill_id", "domain", "version_ref", "skill_artifact_hash", "markdown"}
_TASK = "Does the repeat calibration match the reference?"


@pytest.fixture()
def candidate(tmp_path):
    repo = _repo(tmp_path)
    reviewed_run(repo, "training")
    library = SkillLibrary(repo)
    version = library.distill(
        "training",
        skill_id="calibrate",
        domain="measurement",
        producer_id="agent:trainer",
        commit=False,
    )
    assert version["status"] == "candidate"
    target = repo.record(
        "evidence", {"summary": "Repeat and reference are both 1.00."}
    ).object_id
    return library, target, library.show(version["version_ref"])


def _activation(version):
    return {
        "skill_id": version["skill_id"],
        "skill_artifact_hash": version["skill_artifact_hash"],
        "use": "activated",
    }


def _run(candidate, run_id, roles, **options):
    library, target, version = candidate
    repo = library.repo
    requests = []
    decisions = iter(
        [
            *(_delegate(role, target) for role in roles),
            {"action": "stop", "reason": "Reviewed the repeat calibration."},
        ]
    )

    def respond(role, prompt, request):
        requests.append((role, prompt, request))
        if role == "coordinator":
            return next(decisions)
        if role == "planner":
            return {
                "summary": "Check calibration.",
                "steps": ["Compare the repeat."],
                "success_criteria": "Repeat matches reference.",
            }
        if role == "repair_planner":
            return {
                "summary": "Review again.",
                "repairs": ["Check the repeat against the recorded reference."],
                "source_ids": [target],
            }
        if role == "inspector":
            return {
                "summary": "The values match.",
                "observations": [
                    {"statement": "Both values are 1.00.", "source_ids": [target]}
                ],
                "gaps": [],
            }
        return {
            "summary": "The repeat is sufficient.",
            "verdict": "sufficient",
            "source_ids": [target],
        }

    report = run_research_workflow(
        repo.path,
        run_id=run_id,
        task=_TASK,
        target_ids=[target],
        responder=respond,
        max_dispatches=3,
        **options,
    )
    assert report["status"] == "completed", report
    assert [role for role, _, _ in requests if role != "coordinator"] == roles
    steps = ResearchRunLedger(repo).history(run_id)
    contracts = research_workflow_contracts(skill=bool(options))["roles"]
    mode = "trial" if "trial_skill" in options else "selected"
    version_ref = version["version_ref"]
    if options:
        assert steps[0]["payload"]["skill_trial"] == {
            **_activation(version),
            "use": "selected",
        }
        assert report["skill"] == {
            **{key: version[key] for key in _FIELDS - {"markdown"}},
            "mode": mode,
        }
    else:
        assert "skill_trial" not in steps[0]["payload"] and "skill" not in report
    for (role, prompt, request), step in zip(requests, steps[1:-1], strict=True):
        contract = contracts[role]
        assert prompt == contract["prompt"]
        Draft202012Validator(contract["input_schema"]).validate(request)
        payload = step["payload"]
        action = repo.get(payload["action_ref"])["payload"]
        assert payload["agent_call"]["contract_hash"] == contract["contract_hash"]
        assert (
            payload["input_hash"]
            == action["input_hash"]
            == canonical_content_hash(
                {"agent_call": payload["agent_call"], "request": request}
            )
        )
        if options and role in _WORKERS:
            assert request["skill"] == {
                **{key: version[key] for key in _FIELDS},
                "mode": mode,
            }
            assert payload["skill_trial"] == _activation(version)
            assert version_ref in payload["context_refs"]
            assert version_ref in action["consumes"]
        else:
            assert "skill" not in request and "skill_trial" not in payload
            assert json.dumps(version["markdown"]) not in json.dumps(request)
            assert version_ref not in payload["context_refs"]
    # Only the commitments and version references belong in the run record.
    assert json.dumps(version["markdown"]) not in json.dumps([report, steps])
    return steps


def test_native_baseline_and_trial_share_the_plan_and_can_be_evaluated(candidate):
    library, _, version = candidate
    ref = version["version_ref"]
    base = _run(candidate, "baseline", ["planner", "inspector", "judge"])
    trial = _run(candidate, "trial", ["inspector", "judge"], trial_skill=ref)
    assert base[0]["payload"]["input_hash"] == trial[0]["payload"]["input_hash"]
    saved = library.evaluate(
        ref,
        baseline_run="baseline",
        trial_run="trial",
        split="historical",
        evaluator_id="human:verifier",
        commit=False,
    )
    evaluation = saved["evaluation"]
    assert evaluation["case_hash"] == base[0]["payload"]["input_hash"]
    assert evaluation["backtest"]["passed"] is True
    metrics = evaluation["metrics"]
    assert metrics["decision"] == "pass"
    assert metrics["baseline"]["action_count"] == 7
    assert metrics["trial"]["action_count"] == 5
    assert saved["status"] == "candidate" and saved["current_ref"] is None

    # A second, disjoint pair enables selection. Both workers can then use
    # that exact version, while the coordinator and judge stay unexposed.
    record_run(library.repo, "holdout-base", "other case", seconds=4)
    record_run(library.repo, "holdout-trial", "other case", skill=_activation(version))
    ready = library.evaluate(
        ref,
        baseline_run="holdout-base",
        trial_run="holdout-trial",
        split="holdout",
        evaluator_id="human:verifier",
        commit=False,
    )
    assert ready["status"] == "reusable" and ready["current_ref"] is None
    library.decide(
        "select", ref, actor_id="human:owner", reason_code="validated", commit=False
    )
    _run(
        candidate,
        "selected",
        ["repair_planner", "inspector", "judge"],
        skill_version=ref,
    )


def test_case_identity_excludes_controls_but_paired_workflows_must_match(candidate):
    library, target, version = candidate
    ref = version["version_ref"]
    plans = []
    for name, budget, model in (
        ("base", 3, "m1"),
        ("budget", 4, "m1"),
        ("model", 3, "m2"),
    ):
        run_research_workflow(
            library.repo.path,
            run_id=name,
            task=_TASK,
            target_ids=[target],
            responder=lambda *_: {"action": "stop", "reason": "Test plan controls."},
            max_dispatches=budget,
            responder_id=model,
            trial_skill=None if name == "base" else ref,
        )
        plans.append(ResearchRunLedger(library.repo).history(name)[0]["payload"])
        if name != "base":
            with pytest.raises(ResearchGitError, match="matching controls"):
                library.evaluate(
                    ref,
                    baseline_run="base",
                    trial_run=name,
                    split="holdout",
                    evaluator_id="human:verifier",
                    commit=False,
                )
    assert len({plan["input_hash"] for plan in plans}) == 1
    assert len({plan["output_hash"] for plan in plans}) == 3
    assert library.history("calibrate")["event_count"] == 1


def test_invalid_modes_and_retired_skills_are_rejected_before_dispatch(candidate):
    library, target, version = candidate
    ref = version["version_ref"]
    responder = Mock()

    def denied(run, **options):
        with pytest.raises(ResearchGitError):
            run_research_workflow(
                library.repo.path,
                run_id=run,
                task=_TASK,
                target_ids=[target],
                responder=responder,
                **options,
            )
        responder.assert_not_called()
        assert not ResearchRunLedger(library.repo).history(run)

    denied("candidate", skill_version=ref)
    denied("both", skill_version=ref, trial_skill=ref)
    library.decide(
        "retire", ref, actor_id="human:owner", reason_code="obsolete", commit=False
    )
    denied("retired-trial", trial_skill=ref)
    denied("retired-selection", skill_version=ref)


@pytest.mark.parametrize("video", [False, True])
def test_skill_contracts_only_extend_the_two_worker_inputs(video):
    original = research_workflow_contracts(video=video)
    contracts = research_workflow_contracts(skill=True, video=video)
    for role, contract in contracts["roles"].items():
        schema = contract["input_schema"]
        assert ("skill" in schema["required"]) == (role in _WORKERS)
        assert ("skill" in schema["properties"]) == (role in _WORKERS)
        assert ("video" in schema["required"]) == video
        if role in _WORKERS:
            skill = schema["properties"]["skill"]
            assert set(skill["required"]) == _FIELDS | {"mode"}
            assert skill["additionalProperties"] is False
            assert set(skill["properties"]["mode"]["enum"]) == {"trial", "selected"}
        else:
            assert contract == original["roles"][role]
        plain = original["roles"][role]["input_schema"]
        assert "skill" not in plain["properties"] and "skill" not in plain["required"]
    assert original == research_workflow_contracts(skill=False, video=video)
    assert original == research_workflow_contracts(video=video)
