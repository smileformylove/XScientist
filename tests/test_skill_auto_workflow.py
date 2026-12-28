"""Exercise the automatic Skill path from paired evaluation to usage receipts."""

from __future__ import annotations

import json
import shutil

import pytest
from jsonschema import Draft202012Validator

from ai_scientist.protocol.canonical_json import canonical_content_hash
from ai_scientist.utils.semantic_memory import estimate_text_tokens
from tests.test_research_workflow import _delegate, _repo
from tests.test_skill_distill import reviewed_run
from tests.test_skill_evaluation import record_run
from tests.test_skill_retirement import _select
from tests.test_skill_workflow import _activation
from xscientist import research_cli
from xscientist.research_run import ResearchRunLedger
from xscientist.research_workflow import (
    research_workflow_contracts,
    run_research_workflow,
)
from xscientist.skill_library import SkillLibrary

_DOMAIN = "measurement"
_TASK = "检查 calibration 样本并复核执行结果。"
_WORKERS = {"inspector", "repair_planner"}
requires_git = pytest.mark.skipif(shutil.which("git") is None, reason="Git is required")


def _select_pair(library):
    repo = library.repo
    reviewed_run(repo, "inspect-training")
    record_run(repo, "execute-training", "private training input")
    cases = {"historical": "reference voltage", "holdout": "reference current"}
    for split, task in cases.items():
        record_run(repo, f"baseline-{split}", task, seconds=4)
    selected = {}
    for operation in ("inspect", "execute"):
        name = f"{operation}-calibration"
        version = library.distill(
            f"{operation}-training",
            skill_id=name,
            domain=_DOMAIN,
            producer_id="agent:trainer",
            commit=False,
        )
        ref = version["version_ref"]
        for split, task in cases.items():
            trial = f"{operation}-{split}"
            record_run(repo, trial, task, skill=_activation(version), seconds=2)
            tested = library.evaluate(
                ref,
                baseline_run=f"baseline-{split}",
                trial_run=trial,
                split=split,
                evaluator_id="human:verifier",
                commit=False,
            )
            assert tested["evaluation"]["backtest"]["passed"]
        selected[name] = library.decide(
            "select", ref, actor_id="human:owner", reason_code="validated", commit=False
        )
    return selected


def test_only_eligible_roles_can_receive_optional_automatic_context():
    contracts = research_workflow_contracts(auto_skills=True)["roles"]
    for role, contract in contracts.items():
        schema = contract["input_schema"]
        assert ("skills" in schema["properties"]) == (role in _WORKERS)
        assert "skills" not in schema["required"]
        assert "skill" not in schema["properties"]


@requires_git
def test_selected_skills_are_composed_and_joint_usage_is_inconclusive(
    tmp_path, capsys, monkeypatch
):
    repo = _repo(tmp_path)
    library = SkillLibrary(repo)
    selected = _select_pair(library)
    versions = {item["version_ref"] for item in selected.values()}
    selectors = {item["event_ref"] for item in selected.values()}
    result = library.retrieve(task=_TASK, domain=_DOMAIN)
    assert {item["version_ref"] for item in result["skills"]} == versions
    assert len(result["skills"]) == 2
    assert result["estimated_tokens"] == estimate_text_tokens(
        {"skills": result["skills"]}
    )
    capsys.readouterr()
    flags = ["--repo", str(repo.path), "--json"]
    assert (
        research_cli.main(
            [
                "skill",
                "retrieve",
                "--task",
                _TASK,
                "--domain",
                _DOMAIN,
                "--role",
                "inspector",
                "--limit",
                "2",
                "--budget-tokens",
                "1536",
                *flags,
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["skills"] == result["skills"]

    target = repo.record(
        "evidence", {"summary": "Both samples measure 1.00."}
    ).object_id
    roles = ["repair_planner", "inspector", "judge"]
    routes = iter(
        [
            *(_delegate(role, target) for role in roles),
            {"action": "stop", "reason": "Reviewed the calibration."},
        ]
    )
    requests = []

    def respond(role, prompt, request):
        requests.append((role, prompt, request))
        if role == "coordinator":
            return next(routes)
        if role == "repair_planner":
            return {
                "summary": "Review again.",
                "repairs": ["Check the reference."],
                "source_ids": [target],
            }
        if role == "inspector":
            return {
                "summary": "The values match.",
                "observations": [
                    {"statement": "Both samples measure 1.00.", "source_ids": [target]}
                ],
                "gaps": [],
            }
        return {
            "summary": "Calibration confirmed.",
            "verdict": "sufficient",
            "source_ids": [target],
        }

    monkeypatch.setattr(research_cli, "_workflow_model_responder", lambda _: respond)
    assert (
        research_cli.main(
            [
                "workflow",
                "run",
                "automatic-review",
                "--task",
                _TASK,
                "--target",
                target,
                "--model",
                "offline",
                "--auto-skills",
                _DOMAIN,
                "--max-dispatches",
                "3",
                *flags,
            ]
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "completed"
    assert [r for r, _, _ in requests if r != "coordinator"] == roles
    contracts = research_workflow_contracts(auto_skills=True)["roles"]
    steps = ResearchRunLedger(repo).history("automatic-review")
    plan = steps[0]["payload"]
    assert plan["skill_mode"] == "automatic"
    assert selectors <= set(plan["context_refs"])
    assert not {"skill_trial", "skill_trials"}.intersection(plan)
    activated_at = []
    for (role, prompt, request), step in zip(requests, steps[1:-1], strict=True):
        contract = contracts[role]
        assert prompt == contract["prompt"]
        Draft202012Validator(contract["input_schema"]).validate(request)
        payload = step["payload"]
        action = repo.get(payload["action_ref"])["payload"]
        assert (
            payload["input_hash"]
            == action["input_hash"]
            == canonical_content_hash(
                {"agent_call": payload["agent_call"], "request": request}
            )
        )
        assert "skill" not in request and "skill_trial" not in payload
        if role in _WORKERS:
            activated_at.append(step["object_id"])
            skills = request["skills"]
            assert {item["version_ref"] for item in skills} == versions
            assert all(item["mode"] == "automatic" for item in skills)
            assert sorted(skills, key=lambda x: x["skill_id"]) == sorted(
                result["skills"], key=lambda x: x["skill_id"]
            )
            assert payload["skill_trials"] == [_activation(item) for item in skills]
            assert versions <= set(payload["context_refs"])
            assert versions <= set(action["consumes"])
        else:
            assert "skills" not in request and "skill_trials" not in payload
            assert versions.isdisjoint(payload["context_refs"])
            for item in result["skills"]:
                assert json.dumps(item["markdown"]) not in json.dumps(request)

    usage = report["skill_usage"]
    assert len(usage) == len(versions)
    assert {item["version_ref"] for item in usage} == versions
    for item in usage:
        assert (item["outcome"], item["reason_code"]) == (
            "inconclusive",
            "combined_use",
        )
    receipts = {item["version_ref"]: item["event_ref"] for item in usage}
    for skill in result["skills"]:
        assert json.dumps(skill["markdown"]) not in json.dumps([report, steps])
        version = library.history(skill["skill_id"])["versions"][0]
        (observation,) = version["observations"]
        assert observation["observation_ref"] == receipts[skill["version_ref"]]
        assert observation["activation_refs"] == activated_at
        assert version["health"]["samples"] == 0
        assert version["health"]["inconclusive"] == 1


@requires_git
def test_automatic_mode_without_matches_omits_context_and_activations(tmp_path):
    repo = _repo(tmp_path)
    target = repo.record("evidence", {"summary": "No candidate."}).object_id
    captured = []

    def respond(role, prompt, request):
        captured.append(request)
        if role == "coordinator":
            if len(captured) == 1:
                return _delegate("inspector", target)
            return {"action": "wait", "reason": "Need another sample."}
        return {"summary": "No sample.", "observations": [], "gaps": ["No reference."]}

    report = run_research_workflow(
        repo.path,
        run_id="without-match",
        task="Check a new sample.",
        target_ids=[target],
        responder=respond,
        auto_skills=_DOMAIN,
    )
    assert any(request["role"] == "inspector" for request in captured)
    assert all("skills" not in r and "skill" not in r for r in captured)
    assert not report.get("skill_usage")
    assert all(
        not {"skill_trial", "skill_trials"}.intersection(row["payload"])
        for row in ResearchRunLedger(repo).history("without-match")
    )


@requires_git
def test_single_skill_health_then_selection_changes_before_dispatch(tmp_path):
    repo = _repo(tmp_path)
    library = SkillLibrary(repo)
    original = _select(library)
    target = repo.record("evidence", {"summary": "The reference reads 1.00."}).object_id
    routes = iter(
        [
            _delegate("inspector", target),
            _delegate("judge", target),
            {"action": "stop", "reason": "Calibration confirmed."},
        ]
    )
    activated = []

    def review(role, _prompt, request):
        if role == "coordinator":
            return next(routes)
        if role == "inspector":
            activated.extend(request["skills"])
            return {
                "summary": "The reference matches.",
                "observations": [
                    {"statement": "The reference reads 1.00.", "source_ids": [target]}
                ],
                "gaps": [],
            }
        return {
            "summary": "Confirmed.",
            "verdict": "sufficient",
            "source_ids": [target],
        }

    first = run_research_workflow(
        repo.path,
        run_id="single",
        task=_TASK,
        target_ids=[target],
        responder=review,
        auto_skills=_DOMAIN,
        max_dispatches=2,
    )
    assert first["status"] == "completed"
    (skill,) = activated
    assert skill["mode"] == "automatic" and skill["version_ref"] == original
    step = ResearchRunLedger(repo).history("single")[2]["payload"]
    assert step["skill_trial"] == _activation(skill) and "skill_trials" not in step
    (usage,) = first["skill_usage"]
    assert usage["version_ref"] == original
    assert (usage["outcome"], usage["reason_code"]) == (
        "success",
        "reviewed_completion",
    )
    (before,) = first["skill_retrieval"]["inspector"]["matches"]
    (after,) = library.retrieve(task=_TASK, domain=_DOMAIN)["matches"]
    assert before["samples"] == 0
    assert (after["version_ref"], after["samples"], after["failures"]) == (
        original,
        1,
        0,
    )
    assert after["score"] > before["score"] and "successful_use" in after["reasons"]

    # Prepare another reusable version without changing the current selection.
    record_run(repo, "new-training", "Second training case.")
    replacement = library.distill(
        "new-training",
        skill_id="calibrate",
        domain=_DOMAIN,
        producer_id="agent:trainer",
        parent_ref=original,
        commit=False,
    )
    new_ref = replacement["version_ref"]
    for split in ("historical", "holdout"):
        trial = f"replacement-{split}"
        record_run(repo, trial, split, skill=_activation(replacement))
        library.evaluate(
            new_ref,
            baseline_run=f"base-{split}",
            trial_run=trial,
            split=split,
            evaluator_id="human:auditor",
            commit=False,
        )

    dispatched = []

    def change_selection(role, _prompt, request):
        dispatched.append(role)
        if len(dispatched) == 1:
            library.decide(
                "retire",
                original,
                actor_id="human:owner",
                reason_code="superseded",
                commit=False,
            )
            library.decide(
                "select",
                new_ref,
                actor_id="human:owner",
                reason_code="validated",
                commit=False,
            )
            return _delegate("inspector", target)
        return {"action": "wait", "reason": "Selection changed."}

    second = run_research_workflow(
        repo.path,
        run_id="selection-changed",
        task="Check calibration on another meter.",
        target_ids=[target],
        responder=change_selection,
        auto_skills=_DOMAIN,
        max_dispatches=1,
    )
    assert second["status"] == "waiting" and second["skill_usage"] == []
    assert dispatched == ["coordinator", "coordinator"]
    (pin,) = second["skill_retrieval"]["inspector"]["matches"]
    assert pin["version_ref"] == original
    steps = ResearchRunLedger(repo).history("selection-changed")
    assert pin["selection_ref"] in steps[0]["payload"]["context_refs"]
    blocked = steps[2]["payload"]
    assert blocked["step_type"] == "inspect" and blocked["status"] == "failed"
    assert blocked["error_code"] == "workflow_context_unusable"
    assert blocked["action_ref"] is None and "agent_call" not in blocked
    assert not {"skill_trial", "skill_trials"}.intersection(blocked)
    assert {original, new_ref}.isdisjoint(blocked["context_refs"])

    history = library.history("calibrate")
    assert history["current_ref"] == new_ref
    old, new = history["versions"]
    assert old["health"] == usage["health"]
    assert len(old["observations"]) == 1 and not new["observations"]
    assert new["health"]["samples"] == 0
