from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from ai_scientist.protocol.canonical_json import canonical_content_hash
from xscientist import research_cli
from xscientist.research_actions import ResearchActionLedger
from xscientist.research_git import ResearchGitError
from xscientist.research_run import ResearchRunLedger, summarize_research_run
from xscientist.research_vcs import ResearchRepository
from xscientist.research_workflow import (
    research_workflow_contracts,
    run_research_workflow,
)

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="Git is required")


def _repo(tmp_path: Path) -> ResearchRepository:
    return ResearchRepository.init(
        tmp_path / "study",
        question="Does the repeated measurement support the result?",
        git_user_name="Workflow Test",
        git_user_email="workflow@example.invalid",
    )


def _delegate(role: str, target: str) -> dict:
    return {
        "action": "delegate",
        "role": role,
        "target_ids": [target],
        "assignment": "Review the calibration value.",
    }


@pytest.mark.parametrize("video", [False, True])
def test_judge_requires_evidence_for_inference_in_each_mode(video):
    roles = research_workflow_contracts(video=video)["roles"]
    prompt = roles["judge"]["prompt"]
    assert "requested values, difference and units" in prompt
    assert "significance language only when a cited source reports" in prompt
    assert "statistical test" in prompt
    assert "identify the evidence gap" in prompt
    assert roles["judge"]["prompt_hash"] == canonical_content_hash(prompt)


def test_cli_replans_with_validated_asset_and_role_handoffs(
    tmp_path, monkeypatch, capsys
):
    repo = _repo(tmp_path)
    baseline = repo.record(
        "evidence", {"summary": "The baseline has a calibration error."}
    )
    repeat = repo.record("evidence", {"summary": "The repeat matches the reference."})
    supporting = repo.record(
        "evidence",
        {"summary": "The calibration value was 1.00 in the repeat."},
        state="completed",
        relations=[{"type": "supports", "target": repeat.object_id}],
    )
    outside = repo.record("evidence", {"summary": "Unrelated project record."})
    routes = iter(
        [
            _delegate("planner", baseline.object_id),
            _delegate("inspector", baseline.object_id),
            _delegate("repair_planner", baseline.object_id),
            _delegate("inspector", repeat.object_id),
            _delegate("judge", repeat.object_id),
            {"action": "stop", "reason": "The repeat answers the review question."},
        ]
    )
    received = []
    contracts = research_workflow_contracts()["roles"]

    def respond(role, prompt, request):
        received.append((role, prompt, request))
        assert prompt == contracts[role]["prompt"]
        Draft202012Validator(contracts[role]["input_schema"]).validate(request)
        sources = {
            source["object_id"]: source for source in request["context"]["sources"]
        }
        assert outside.object_id not in sources
        if role == "coordinator":
            choice = next(routes)
            if request["recent"]:
                latest = request["recent"][-1]
                choice["basis_step_refs"] = [latest["step_ref"]]
                choice.setdefault("reason", "Use the latest handoff.")
                if latest["role"] == "repair_planner":
                    assert choice["role"] == latest["result"]["handoff"]["next_role"]
            return choice
        assert request["target_ids"] == request["available_targets"]
        if role == "planner":
            return {
                "summary": "Check calibration first.",
                "steps": ["Inspect the calibration measurement."],
                "success_criteria": "Find a repeat with the reference value.",
            }
        if role == "repair_planner":
            assert request["recent"][-1]["status"] == "failed"
            assert "result" not in request["recent"][-1]
            return {
                "summary": "Check the repeat separately.",
                "repairs": ["Use the alternate recorded repeat."],
                "source_ids": [baseline.object_id],
                "handoff": {
                    "next_role": "inspector",
                    "reason": "Inspect the repeat in a new assignment.",
                    "missing_inputs": ["Repeat calibration value"],
                },
            }
        if role == "inspector" and request["target_ids"] == [baseline.object_id]:
            assert request["recent"][-1]["result"]["success_criteria"]
            return {
                "summary": "An out-of-context citation must be rejected.",
                "observations": [
                    {"statement": "Unknown value.", "source_ids": [outside.object_id]}
                ],
                "gaps": [],
            }
        assert baseline.object_id not in sources
        assert all(
            item["target_ids"] == [repeat.object_id] for item in request["recent"]
        )
        asset = sources[supporting.object_id]
        assert asset["content_hash"] == repo.get(supporting.object_id)["content_hash"]
        assert "calibration value" in asset["evidence_slice"]
        assert asset["evidence_locator"] == "summary"
        if role == "judge":
            assert request["recent"][-1]["role"] == "inspector"
            return {
                "summary": "The repeat is sufficient.",
                "verdict": "sufficient",
                "source_ids": [supporting.object_id],
            }
        return {
            "summary": "The recorded repeat matches the reference.",
            "observations": [
                {
                    "statement": "Repeat value was 1.00.",
                    "source_ids": [supporting.object_id],
                }
            ],
            "gaps": [],
        }

    monkeypatch.setattr(
        research_cli, "_workflow_model_responder", lambda model: respond
    )
    assert research_cli.main(["workflow", "contracts", "--role", "inspector"]) == 0
    assert json.loads(capsys.readouterr().out) == contracts["inspector"]
    assert (
        research_cli.main(
            [
                "workflow",
                "run",
                "review-1",
                "--repo",
                str(repo.path),
                "--target",
                baseline.object_id,
                "--target",
                repeat.object_id,
                "--task",
                "Review the repeat calibration.",
                "--model",
                "fake",
                "--max-dispatches",
                "5",
                "--json",
            ]
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "completed"
    assert report["scientific_promotion_allowed"] is False
    assert received[-1][2]["recent"][-1]["result"]["verdict"] == "sufficient"
    assert report["calls"][-1]["result"]["basis_step_refs"] == [
        report["calls"][-2]["step_ref"]
    ]
    judge_input = received[-2][2]
    recent = judge_input["recent"][-1]
    validator = Draft202012Validator(contracts["judge"]["input_schema"])
    assert not validator.is_valid(
        {**judge_input, "recent": [{**recent, "role": "planner"}]}
    )
    assert not validator.is_valid(
        {**judge_input, "recent": [{**recent, "status": "failed"}]}
    )
    assert [
        entry["role"] for entry in report["calls"] if entry["role"] != "coordinator"
    ] == [
        "planner",
        "inspector",
        "repair_planner",
        "inspector",
        "judge",
    ]
    rows = ResearchRunLedger(repo).history("review-1")
    assert rows[4]["payload"]["error_code"] == "workflow_invalid_response"
    assert "calibration value" not in json.dumps(rows)
    assert summarize_research_run(repo, "review-1")["attention_required"] is False
    for call, (role, prompt, request), row in zip(
        report["calls"], received, rows[1:-1]
    ):
        receipt = row["payload"]
        handoff_refs = [entry["step_ref"] for entry in request["recent"]]
        assert receipt["agent_call"] == {
            "role": role,
            "contract_hash": contracts[role]["contract_hash"],
            "prompt_hash": canonical_content_hash(prompt),
            "context_hash": repo.get(call["context_ref"])["payload"]["context_hash"],
            "handoff_step_refs": handoff_refs,
        }
        assert receipt["input_hash"] == canonical_content_hash(
            {
                "agent_call": receipt["agent_call"],
                "request": request,
            }
        )
        assert set(receipt["context_refs"]) == {call["context_ref"], *handoff_refs}
        assert receipt["output_hash"] == (
            canonical_content_hash(call["result"]) if call["result"] else None
        )
    actions = ResearchActionLedger(repo)
    assert actions.current(report["calls"][1]["action_id"])["payload"][
        "parent_action_id"
    ] == (report["calls"][0]["action_id"])
    assert repo.context(target_ids=[repeat.object_id])["context_chain"]["depth"] == 0


def test_host_guards_target_scope_budget_and_run_reuse(tmp_path):
    repo = _repo(tmp_path)
    target = repo.record("evidence", {"summary": "A known source."}).object_id
    outside = repo.record("evidence", {"summary": "Another source."}).object_id
    roles = []

    def outside_scope(role, _prompt, _request):
        roles.append(role)
        return _delegate("planner", outside)

    report = run_research_workflow(
        repo.path,
        run_id="outside",
        task="Check the source.",
        target_ids=[target],
        responder=outside_scope,
    )
    assert report["status"] == "blocked"
    assert roles == ["coordinator"]
    with pytest.raises(ResearchGitError, match="already exists"):
        run_research_workflow(
            repo.path,
            run_id=" outside ",
            task="Check the source.",
            target_ids=[target],
            responder=outside_scope,
        )
    assert roles == ["coordinator"]

    def over_budget(role, _prompt, _request):
        roles.append(role)
        if role == "coordinator":
            return _delegate("planner", target)
        return {
            "summary": "Inspect the source.",
            "steps": ["Read it."],
            "success_criteria": "Cite the source.",
        }

    report = run_research_workflow(
        repo.path,
        run_id="one",
        task="Check the source.",
        target_ids=[target],
        responder=over_budget,
        max_dispatches=1,
    )
    assert report["status"] == "blocked"
    assert roles[1:] == ["coordinator", "planner", "coordinator"]
    assert (
        repo.get(report["terminal_step_ref"])["payload"]["error_code"]
        == "workflow_dispatch_limit"
    )


def test_coordinator_cannot_reference_an_unseen_handoff(tmp_path):
    repo = _repo(tmp_path)
    target = repo.record("evidence", {"summary": "A known source."}).object_id
    report = run_research_workflow(
        repo.path,
        run_id="unseen-handoff",
        task="Check the source.",
        target_ids=[target],
        responder=lambda *_: {
            "action": "wait",
            "reason": "Request a second measurement.",
            "basis_step_refs": [target],
        },
    )
    assert report["status"] == "blocked"
    assert report["calls"][0]["summary"] == "workflow_invalid_response"
