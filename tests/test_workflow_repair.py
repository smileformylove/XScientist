"""A bounded coordinator repair never turns a target object into a step."""

import json
import shutil
from copy import deepcopy

import pytest
from jsonschema import Draft202012Validator

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from ai_scientist.protocol.schemas import schema_validator
from tests.test_research_workflow import _delegate, _repo
from tests.test_skill_retirement import _select
from xscientist import research_cli
from xscientist.research_actions import ResearchActionLedger
from xscientist.research_git import ResearchGitError
from xscientist.research_run import ResearchRunLedger
from xscientist.research_workflow import (
    _result,
    research_workflow_contracts,
    run_research_workflow,
)
from xscientist.skill_health import _verify_terminal_decisions
from xscientist.skill_library import SkillLibrary

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="Git is required")


@pytest.fixture()
def study(tmp_path):
    repo = _repo(tmp_path)
    target = repo.record(
        "evidence", {"summary": "Reference and repeat agree."}
    ).object_id
    return repo, target


def _run(study, responder, **options):
    repo, target = study
    return run_research_workflow(
        repo.path,
        run_id="review",
        task="Review the repeat measurement.",
        target_ids=[target],
        responder=responder,
        **options,
    )


def _bad_handoff(target):
    return {
        **_delegate("inspector", target),
        "reason": "rejected-output-canary",
        "basis_step_refs": [target],
    }


def test_default_rejects_target_as_first_step_and_exposes_only_a_code(study):
    repo, target = study
    requests = []

    def respond(role, prompt, request):
        requests.append((role, prompt, request))
        return _bad_handoff(target)

    report = _run(study, respond)
    assert report["status"] == "blocked"
    ((role, prompt, request),) = requests
    assert role == "coordinator" and "available_step_refs" in prompt
    assert request["available_targets"] == [target]
    assert request["recent"] == request["available_step_refs"] == []
    assert "Omit basis_step_refs" in request["assignment"]
    assert "repair" not in request
    assert report["calls"][0]["response_issue"] == "source_scope"
    _, failed, _ = ResearchRunLedger(repo).history("review")
    assert failed["payload"]["response_issue"] == "source_scope"
    assert "rejected-output-canary" not in json.dumps([report, failed])
    legacy = dict(request)
    del legacy["available_step_refs"]
    schema_validator("research_agent_workflow").validate(legacy)
    contracts = research_workflow_contracts()["roles"]
    Draft202012Validator(contracts[role]["input_schema"]).validate(legacy)
    for worker in ("planner", "inspector", "judge", "repair_planner"):
        assert {"repair", "available_step_refs"}.isdisjoint(
            contracts[worker]["input_schema"]["properties"]
        )
    # A forged hint must not expand the independently reconstructed allowlist.
    with pytest.raises(ValueError, match="visible run history"):
        _result(
            role,
            _bad_handoff(target),
            dict(request, available_step_refs=[target]),
            contracts[role]["output_schema"],
        )


def test_cli_repair_reuses_context_and_commits_both_attempts(
    study, monkeypatch, capsys
):
    repo, target = study
    requests = []

    def respond(role, prompt, request):
        requests.append(request)
        if len(requests) == 1:
            return json.dumps(_bad_handoff(target))
        if role == "judge":
            return {
                "summary": "Reviewed.",
                "verdict": "sufficient",
                "source_ids": [target],
            }
        if len(requests) == 2:
            return _delegate("judge", target)
        return {
            "action": "stop",
            "reason": "Judgment complete.",
            "basis_step_refs": request["available_step_refs"],
        }

    monkeypatch.setattr(research_cli, "_workflow_model_responder", lambda _: respond)
    assert (
        research_cli.main(
            [
                "workflow",
                "run",
                "review",
                "--repo",
                str(repo.path),
                "--task",
                "Check the reading.",
                "--target",
                target,
                "--model",
                "local",
                "--auto-repair",
                "--max-dispatches",
                "1",
                "--json",
            ]
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "completed" and report["repairs_used"] == 1
    first, second, worker, last = requests
    for request in requests:
        schema_validator("research_agent_workflow").validate(request)
    assert second["repair"]["issue"] == "source_scope"
    assert "basis_step_refs" in second["repair"]["instruction"]
    assert {k: v for k, v in second.items() if k != "repair"} == first
    assert "repair" not in worker and "repair" not in last
    assert first["remaining_dispatches"] == 1 and last["remaining_dispatches"] == 0
    failed, fixed, judge, stop = report["calls"]
    assert failed["result"] is None and failed["status"] == "failed"
    assert fixed["repair_of"] == failed["step_ref"]
    assert (
        last["available_step_refs"]
        == stop["result"]["basis_step_refs"]
        == [judge["step_ref"]]
    )
    rows = ResearchRunLedger(repo).history("review")
    assert len(rows) == 6
    assert "rejected-output-canary" not in json.dumps([requests, report, rows])
    failure, repair = (row["payload"] for row in rows[1:3])
    assert failure["output_hash"] == digest({"response_issue": "source_scope"})
    assert repair["agent_call"] == {
        **failure["agent_call"],
        "repair_of": failed["step_ref"],
    }
    assert set(repair["context_refs"]) == {first["context_ref"], failed["step_ref"]}
    for request, entry, row in zip(requests, report["calls"], rows[1:-1], strict=True):
        step = row["payload"]
        action = ResearchActionLedger(repo).current(entry["action_id"])["payload"]
        assert (
            step["input_hash"]
            == action["input_hash"]
            == digest({"agent_call": step["agent_call"], "request": request})
        )
        assert step["output_hash"] == action["output_hash"]
    assert (
        repo.get(repair["action_ref"])["payload"]["parent_action_id"]
        == failed["action_id"]
    )


@pytest.mark.parametrize(
    ("response", "code"),
    [
        ('{"missing":', "invalid_json"),
        ({"action": "delegate", "role": "planner"}, "missing_fields"),
        (
            {"action": "wait", "reason": "Checking.", "basis_step_refs": []},
            "source_scope",
        ),
        (
            {"action": "wait", "reason": "Need input.", "unexpected": True},
            "unexpected_fields",
        ),
    ],
)
def test_retry_is_bounded_and_revalidated(study, response, code):
    repo, target = study
    calls = []

    def respond(_role, _prompt, request):
        calls.append(request)
        return response if len(calls) == 1 else _bad_handoff(target)

    report = _run(study, respond, auto_repair=True)
    assert report["status"] == "blocked" and len(calls) == 2
    assert calls[1]["repair"]["issue"] == code
    assert [row["response_issue"] for row in report["calls"]] == [code, "source_scope"]


@pytest.mark.parametrize(
    "case", ["private", "outside", "provider", "oversize", "premature-stop"]
)
def test_no_repair_for_private_out_of_scope_or_operational_failures(study, case):
    repo, target = study

    def respond(*_):
        if case == "provider":
            raise RuntimeError("unavailable")
        if case == "outside":
            return _delegate("inspector", "rso-0000000000000000")
        if case == "oversize":
            return "x" * 20001
        if case == "premature-stop":
            return {"action": "stop", "reason": "Finished."}
        return {
            "action": "wait",
            "reason": "Email sensitive@example.org",
            "extra": True,
        }

    report = _run(study, respond, auto_repair=True)
    assert report["status"] == "blocked" and len(report["calls"]) == 1
    assert report["repairs_used"] == 0
    assert "sensitive@example.org" not in json.dumps(report)


def test_repair_grant_never_resets_or_raises_dispatch_limit(study):
    repo, target = study
    turns = iter(["{", _delegate("judge", target), "{"])

    def respond(role, _prompt, _request):
        if role == "judge":
            return {
                "summary": "Reviewed.",
                "verdict": "sufficient",
                "source_ids": [target],
            }
        return next(turns)

    report = _run(study, respond, auto_repair=True, max_dispatches=1)
    assert report["status"] == "blocked" and report["repairs_used"] == 1
    assert (
        len(report["calls"]) == 4
        and report["calls"][-1]["response_issue"] == "invalid_json"
    )


def test_repaired_choice_cannot_bypass_dispatch_limit(study):
    repo, target = study
    turns = iter([_delegate("judge", target), "{", _delegate("inspector", target)])

    def respond(role, _prompt, _request):
        if role == "judge":
            return {
                "summary": "Missing reference.",
                "verdict": "needs_evidence",
                "source_ids": [target],
            }
        return next(turns)

    report = _run(study, respond, auto_repair=True, max_dispatches=1)
    assert report["status"] == "blocked"
    assert (
        repo.get(report["terminal_step_ref"])["payload"]["error_code"]
        == "workflow_dispatch_limit"
    )
    assert [c["role"] for c in report["calls"]] == [
        "coordinator",
        "judge",
        "coordinator",
        "coordinator",
    ]


def test_repair_at_stop_preserves_skill_review_without_attributing_failure(study):
    repo, target = study
    library = SkillLibrary(repo)
    ref = _select(library)
    choices = iter(
        [
            _delegate("inspector", target),
            _delegate("judge", target),
            "{",
            {"action": "stop", "reason": "Judged."},
        ]
    )

    def respond(role, _prompt, _request):
        if role == "inspector":
            return {
                "summary": "Readings match.",
                "observations": [{"statement": "Equal.", "source_ids": [target]}],
                "gaps": [],
            }
        if role == "judge":
            return {
                "summary": "Reviewed.",
                "verdict": "sufficient",
                "source_ids": [target],
            }
        return next(choices)

    report = _run(study, respond, auto_repair=True, max_dispatches=2, skill_version=ref)
    assert report["status"] == "completed"
    (usage,) = report["skill_usage"]
    assert usage["outcome"] == "inconclusive" and usage["event_ref"]
    assert not library.history("calibrate")["pending_runs"]
    steps = ResearchRunLedger(repo).history("review")
    forged = deepcopy(steps)
    forged[-2]["payload"]["agent_call"]["repair_of"] = steps[-4]["object_id"]
    with pytest.raises(ResearchGitError, match="unbound coordinator repair"):
        _verify_terminal_decisions(forged, required=True)
    forged = deepcopy(steps)
    forged[-4]["payload"]["workflow_decision"]["decision"] = "needs_evidence"
    with pytest.raises(ResearchGitError, match="disagrees with the final judgment"):
        _verify_terminal_decisions(forged, required=True)


def test_valid_coordinator_never_uses_an_extra_call(study):
    report = _run(
        study,
        lambda *_: {"action": "wait", "reason": "Need a reference."},
        auto_repair=True,
    )
    assert report["status"] == "waiting" and report["repairs_used"] == 0
    assert len(report["calls"]) == 1 and "repair_of" not in report["calls"][0]


def test_strict_auto_repair_flag_precedes_plan(study):
    with pytest.raises(ResearchGitError, match="auto_repair"):
        _run(study, lambda *_: None, auto_repair=1)
    assert ResearchRunLedger(study[0]).history("review") == []
