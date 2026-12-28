"""Measured role scope, quarantined assertions and independent review receipts."""

from copy import deepcopy
import json

import pytest
from jsonschema import Draft202012Validator

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from tests.test_research_workflow import _delegate
from tests.test_workflow_comparison import study, _run, _judgment, KEYS, IRIS
from xscientist.research_actions import ResearchActionLedger
from xscientist.research_run import ResearchRunLedger, build_research_run_goal_view
from xscientist.research_workflow import research_workflow_contracts, _result
from xscientist.workflow_comparison import _project
from xscientist.workflow_decoding import workflow_response_format
from xscientist.workflow_scope import check_scope

SOURCE = "rso-0123456789abcdef"


def _inspection(source, text, **claim):
    return {
        "summary": "Reviewed.",
        "observations": [{"statement": text, "source_ids": [source]}],
        "gaps": [],
        **({"accuracy_claim": {"source_id": source, **claim}} if claim else {}),
    }


@pytest.mark.parametrize(
    ("statement", "checked", "conflict"),
    [
        (
            "Candidate 95.33%, baseline 33.33%, difference 62.00 percentage points.",
            ["baseline", "candidate", "difference"],
            [],
        ),
        ("The baseline is lower than the candidate.", ["direction"], []),
        ("The candidate is lower than the baseline.", ["direction"], ["direction"]),
        ("The candidate accuracy was 85%.", ["candidate"], ["candidate"]),
        ("Gap is -62 percentage points.", ["difference"], ["difference"]),
        ("p = 1e-4", ["p_value"], ["p_value"]),
        ("Inference: mcnemar_exact_two_sided", ["inference"], ["inference"]),
        ("Is the candidate lower than the baseline?", [], []),
        ("The candidate is not lower than the baseline.", [], []),
        ("If the candidate is lower than the baseline, validate the split.", [], []),
        ("A lower threshold is reasonable. No significance test is available.", [], []),
        ("Another study reported 71% accuracy.", [], []),
        ("p = 1e" + "9" * 320, [], []),
    ],
)
def test_explicit_assertions_only(statement, checked, conflict):
    measured = {"source_id": SOURCE, **_project(IRIS, KEYS, False)}
    output = _inspection(SOURCE, statement)
    result = check_scope("inspector", {"source_id": SOURCE}, measured, output, [])
    assert result["checked_fields"] == checked and result["conflict_fields"] == conflict
    assert result["decision"] == (
        "quarantined" if conflict else "consistent" if checked else "unassessed"
    )
    output["observations"][0]["source_ids"].append("rso-aaaaaaaaaaaaaaaa")
    assert (
        check_scope("inspector", {"source_id": SOURCE}, measured, output, [])[
            "decision"
        ]
        == "unassessed"
    )


def test_conflicts_across_roles_pinned_scope_repair_and_native_receipts(study):
    repo, source, _ = study
    run = "scope-and-repair"
    roles = ["planner", "inspector", "repair_planner", "judge"]
    routes = iter(
        [*(_delegate(r, source) for r in roles), {"action": "stop", "reason": "Done."}]
    )
    requests = []

    def respond(role, prompt, req):
        requests.append(deepcopy(req))
        # A responder cannot mutate this or any future call's host pin.
        req["task_scope"]["inference"] = "mcnemar_exact_two_sided"
        if role == "coordinator":
            return next(routes)
        if role == "planner":
            return {
                "summary": "Disputed plan.",
                "steps": ["Check data."],
                "success_criteria": "Checked.",
                "accuracy_claim": {"source_id": source, "direction": "lower"},
            }
        if role == "inspector":
            return _inspection(source, "Candidate 72%.", baseline=50, difference=22)
        if role == "repair_planner":
            return {
                "summary": "Review.",
                "repairs": ["Check again."],
                "source_ids": [source],
                "accuracy_claim": {
                    "source_id": source,
                    "inference": "mcnemar_exact_two_sided",
                    "p_value": 0.04,
                },
            }
        if "measurement_repair" not in req:
            return _judgment(req["measurement"], direction="lower")
        return _judgment(req["measurement"])

    report = _run(study, run, respond, auto_repair=True)
    assert report["status"] == "completed" and report["repairs_used"] == 1
    assert not report["unresolved_conflicts"] and len(report["calls"]) == 10
    scope = report["task_scope"]
    assert scope == {
        "source_id": source,
        "source_content_hash": repo.get(source)["content_hash"],
        "candidate_metric": KEYS[0],
        "baseline_metric": KEYS[1],
        "task_hash": digest(requests[0]["task"]),
        "target_ids_hash": digest([source]),
        "measurement_hash": digest(requests[7]["measurement"]),
        "inference": "descriptive_only",
    }
    assert all(x["task_scope"] == scope for x in requests)
    assert all(
        "Disputed plan." not in json.dumps(x) and "Candidate 72%" not in json.dumps(x)
        for x in requests
    )
    contracts = research_workflow_contracts(compare_accuracy=True)["roles"]
    for req in requests:
        Draft202012Validator(contracts[req["role"]]["input_schema"]).validate(req)
    assert [x["role"] for x in requests[6]["scope_conflicts"]] == roles[:3]
    assert [x["fields"] for x in requests[6]["scope_conflicts"]] == [
        ["direction"],
        ["baseline", "candidate", "difference"],
        ["inference", "p_value"],
    ]
    assert all(x["recent"] == [] and "scope_conflicts" not in x for x in requests[7:9])
    assert {
        k: v for k, v in requests[8].items() if k != "measurement_repair"
    } == requests[7]
    assert "scope_conflicts" not in requests[-1]
    assert "scope_check" not in report["calls"][7]
    verified = report["calls"][8]["scope_check"]
    assert verified["decision"] == "verified" and verified["resolved_step_refs"] == [
        c["step_ref"] for c in report["calls"][1:6:2]
    ]
    rows = ResearchRunLedger(repo).history(run)
    for req, call, step in zip(requests, report["calls"], rows[1:-1], strict=True):
        stored = step["payload"]
        assert stored.get("scope_check") == call.get("scope_check")
        if "scope_check" in call:
            assert call["scope_check"]["scope_hash"] == digest(scope)
        action = ResearchActionLedger(repo).current(call["action_id"])
        assert (
            stored["input_hash"]
            == action["payload"]["input_hash"]
            == digest({"agent_call": stored["agent_call"], "request": req})
        )
        assert all(
            x["step_ref"] in stored["context_refs"]
            for x in req.get("scope_conflicts", [])
        )
    goal = json.dumps(build_research_run_goal_view(repo, run))
    assert "quarantined" in goal and "Disputed plan" not in goal


def test_quarantine_survives_coordinator_repair_and_wait_without_false_resolution(
    study,
):
    _, source, _ = study
    seen = []

    def respond(role, prompt, req):
        seen.append(req)
        if role == "inspector":
            return _inspection(source, "The candidate was lower than the baseline.")
        if len(seen) == 1:
            return _delegate("inspector", source)
        if "repair" not in req:
            return {"action": "wait"}
        return {"action": "wait", "reason": "Check the source."}

    report = _run(study, "waiting-after-conflict", respond, auto_repair=True)
    assert report["status"] == "waiting" and "comparison" not in report
    assert (
        seen[2]["scope_conflicts"]
        == seen[3]["scope_conflicts"]
        == report["unresolved_conflicts"]
    )
    assert seen[3]["task_scope"] == seen[0]["task_scope"]
    assert not seen[3]["recent"] and seen[3]["available_step_refs"] == []


def test_claim_provenance_and_distinct_grammars():
    req = {
        "role": "inspector",
        "context": {
            "sources": [{"object_id": SOURCE}, {"object_id": "rso-aaaaaaaaaaaaaaaa"}]
        },
        "task_scope": {"source_id": SOURCE},
        "recent": [],
    }
    schema = research_workflow_contracts(compare_accuracy=True)["roles"]["inspector"][
        "output_schema"
    ]
    orig = deepcopy(req)
    grammar = workflow_response_format("inspector", req)["json_schema"]["schema"]
    assert (
        "accuracy_claim"
        not in research_workflow_contracts()["roles"]["inspector"]["output_schema"][
            "properties"
        ]
    )
    valid = _inspection(SOURCE, "Inspected.", candidate=95.33)
    Draft202012Validator(grammar).validate(valid)
    assert _result("inspector", valid, req, schema) == valid
    valid["accuracy_claim"]["source_id"] = "rso-aaaaaaaaaaaaaaaa"
    assert not Draft202012Validator(grammar).is_valid(valid)
    with pytest.raises(ValueError):
        _result("inspector", valid, req, schema)
    assert req == orig


@pytest.mark.parametrize("provider", ["ollama", "openai_compat"])
@pytest.mark.parametrize("paired", [True, False])
@pytest.mark.parametrize("role", ["inspector", "repair_planner", "planner"])
def test_generation_claim_p_value_requires_paired_scope(provider, paired, role):
    req = {
        "role": role,
        "context": {"sources": [{"object_id": SOURCE}]},
        "task_scope": {
            "source_id": SOURCE,
            "inference": "mcnemar_exact_two_sided" if paired else "descriptive_only",
        },
    }
    schema = workflow_response_format(role, req, provider=provider)["json_schema"][
        "schema"
    ]
    if provider != "ollama":
        schema = schema["properties"]["result"]
    claim = schema["properties"]["accuracy_claim"]
    if provider != "ollama":
        claim = claim["anyOf"][0]
    assert ("p_value" in claim["properties"]) == paired
    data = {
        "source_id": SOURCE,
        "candidate": 95.33,
        "baseline": 33.33,
        "difference": 62,
        "direction": "higher",
        "inference": req["task_scope"]["inference"],
    }
    if paired:
        data["p_value"] = 0.05
    validator = Draft202012Validator(claim)
    validator.validate(data)
    assert not validator.is_valid({**data, "p_value": 0})
    if not paired:
        assert not validator.is_valid({**data, "p_value": 0.02})
        assert not validator.is_valid({**data, "p_value": None})
