"""The optional provider grammar does not replace scientific validation."""

import json
from copy import deepcopy
from types import SimpleNamespace

import pytest
from jsonschema import Draft202012Validator

from tests.test_workflow_comparison import IRIS, KEYS, PAIRED, _judgment
from xscientist.research_cli import _workflow_model_responder
from xscientist.research_git import ResearchGitError
from xscientist.research_workflow import _result, research_workflow_contracts
from xscientist.workflow_comparison import _project
from xscientist.workflow_decoding import workflow_response_format, resolve_paired_test
from ai_scientist.protocol.canonical_json import canonical_content_hash as digest

SOURCE = "rso-0123456789abcdef"
STEP = "rso-fedcba9876543210"


def _request(role):
    return {
        "role": role,
        "context": {
            "sources": [
                {
                    "object_id": SOURCE,
                    "role": "target",
                    "kind": "evidence",
                    "state": "verified",
                }
            ]
        },
        "remaining_dispatches": 2,
        "recent": [],
        "target_ids": [SOURCE],
        "available_targets": [SOURCE],
    }


def _validator(request):
    original = deepcopy(request)
    result = workflow_response_format(request["role"], request)
    assert request == original
    schema = result["json_schema"]["schema"]
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def test_live_targets_routes_and_stop():
    req = _request("coordinator")
    gate = _validator(req)
    choice = {
        "action": "delegate",
        "role": "judge",
        "assignment": "Check.",
        "target_ids": [SOURCE],
    }
    gate.validate(choice)
    assert not gate.is_valid({**choice, "target_ids": [STEP]})
    assert not gate.is_valid({**choice, "basis_step_refs": [SOURCE], "reason": "Here."})
    stop = {"action": "stop", "reason": "Done."}
    assert not gate.is_valid(stop)
    gate.validate({"action": "wait", "reason": "Evidence?"})
    req.update(
        available_step_refs=[STEP],
        recent=[{"role": "judge", "result": {"verdict": "sufficient"}}],
    )
    _validator(req).validate(
        {**choice, "basis_step_refs": [STEP], "reason": "Prior review."}
    )
    req["remaining_dispatches"] = 0
    _validator(req).validate(stop)
    assert not _validator(req).is_valid({**choice, "reason": "Retry."})


@pytest.mark.parametrize("paired", [True, False])
def test_judge_constraints_preserve_negative_choices_and_check_values(paired):
    req = _request("judge")
    req["task_scope"] = {}
    req["measurement"] = {
        "source_id": SOURCE,
        **_project(PAIRED if paired else IRIS, KEYS, paired),
    }
    gate = _validator(req)
    valid = _judgment(req["measurement"])
    del valid["summary"]
    gate.validate(valid)
    for verdict in ("needs_evidence", "needs_repair"):
        negative = {"verdict": verdict, "summary": "Unsupported.", "source_ids": []}
        gate.validate(negative)
        assert not gate.is_valid({**negative, "comparison": valid["comparison"]})
    misplaced = deepcopy(valid)
    misplaced["direction"] = misplaced["comparison"].pop("direction")
    assert not gate.is_valid(misplaced)
    unsupported = deepcopy(valid)
    if paired:
        del unsupported["comparison"]["p_value"]
    else:
        unsupported["comparison"]["p_value"] = 0.01
    assert not gate.is_valid(unsupported)
    valid["comparison"]["direction"] = "lower"
    gate.validate(valid)
    with pytest.raises(ValueError):
        _result(
            "judge",
            valid,
            req,
            research_workflow_contracts(compare_accuracy=True)["roles"]["judge"][
                "output_schema"
            ],
        )


@pytest.mark.parametrize(
    "role", ["inspector", "repair_planner", "judge", "coordinator", "planner"]
)
def test_each_role_has_a_video_and_plain_grammar(role):
    req = _request(role)
    _validator(req)
    req["video"] = {}
    _validator(req)


@pytest.mark.parametrize("provider", ["ollama", "openai", "openai_compat"])
def test_measured_paired_reference_is_explicit_scoped_and_exact(provider):
    req = _request("judge")
    m = req["measurement"] = {"source_id": SOURCE, **_project(PAIRED, KEYS, True)}
    pin = digest(m)
    req["task_scope"] = {"measurement_hash": pin}
    wire = workflow_response_format(
        "judge", req, provider=provider, reference_paired_test=True
    )["json_schema"]["schema"]
    reply = _judgment(m)
    del reply["summary"]
    ref = deepcopy(reply)
    del ref["comparison"]["p_value"]
    ref["comparison"]["p_value_ref"] = pin
    gate = Draft202012Validator(wire)
    gate.validate(ref if provider == "ollama" else {"result": ref})
    assert resolve_paired_test(json.dumps(ref), req) == reply
    assert resolve_paired_test({"verdict": "needs_evidence"}, req) == {
        "verdict": "needs_evidence"
    }
    for fields in (
        {"p_value": 0.9},
        {"p_value_ref": digest("different")},
        {"source_id": STEP},
        {"p_value": m["p_value"]},
    ):
        with pytest.raises(ValueError):
            resolve_paired_test(
                {**ref, "comparison": {**ref["comparison"], **fields}}, req
            )
    with pytest.raises(ValueError):
        resolve_paired_test(reply, req)
    with pytest.raises(ValueError):
        resolve_paired_test(ref, {**req, "measurement": {**m, "p_value": 0.4}})


def test_provider_gets_schema_only_when_selected(monkeypatch):
    from ai_scientist import llm

    seen = []

    def send(**kwargs):
        seen.append(kwargs)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="stop", message=SimpleNamespace(content="{}")
                )
            ]
        )

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=send))
    )
    monkeypatch.setattr(llm, "create_client", lambda m: (client, m))
    monkeypatch.setattr(llm, "_record_llm_call_safe", lambda **kwargs: None)
    monkeypatch.setattr(
        llm, "_budgeted_provider_call", lambda **kwargs: kwargs["create"](None)
    )
    req = _request("inspector")
    for enabled in (False, True):
        responder = _workflow_model_responder(
            "ollama/qwen2.5:7b", structured_output=enabled
        )
        assert responder("inspector", "Review.", req) == "{}"
    assert "response_format" not in seen[0]
    assert seen[1]["response_format"] == workflow_response_format("inspector", req)
    assert json.loads(seen[1]["messages"][-1]["content"]) == req
    with pytest.raises(ResearchGitError, match="Ollama"):
        _workflow_model_responder("anthropic/claude-fake", structured_output=True)
    with pytest.raises(ResearchGitError):
        _workflow_model_responder("ollama/", structured_output=True)
    assert len(seen) == 2


def test_inspections_are_scoped_to_visible_assets_and_cues():
    req = _request("coordinator")
    video = req["video"] = {
        "assets": [{"asset_id": SOURCE, "duration_seconds": 4}],
        "cues": [{"asset_id": SOURCE, "index_ref": STEP}],
        "remaining_calls": 1,
        "remaining_frames": 3,
        "remaining_decodes": 0,
    }
    data = {
        "asset_id": SOURCE,
        "query": "motion",
        "start_seconds": 0,
        "end_seconds": 2,
        "max_frames": 2,
        "max_decodes": 0,
        "target_id": SOURCE,
        "event_index_id": STEP,
    }
    choice = {"action": "inspect_video", "reason": "Check.", "arguments": data}
    gate = _validator(req)
    gate.validate(choice)
    for changes in (
        {"asset_id": STEP},
        {"target_id": STEP},
        {"event_index_id": SOURCE},
        {"max_frames": 4},
        {"max_decodes": 1},
        {"end_seconds": 5},
    ):
        assert not gate.is_valid({**choice, "arguments": {**data, **changes}})
    video["remaining_calls"] = 0
    assert not _validator(req).is_valid(choice)
    req["role"] = "repair_planner"
    repair = {"summary": "More data", "repairs": ["Inspect."], "source_ids": [SOURCE]}
    _validator(req).validate(repair)
    assert not _validator(req).is_valid({**repair, "source_ids": [STEP]})
    assert not _validator(req).is_valid({**repair, "video_request": data})


def test_cannot_generate_a_sufficient_verdict_without_visible_findings():
    req = _request("judge")
    observation = {"asset_id": SOURCE, "observation_ref": STEP, "findings": []}
    req["video"] = {"results": [observation], "omitted_results": 0}
    result = {
        "summary": "Seen.",
        "source_ids": [SOURCE],
        "observation_refs": [STEP],
        "verdict": "sufficient",
    }
    assert not _validator(req).is_valid(result)
    observation["findings"].append({"statement": "Visible."})
    _validator(req).validate(result)
    assert not _validator(req).is_valid({**result, "observation_refs": [SOURCE]})
    req["video"]["omitted_results"] = 1
    assert not _validator(req).is_valid(result)
