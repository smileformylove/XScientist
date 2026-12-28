"""Exercise the strict provider wire format without external service calls."""

from copy import deepcopy
import json
from types import SimpleNamespace

import pytest
from jsonschema import Draft202012Validator

from ai_scientist import llm
from tests.test_workflow_comparison import KEYS, PAIRED, _judgment
from tests.test_workflow_decoding import _request, SOURCE, STEP
from xscientist.research_cli import _workflow_model_responder
from xscientist.research_git import ResearchGitError
from xscientist.research_workflow import _result, research_workflow_contracts
from xscientist.workflow_comparison import _project
from xscientist.workflow_decoding import (
    decode_workflow_response,
    workflow_response_format,
)


def _check_schema(schema):
    assert not set(schema) - {
        "type",
        "enum",
        "anyOf",
        "properties",
        "required",
        "additionalProperties",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "minItems",
        "maxItems",
        "items",
    }
    if "anyOf" in schema:
        for item in schema["anyOf"]:
            _check_schema(item)
    elif schema["type"] == "object":
        assert schema["additionalProperties"] is False
        assert schema["required"] == list(schema["properties"])
        for item in schema["properties"].values():
            _check_schema(item)
    elif schema["type"] == "array":
        _check_schema(schema["items"])


@pytest.mark.parametrize(
    "role", ["coordinator", "planner", "inspector", "repair_planner", "judge"]
)
@pytest.mark.parametrize("scenario", ["empty", "paired", "video"])
def test_strict_grammar_all_roles(role, scenario):
    req = _request(role)
    if scenario == "empty":
        req["context"]["sources"] = []
    if scenario == "paired":
        req["task_scope"] = {}
        if role == "judge":
            req["measurement"] = {"source_id": SOURCE, **_project(PAIRED, KEYS, True)}
    if scenario == "video":
        req["video"] = {
            "assets": [{"asset_id": SOURCE, "duration_seconds": 4}],
            "cues": [{"asset_id": SOURCE, "index_ref": STEP}],
            "remaining_calls": 1,
            "remaining_frames": 4,
            "remaining_decodes": 1,
            "results": [
                {"asset_id": SOURCE, "observation_ref": STEP, "findings": [{}]}
            ],
        }
    original = deepcopy(req)
    fmt = workflow_response_format(role, req, provider="openai")
    assert fmt["json_schema"]["strict"] is True
    schema = fmt["json_schema"]["schema"]
    assert schema["type"] == "object" and list(schema["properties"]) == ["result"]
    Draft202012Validator.check_schema(schema)
    _check_schema(schema)
    assert original == req


def test_strict_judge_keeps_negative_verdict_and_host_disallows_incorrect_claims():
    req = _request("judge")
    req.update(
        task_scope={}, measurement={"source_id": SOURCE, **_project(PAIRED, KEYS, True)}
    )
    fmt = workflow_response_format("judge", req, provider="openai_compat")
    schema = research_workflow_contracts(compare_accuracy=True)["roles"]["judge"][
        "output_schema"
    ]

    def decode(output):
        return decode_workflow_response(json.dumps({"result": output}), fmt)

    insufficient = {
        "verdict": "needs_evidence",
        "source_ids": [],
        "summary": "Missing data.",
    }
    assert decode({**insufficient, "handoff": None}) == insufficient
    for bad in [
        insufficient,
        {**insufficient, "handoff": None, "extra": None},
        {**insufficient, "handoff": None, "summary": None},
    ]:
        with pytest.raises(ValueError):
            decode(bad)
    ok = _judgment(req["measurement"])
    del ok["summary"]
    assert _result("judge", decode(ok), req, schema)["verdict"] == "sufficient"
    ok["comparison"]["direction"] = "lower"
    with pytest.raises(ValueError):
        _result("judge", decode(ok), req, schema)


@pytest.fixture
def provider(monkeypatch):
    calls = []
    message = SimpleNamespace(content="", refusal=None)
    choice = SimpleNamespace(message=message, finish_reason="stop")

    def send(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(model=kwargs["model"], choices=[choice])

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=send))
    )
    monkeypatch.setattr(llm, "create_client", lambda m: (client, m))
    monkeypatch.setattr(llm, "_record_llm_call_safe", lambda **kwargs: None)
    monkeypatch.setattr(
        llm, "_budgeted_provider_call", lambda **kwargs: kwargs["create"](13)
    )
    return calls, choice


@pytest.mark.parametrize(
    "model", ["gpt-4o", "openai/gpt-4o-mini", "openai_compat/local"]
)
def test_strict_transport_no_unconstrained_fallback(provider, model):
    calls, choice = provider
    respond = _workflow_model_responder(model, structured_output=True)
    req = _request("coordinator")
    output = {
        "action": "delegate",
        "role": "inspector",
        "target_ids": [SOURCE],
        "assignment": "Review.",
    }
    valid = json.dumps({"result": {**output, "reason": None}})
    choice.message.content = valid
    assert respond("coordinator", "Review.", req) == output
    assert json.loads(calls[0]["messages"][-1]["content"]) == req
    assert calls[0]["timeout"] == 13
    assert calls[0]["model"] == model.split("/")[-1]
    for bad in [
        json.dumps(output),
        valid.replace(SOURCE, STEP),
        valid.replace('"reason": null', '"reason": "extra", "reason": null'),
    ]:
        choice.message.content = bad
        with pytest.raises(ValueError):
            respond("coordinator", "Review.", req)
    assert len(calls) == 4
    assert all(
        call["response_format"]
        == workflow_response_format("coordinator", req, provider="openai")
        for call in calls
    )


@pytest.mark.parametrize(
    "model", ["gpt-4o", "openai_compat/local", "ollama/qwen2.5:7b"]
)
def test_refusal_or_incomplete_message_cannot_be_used(provider, model):
    calls, choice = provider
    req = _request("coordinator")
    respond = _workflow_model_responder(model, structured_output=True)
    output = {"action": "wait", "reason": "More data."}
    choice.message.content = json.dumps(
        output if model.startswith("ollama/") else {"result": output}
    )
    for refusal, finish in [
        ("refused", "stop"),
        (None, "length"),
        (None, "content_filter"),
    ]:
        choice.finish_reason = finish
        choice.message.refusal = refusal
        with pytest.raises(llm.LLMResponseContractError):
            respond("coordinator", "Review.", req)
    assert len(calls) == 3 and all("response_format" in c for c in calls)


@pytest.mark.parametrize(
    "model", ["o3-mini", "huggingface/name", "anthropic/claude-fake", "openrouter/name"]
)
def test_unsupported_transport_rejected_before_client_creation(monkeypatch, model):
    monkeypatch.setattr(
        llm, "create_client", lambda m: pytest.fail("client must not be created")
    )
    with pytest.raises(ResearchGitError, match="structured-output"):
        _workflow_model_responder(model, structured_output=True)
