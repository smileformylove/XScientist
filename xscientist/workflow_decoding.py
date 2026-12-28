"""Request-scoped JSON grammars for workflow providers. Validation stays with the host."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .research_workflow import research_workflow_contracts


def _ids(values, **bounds):
    return {
        "type": "array",
        "items": {"type": "string", "enum": list(values)},
        **bounds,
    }


def _coordinator(schema, request):
    steps = request.get("available_step_refs", [])
    recent = request["recent"]
    can_stop = (
        recent
        and recent[-1]["role"] == "judge"
        and recent[-1].get("result", {}).get("verdict") == "sufficient"
    )
    choices = []
    for branch in schema["oneOf"]:
        props = branch["properties"]
        action = props["action"].get("const")
        if action and not request["remaining_dispatches"]:
            continue
        if action == "delegate":
            props["target_ids"] = _ids(
                request["available_targets"], minItems=1, maxItems=8
            )
            branch.pop("dependentRequired", None)
            if steps:
                branch["required"].append("reason")
        elif not action and not can_stop:
            props["action"] = {"const": "wait"}
        if steps:
            props["basis_step_refs"] = _ids(steps, minItems=1, maxItems=3)
        else:
            props.pop("basis_step_refs", None)
        choices.append(branch)
    return {"anyOf": choices}


def _judge(schema, request):
    # Compile the conditional host schema to disjoint grammar branches. A
    # negative verdict must remain possible even when measurements are present.
    props = schema["properties"]
    sources = [s["object_id"] for s in request["context"]["sources"]]
    branches = []
    if sources:
        positive = {
            "verdict": {"const": "sufficient"},
            "source_ids": _ids(sources, minItems=1, maxItems=8),
        }
        if "observation_refs" in props:
            positive["observation_refs"] = {**props["observation_refs"], "minItems": 1}
        if "measurement" in request:
            fields = props["comparison"]["allOf"][0]["properties"]
            fields.update(props["comparison"]["properties"])
            measure = request["measurement"]
            if "p_value" not in measure:
                fields.pop("p_value")
            fields["source_id"] = {"const": measure["source_id"]}
            fields["inference"] = {"const": measure["inference"]}
            positive["comparison"] = {
                "type": "object",
                "additionalProperties": False,
                "required": list(fields),
                "properties": fields,
            }
        else:
            positive["summary"] = props["summary"]
        branches.append(
            {
                "type": "object",
                "additionalProperties": False,
                "required": list(positive),
                "properties": positive,
            }
        )
    negative = {
        "verdict": {"enum": ["needs_evidence", "needs_repair"]},
        "source_ids": (
            _ids(sources, maxItems=8) if sources else {"type": "array", "maxItems": 0}
        ),
        "summary": props["summary"],
        "handoff": props["handoff"],
    }
    branches.append(
        {
            "type": "object",
            "additionalProperties": False,
            "required": ["verdict", "source_ids", "summary"],
            "properties": negative,
        }
    )
    return {"anyOf": branches}


def _grammar(value):
    # Non-anchored text patterns and array uniqueness are host checks. Some
    # grammar engines interpret search patterns as whole-string matches.
    if isinstance(value, list):
        return [_grammar(item) for item in value]
    if not isinstance(value, dict):
        return value
    return {
        key: _grammar(item)
        for key, item in value.items()
        if key not in ("uniqueItems", "pattern")
    }


def workflow_response_format(role: str, request: Mapping[str, Any]) -> dict:
    """Build an OpenAI-compatible Ollama response_format for one host request."""
    if role != request["role"]:
        raise ValueError("workflow role does not match request")
    schema = research_workflow_contracts(
        video="video" in request, compare_accuracy="task_scope" in request
    )["roles"][role]["output_schema"]
    if role == "coordinator":
        schema = _coordinator(schema, request)
    elif role == "judge":
        schema = _judge(schema, request)
    elif role == "inspector":
        observations = schema["properties"]["observations"]
        sources = [s["object_id"] for s in request["context"]["sources"]]
        if sources:
            observations["items"]["properties"]["source_ids"] = _ids(
                sources, minItems=1, maxItems=8
            )
        else:
            observations["maxItems"] = 0
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "workflow_" + role,
            "strict": True,
            "schema": _grammar(schema),
        },
    }
