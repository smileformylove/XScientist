"""Request-scoped JSON grammars for workflow providers. Validation stays with the host."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from typing import Any

from .research_workflow import research_workflow_contracts


def _ids(values, **bounds):
    return {
        "type": "array",
        "items": {"type": "string", "enum": list(dict.fromkeys(values))},
        **bounds,
    }


def _video_arguments(template, request):
    view = request["video"]
    if not view.get("remaining_calls") or not view.get("remaining_frames"):
        return None
    branches = []
    for asset in view["assets"]:
        branch = deepcopy(template)
        props = branch["properties"]
        key = asset["asset_id"]
        props["asset_id"] = {"const": key}
        props["target_id"] = {"enum": request["available_targets"]}
        props["end_seconds"]["maximum"] = asset["duration_seconds"]
        for name in ("frames", "decodes"):
            limit = props["max_" + name]
            limit["maximum"] = min(limit["maximum"], view["remaining_" + name])
        cues = sorted(
            {c["index_ref"] for c in view.get("cues", []) if c["asset_id"] == key}
        )
        if cues:
            props["event_index_id"] = {"enum": cues}
        else:
            del props["event_index_id"]
        branches.append(branch)
    return {"anyOf": branches} if branches else None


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
        elif action == "inspect_video":
            arguments = _video_arguments(props["arguments"], request)
            if not arguments:
                continue
            props["arguments"] = arguments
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
    view = request.get("video", {})
    observed = [
        row["observation_ref"]
        for row in view.get("results", [])
        if row.get("observation_ref")
        and row.get("findings")
        and row["asset_id"] in sources
    ]
    if sources and (
        "video" not in request or (observed and not view.get("omitted_results"))
    ):
        positive = {
            "verdict": {"const": "sufficient"},
            "source_ids": _ids(sources, minItems=1, maxItems=8),
        }
        if "observation_refs" in props:
            positive["observation_refs"] = _ids(observed, minItems=1, maxItems=8)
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
    if "video_request" in schema.get("properties", {}):
        props = schema["properties"]
        arguments = _video_arguments(props.pop("video_request"), request)
        if arguments:
            props["video_request"] = arguments
    if role == "coordinator":
        schema = _coordinator(schema, request)
    elif role == "judge":
        schema = _judge(schema, request)
    elif role == "repair_planner":
        sources = [s["object_id"] for s in request["context"]["sources"]]
        schema["properties"]["source_ids"] = (
            _ids(sources, maxItems=8) if sources else {"type": "array", "maxItems": 0}
        )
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
