"""Request-scoped JSON grammars for workflow providers. Validation stays with the host."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from copy import deepcopy
from typing import Any

from jsonschema import Draft202012Validator

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest

from .research_workflow import _unambiguous_object, research_workflow_contracts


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


def resolve_paired_test(value, request):
    """Resolve only an explicit reference to the validated test in this request."""
    if isinstance(value, str):
        if len(value) > 20000:
            raise ValueError("structured response too large")
        value = json.loads(value, object_pairs_hook=_unambiguous_object)
    if not isinstance(value, dict) or value.get("verdict") != "sufficient":
        return value
    measurement = request["measurement"]
    comparison = value.get("comparison")
    if (
        request.get("role") != "judge"
        or measurement.get("inference") != "mcnemar_exact_two_sided"
        or request["task_scope"]["measurement_hash"] != digest(measurement)
        or "p_value" not in measurement
        or not isinstance(comparison, dict)
        or "p_value" in comparison
        or comparison.get("p_value_ref") != request["task_scope"]["measurement_hash"]
        or comparison.get("source_id") != measurement["source_id"]
    ):
        raise ValueError("expected only a reference to the recorded paired test")
    fields = {k: v for k, v in comparison.items() if k != "p_value_ref"}
    return {**value, "comparison": {**fields, "p_value": measurement["p_value"]}}


def _judge(schema, request, reference_paired_test):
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
            elif reference_paired_test:
                fields.pop("p_value")
                fields["p_value_ref"] = {
                    "type": "string",
                    "const": request["task_scope"]["measurement_hash"],
                }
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


def _strict(schema):
    """Compile the workflow grammar to the strict Chat Completions subset.

    The role validator retains text length, pattern and uniqueness checks.
    None of the host output fields admits a literal null. Only optional
    properties may use it in transit.
    """
    if "anyOf" in schema:
        return {"anyOf": [_strict(branch) for branch in schema["anyOf"]]}
    kind = schema.get("type", "string")
    if kind == "object":
        fields = {}
        for key, child in schema["properties"].items():
            item = _strict(child)
            if key not in schema.get("required", ()):
                alternatives = item.get("anyOf", [item])
                item = {"anyOf": [*alternatives, {"type": "null"}]}
            fields[key] = item
        return {
            "type": "object",
            "additionalProperties": False,
            "required": list(fields),
            "properties": fields,
        }
    if kind == "array":
        # Empty source sets produce a zero-length list without a host items schema.
        value = {
            "type": kind,
            "items": _strict(schema.get("items", {"type": "string"})),
        }
        bounds = ("minItems", "maxItems")
    elif kind in {"number", "integer"}:
        value = {"type": kind}
        bounds = ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum")
    elif kind in {"string", "boolean"}:
        value = {"type": kind}
        bounds = ()
    else:
        raise ValueError("unsupported workflow schema type")
    if "const" in schema:
        value["enum"] = [schema["const"]]
    elif "enum" in schema:
        value["enum"] = schema["enum"]
    value.update({k: schema[k] for k in bounds if k in schema})
    return value


def _without_absent(value):
    if isinstance(value, dict):
        return {k: _without_absent(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [_without_absent(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("nonfinite provider value")
    return value


def decode_workflow_response(text: str, response_format: dict) -> dict:
    """Reject an ignored strict grammar before removing transport-only nulls."""
    if not isinstance(text, str) or len(text) > 20000:
        raise ValueError("invalid structured workflow response")
    value = json.loads(text, object_pairs_hook=_unambiguous_object)
    schema = response_format["json_schema"]["schema"]
    if not Draft202012Validator(schema).is_valid(value):
        raise ValueError("provider response violates the structured workflow grammar")
    return _without_absent(value["result"])


def workflow_response_format(
    role: str,
    request: Mapping[str, Any],
    *,
    provider: str = "ollama",
    reference_paired_test: bool = False,
) -> dict:
    """Build a per-request grammar, keeping Ollama's original wire format."""
    if role != request["role"]:
        raise ValueError("workflow role does not match request")
    schema = research_workflow_contracts(
        video="video" in request, compare_accuracy="task_scope" in request
    )["roles"][role]["output_schema"]
    if claim := schema.get("properties", {}).get("accuracy_claim"):
        source = request["task_scope"].get("source_id")
        if source and source in {s["object_id"] for s in request["context"]["sources"]}:
            claim["properties"]["source_id"] = {"const": source}
            if request["task_scope"].get("inference") != "mcnemar_exact_two_sided":
                # Numeric decoders can fill an unused optional p-value with zero.
                # Descriptive evidence never licenses this field, even as null.
                del claim["properties"]["p_value"]
        else:
            del schema["properties"]["accuracy_claim"]
    if "video_request" in schema.get("properties", {}):
        props = schema["properties"]
        arguments = _video_arguments(props.pop("video_request"), request)
        if arguments:
            props["video_request"] = arguments
    if role == "coordinator":
        schema = _coordinator(schema, request)
    elif role == "judge":
        schema = _judge(schema, request, reference_paired_test)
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
    settings = {"name": "workflow_" + role, "strict": True}
    if provider == "ollama":
        settings["schema"] = _grammar(schema)
    elif provider in {"openai", "openai_compat"}:
        settings["description"] = (
            "Put the requested role output in result. Use null for absent optional fields."
        )
        settings["schema"] = {
            "type": "object",
            "additionalProperties": False,
            "properties": {"result": _strict(schema)},
            "required": ["result"],
        }
    else:
        raise ValueError("unsupported structured workflow provider")
    return {"type": "json_schema", "json_schema": settings}
