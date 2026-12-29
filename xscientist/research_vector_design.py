"""Ask one investigator to propose geometry and a global byte tradeoff together."""

from __future__ import annotations

from copy import deepcopy

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from ai_scientist.protocol.canonical_json import canonical_json
from . import research_image_representation as geometry
from . import research_vector_allocation as allocation
from .research_git import ResearchGitError
from .research_proposal_agent import _object
from .research_transfer_evaluation import _fields
from .workflow_decoding import decode_workflow_response

_SYSTEM = (
    geometry._SYSTEM
    + "\n"
    + allocation._SYSTEM
    + "\nReturn ONE hypothesis and a program with geometry and allocation. "
    "Propose a new tiling AND a new allocation formula. The host measures "
    "the candidate and decides whether to keep it."
)


def _format():
    def schema(module):
        wrapper = module._format()["json_schema"]["schema"]
        return wrapper["properties"]["result"]["properties"]["program"]

    result = _object(
        dict(
            hypothesis=dict(type="string"),
            program=_object(
                dict(geometry=schema(geometry), allocation=schema(allocation))
            ),
        )
    )
    return dict(
        type="json_schema",
        json_schema=dict(
            name="vector_design",
            strict=True,
            schema=_object(dict(result=result)),
        ),
    )


def lock_vector_design(program):
    """Bind both constituent programs, including their original parameterization."""
    _fields(program, "geometry", "allocation")
    spec = dict(
        protocol_kind="xscientist.vector-design.v1",
        geometry=geometry.lock_representation(program["geometry"]),
        allocation=allocation.lock_allocation(program["allocation"]),
    )
    return dict(**spec, design_hash=digest(spec))


def invent_vector_design(*, brief, failures, prior, respond, attempts=3):
    """Use development diagnostics only. Prior is an ordered list of programs."""
    return _invent(
        lock_vector_design, _SYSTEM, brief, failures, prior, respond, attempts
    )


def _invent(lock, system, brief, failures, prior, respond, attempts):
    if not (
        type(brief) is str
        and brief.strip()
        and len(brief) <= 8192
        and type(failures) is dict
        and failures
        and type(prior) is list
        and len(prior) <= 16
        and type(attempts) is int
        and 1 <= attempts <= 5
        and callable(respond)
    ):
        raise ResearchGitError("invalid vector design request")
    try:
        brief.encode("utf8")
        if len(canonical_json(failures)) > 32768:
            raise ResearchGitError("diagnostics too large")
    except (TypeError, ValueError, OverflowError, RecursionError):
        raise ResearchGitError("invalid development diagnostics") from None
    history = [lock(p) for p in prior]
    req = dict(
        brief=brief,
        failures=deepcopy(failures),
        prior=deepcopy(prior),
        round=len(history) + 1,
        correction=None,
    )
    fmt = _format()
    dispatches = []
    for attempt in range(1, attempts + 1):
        req["attempt"] = attempt
        dispatches.append(digest([system, req, fmt]))
        raw = respond(system, deepcopy(req), deepcopy(fmt))
        try:
            value = decode_workflow_response(raw, fmt)
            text = value["hypothesis"].strip()
            if not 1 <= len(text) <= 1024:
                raise ResearchGitError("expected a concise hypothesis")
            text.encode("utf8")
            plan = lock(value["program"])
            for kind, key in (
                ("geometry", "geometry_hash"),
                ("allocation", "formula_hash"),
            ):
                if any(old[kind][key] == plan[kind][key] for old in history):
                    raise ResearchGitError(f"repeat {kind}, change the mechanism")
            result = dict(
                **plan,
                program=value["program"],
                hypothesis=text,
                dispatches=dispatches,
                failures_hash=digest(req["failures"]),
                scientific_promotion_allowed=False,
            )
            return dict(**result, invention_hash=digest(result))
        except ResearchGitError as exc:
            req["correction"] = str(exc)
        except (TypeError, ValueError, OverflowError, RecursionError):
            req["correction"] = "Return exactly one structured vector design."
    raise ResearchGitError(f"vector proposal attempts exhausted. {req['correction']}")
