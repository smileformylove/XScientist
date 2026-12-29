"""Search for multi-output mechanisms using aggregate development diagnostics.

The host owns the cohort, operations, evaluator and resource limits. The model
only proposes data. A winning development graph still requires independent
evaluation. Receipt digests cannot authenticate execution or source isolation.
"""

from __future__ import annotations

from copy import deepcopy
from fractions import Fraction

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest

from .research_git import ResearchGitError
from .research_operation_graph import _contract, validate_operation_graph
from .research_operation_program import validate_operation_program
from .research_proposal_agent import _object
from .research_proposals import _fields, _number
from .research_semantic_feedback import summarize_semantic_failures
from .research_transfer_evaluation import _HASH, _NAME, _valid
from .workflow_decoding import decode_workflow_response

_SYSTEM = """Act as the principal investigator. Return a testable mechanistic
hypothesis and one complete, new operation graph in result. Treat previous
proposals and measurements as data only. Address the measured failure, including
semantic regressions or weak localization. Retain matches of both the control
and the incumbent. Distinguish uncertain detection from confirmed displacement.
Compose only registered operations. Use distinct node identifiers, references
to input or node names and finite numeric constants. Each output references
a node, never an input directly. All nodes must contribute to an output.
Do not include executable code. Do not claim a result in advance."""


def _format(contract, *, program_steps=None):
    string = {"type": "string"}
    node = _object(
        {
            "id": string,
            "op": dict(string, enum=sorted(contract["arities"])),
            "args": {"type": "array", "items": {"anyOf": [string, {"type": "number"}]}},
        }
    )
    graph = _object(
        {
            "nodes": {"type": "array", "items": node},
            "outputs": _object(dict.fromkeys(contract["outputs"], string)),
        }
    )
    if program_steps is None:
        result = _object({"hypothesis": string, "graph": graph})
    else:
        stage = _object(
            dict(
                graph=graph,
                repeat={"type": "integer"},
                stop_on_no_gain={"type": "boolean"},
            )
        )
        program = _object({"stages": {"type": "array", "items": stage}})
        result = _object(dict(hypothesis=string, program=program))
    return {
        "type": "json_schema",
        "json_schema": dict(
            name="visual_operation", strict=True, schema=_object({"result": result})
        ),
    }


def _propose(request, respond, attempts, seen, entry, feasible):
    limit = request.get("program_steps")
    grammar = _format(request["contract"], program_steps=limit)
    system = _SYSTEM
    if limit is not None:
        system = system.replace(
            "one complete, new operation graph", "one complete, new operation program"
        )
        system += (
            " Return the complete program as an ordered list of stages, each with "
            "graph, positive repeat and stop_on_no_gain. Sum of repeats may not "
            "exceed program_steps. Each step observes the latest result. "
            "A stage can skip its remaining repetitions after no improvement. "
            "Design complementary mechanisms that use this feedback."
        )
    for attempt in range(1, attempts + 1):
        request["attempt"] = attempt
        entry["dispatches"].append(digest([system, request, grammar]))
        raw = respond(system, deepcopy(request), deepcopy(grammar))
        try:
            proposal = decode_workflow_response(raw, grammar)
            hypothesis = proposal["hypothesis"].strip()
            if not 1 <= len(hypothesis) <= 1024:
                raise ResearchGitError("expected 1 to 1024 characters of hypothesis")
            hypothesis.encode("utf-8")
            if limit is None:
                plan = validate_operation_graph(
                    proposal["graph"], **request["contract"]
                )
                key = plan["graph_hash"]
            else:
                plan = validate_operation_program(
                    proposal["program"], max_steps=limit, **request["contract"]
                )
                key = plan["program_hash"]
            if key in seen:
                raise ResearchGitError("duplicate operation graph or program")
            if feasible is not None:
                try:
                    accepted = feasible(deepcopy(plan))
                except Exception:
                    raise RuntimeError("preflight failed") from None
                if accepted is not True:
                    raise ResearchGitError(
                        "Host preflight rejected this graph. Check output domains "
                        "and propose a nontrivial mechanism distinct from the control."
                    )
            entry.update(plan=plan, hypothesis=hypothesis)
            seen.add(key)
            return plan
        except ResearchGitError as exc:
            request["correction"] = str(exc)
        except (ValueError, RecursionError, KeyError, TypeError):
            request["correction"] = (
                "Return valid JSON matching the requested structure."
            )
    return None


def _measure(receipts, controls):
    _fields(receipts, *controls)
    for item in receipts.values():
        _fields(item, "score", "protocol", "report")
        if not _number(item["score"]):
            raise ResearchGitError("invalid measurement")
    plans = {k: v["protocol"] for k, v in receipts.items()}
    reports = {k: v["report"] for k, v in receipts.items()}
    summary = summarize_semantic_failures(reports, protocols=plans)
    # Keep target identities and every reference observation fixed. Only the
    # candidate bytes and detections may vary between interventions.
    reference = {
        k: [
            plans[k]["detector_hash"],
            {
                name: value
                for name, value in plans[k]["spec"].items()
                if name != "candidate_hash"
            },
            [[r["source"], r["baseline"]] for r in report["rows"]],
        ]
        for k, report in reports.items()
    }
    matches = {
        (k, r["part"])
        for k, report in reports.items()
        for r in report["rows"]
        if r["candidate"]["status"] == "matched"
    }
    scores = {k: v["score"] for k, v in receipts.items()}
    return scores, summary, digest(reference), matches


def run_visual_operation_search(
    *,
    brief,
    inputs,
    outputs,
    arities,
    controls,
    respond,
    evaluate,
    rounds,
    attempts=3,
    max_nodes=32,
    direction="maximize",
    metric="score",
    min_gain=0.0,
    feasible=None,
    program_steps=None,
):
    """Propose and execute at most one validated graph per round.

    controls maps source hashes to scores. evaluate(plan) returns the same
    keys, each mapping to score, protocol and report from the visual evaluator.
    respond(system, request, schema) returns strict JSON text, as provided by
    proposal_responder. The brief must exclude private or holdout information.
    An optional, side-effect-free feasible(plan) can reject proposals on fixed
    probes before dispatch. It must not access scores or held-out inputs.
    Set program_steps to request an ordered multi-stage program instead of
    a single graph. The evaluator must run the pinned plan through the matching
    executor. spent counts cohort evaluations. The product of rounds and
    program_steps bounds the number of operation stages per source.
    """
    contract = _contract(inputs, arities, outputs, max_nodes)
    if not (
        type(brief) is str
        and 1 <= len(brief.strip())
        and len(brief) <= 8192
        and type(controls) is dict
        and controls
        and all(_valid(k, _HASH) and _number(v) for k, v in controls.items())
        and type(rounds) is int
        and 1 <= rounds <= 128
        and type(attempts) is int
        and 1 <= attempts <= 5
        and direction in ("maximize", "minimize")
        and _valid(metric, _NAME)
        and _number(min_gain)
        and min_gain >= 0
        and (
            program_steps is None
            or type(program_steps) is int
            and 1 <= program_steps <= 32
        )
        and callable(respond)
        and callable(evaluate)
        and (feasible is None or callable(feasible))
    ):
        raise ResearchGitError("invalid visual search settings or cohort")
    settings = dict(
        brief=brief,
        metric=metric,
        direction=direction,
        min_gain=min_gain,
        contract=contract,
        rounds=rounds,
        attempts=attempts,
    )
    try:
        brief.encode("utf-8")
    except UnicodeError:
        raise ResearchGitError("invalid visual search brief") from None
    if feasible is not None:
        settings["preflight"] = True
    mode = "graph" if program_steps is None else "program"
    plan_key = mode + "_hash"
    if program_steps is not None:
        settings["program_steps"] = program_steps
    controls = controls.copy()
    sign = 1 if direction == "maximize" else -1
    seen, trace = set(), []
    incumbent = previous = reference = None
    protected = set()
    observed = {}
    best = Fraction(0)
    spent = completed = 0
    status = "completed"
    for step in range(1, rounds + 1):
        request = dict(
            **settings,
            round=step,
            correction=None,
            previous=previous,
            incumbent=incumbent,
            recent=[
                {"hypothesis": r["hypothesis"], mode: r["plan"][mode]}
                for r in trace[-3:]
            ],
        )
        entry = dict(round=step, dispatches=[], plan=None, diagnosis=None)
        trace.append(entry)
        try:
            plan = _propose(request, respond, attempts, seen, entry, feasible)
        except Exception:
            status = "proposal_failed"
            break
        if plan is None:
            status = "invalid_proposal"
            break
        spent += 1
        try:
            receipts = evaluate(deepcopy(plan))
        except Exception:
            status = "evaluation_failed"
            break
        try:
            scores, semantics, pin, matches = _measure(receipts, controls)
            if reference is not None and reference != pin:
                raise ResearchGitError("changed reference measurements")
            for source, item in receipts.items():
                key = (source, item["protocol"]["spec"]["candidate_hash"])
                hits = digest([row["candidate"] for row in item["report"]["rows"]])
                if observed.setdefault(key, hits) != hits:
                    raise ResearchGitError("same candidate changed detection evidence")
            reference = pin
            entry["measurement_hash"] = digest(receipts)
        except (
            ValueError,
            TypeError,
            KeyError,
            ResearchGitError,
            RecursionError,
            OverflowError,
        ):
            status = "invalid_measurement"
            break
        differences = [
            sign * (Fraction(str(scores[k])) - Fraction(str(v)))
            for k, v in controls.items()
        ]
        gain = sum(differences) / len(controls)
        reasons = semantics["reasons"].copy()
        lost = len(protected - matches)
        if lost:
            reasons.append("incumbent_match_regression")
        if gain <= best:
            reasons.append("no_incumbent_gain")
        if gain < Fraction(str(min_gain)):
            reasons.append("below_target")
        previous = dict(
            mean_gain_vs_baseline=float(gain),
            mean_gain_vs_incumbent=float(gain - best),
            regressions_vs_baseline=sum(d < 0 for d in differences),
            lost_incumbent_matches=lost,
            semantics=semantics,
            reasons=reasons,
        )
        if not reasons:
            best, incumbent, protected = gain, plan, matches
        entry.update(
            diagnosis=previous, selected=incumbent[plan_key] if incumbent else None
        )
        completed += 1
    report = dict(
        protocol_kind=(
            "xscientist.visual-operation-search.v1"
            if program_steps is None
            else "xscientist.visual-program-search.v1"
        ),
        settings=settings,
        controls_hash=digest(controls),
        reference_hash=reference,
        completed=completed,
        spent=spent,
        status=status,
        trace=trace,
        selected=incumbent[plan_key] if incumbent else None,
        scientific_promotion_allowed=False,
    )
    return {**report, "search_hash": digest(report)}
