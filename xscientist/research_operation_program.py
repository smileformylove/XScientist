"""Bounded feedback programs over the host's registered operation graphs.

Only the host has access to renders, observations and graph outputs. Pin the
host operations, measurement policy, source and costs separately. A program
hash commits to control flow and graphs, not to any specific host bindings.
"""

from __future__ import annotations

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest

from .research_git import ResearchGitError
from .research_operation_graph import (
    _contract,
    execute_operation_graph,
    validate_operation_graph,
)
from .research_proposals import _fields, _number
from .research_transfer_evaluation import _HASH, _valid

_KIND = "xscientist.research-operation-program.v1"


def _compile(program, max_steps, contract):
    if type(max_steps) is not int or not 1 <= max_steps <= 32:
        raise ResearchGitError("expected a step budget from 1 to 32")
    _fields(program, "stages")
    stages = program["stages"]
    if type(stages) is not list or not 1 <= len(stages) <= max_steps:
        raise ResearchGitError("expected a nonempty program within the step budget")
    graphs, canonical = [], []
    remaining = max_steps
    for stage in stages:
        _fields(stage, "graph", "repeat", "stop_on_no_gain")
        repeat, stop = stage["repeat"], stage["stop_on_no_gain"]
        if type(repeat) is not int or not 1 <= repeat <= remaining:
            raise ResearchGitError("invalid repeat count or step budget exceeded")
        if type(stop) is not bool:
            raise ResearchGitError("expected a boolean stop_on_no_gain")
        remaining -= repeat
        graph = validate_operation_graph(stage["graph"], **contract)
        graphs.append(graph)
        canonical.append(
            dict(graph=graph["graph"], repeat=repeat, stop_on_no_gain=stop)
        )
    plan = dict(
        protocol_kind=_KIND,
        **contract,
        max_steps=max_steps,
        program=dict(stages=canonical),
        graph_hashes=[g["graph_hash"] for g in graphs],
    )
    return {**plan, "program_hash": digest(plan)}, graphs


def validate_operation_program(
    program, *, inputs, outputs, arities, max_steps=3, max_nodes=32
):
    """Lock an ordered list of stages before dispatching any operation.

    Each stage has graph, repeat and stop_on_no_gain. The sum of all repeats
    must fit max_steps even if an early stop is expected. Each graph must
    satisfy the same host contract and per-graph node limit.
    """
    contract = _contract(inputs, arities, outputs, max_nodes)
    return _compile(program, max_steps, contract)[0]


def execute_operation_program(
    plan,
    *,
    expected_program_hash,
    operations,
    observe,
    apply,
    initial_score=None,
    direction="maximize",
):
    """Run a pinned program and return an audit trail without vector values.

    observe() returns current named inputs. apply(outputs) advances the host
    state, stores the resulting artifact and returns its finite numeric score.
    An enabled early stop skips only the rest of the current stage if a step
    fails to beat the best score yet. The next stage observes the latest state.
    Retrieve the best artifact at selected_step (one-based, or zero for the
    optional initial_score). Ties retain the earlier artifact. A failed
    callback aborts without retry or rollback of host side effects.
    """
    _fields(
        plan,
        "protocol_kind",
        "inputs",
        "outputs",
        "arities",
        "max_steps",
        "max_nodes",
        "program",
        "graph_hashes",
        "program_hash",
    )
    contract = _contract(
        plan["inputs"], plan["arities"], plan["outputs"], plan["max_nodes"]
    )
    checked, graphs = _compile(plan["program"], plan["max_steps"], contract)
    if (
        not _valid(expected_program_hash, _HASH)
        or checked["program_hash"] != expected_program_hash
        or plan != checked
    ):
        raise ResearchGitError("operation program hash mismatch")
    _fields(operations, *contract["arities"])
    if not (
        callable(observe)
        and callable(apply)
        and all(map(callable, operations.values()))
        and type(direction) is str
        and direction in ("maximize", "minimize")
        and (initial_score is None or _number(initial_score))
    ):
        raise ResearchGitError("invalid program callbacks or scoring contract")

    registry = operations.copy()
    trace = []
    selected, best = 0, initial_score
    for i, (stage, graph) in enumerate(zip(checked["program"]["stages"], graphs), 1):
        pin = checked["graph_hashes"][i - 1]
        for iteration in range(1, stage["repeat"] + 1):
            step = len(trace) + 1
            try:
                values = observe()
                outputs = execute_operation_graph(
                    graph, values, operations=registry, expected_graph_hash=pin
                )
                score = apply(outputs)
                del values, outputs
            except Exception:
                raise ResearchGitError(
                    f"program execution failed at step {step}"
                ) from None
            if not _number(score):
                raise ResearchGitError(f"invalid program score at step {step}")
            improved = best is None or (
                score > best if direction == "maximize" else score < best
            )
            if improved:
                selected, best = step, score
            skipped = (
                stage["repeat"] - iteration
                if stage["stop_on_no_gain"] and not improved
                else 0
            )
            trace.append(
                dict(
                    step=step,
                    stage=i,
                    iteration=iteration,
                    graph_hash=pin,
                    score=score,
                    improved=improved,
                    skipped_repeats=skipped,
                )
            )
            if skipped:
                break
    report = dict(
        protocol_kind="xscientist.research-operation-execution.v1",
        program_hash=expected_program_hash,
        direction=direction,
        initial_score=initial_score,
        trace=trace,
        spent=len(trace),
        selected_step=selected,
        best_score=best,
        scientific_promotion_allowed=False,
    )
    return {**report, "report_hash": digest(report)}
