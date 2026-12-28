"""Read-only, paired backtests of declared skill activation against run receipts.

Completion and independent review are lifecycle signals. Identical plan hashes
bind the declared task; the ledger cannot establish scientific correctness,
authenticate actors, or prove that a model followed the declared procedure.
"""

from __future__ import annotations

import math
import re
from typing import Any

from ai_scientist.protocol.canonical_json import canonical_content_hash
from ai_scientist.protocol.research_vcs import research_payload_issues
from ai_scientist.utils.evolution_harness import BACKTEST_SPLITS, bind_skill_backtest
from ai_scientist.utils.principal_identity import canonical_principal

from .research_actions import TERMINAL_ACTION_STATUSES
from .research_authority import require_independent_evaluator
from .research_git import ResearchGitError
from .research_run import ResearchRunLedger
from .research_vcs import ResearchRepository
from .skill_distill import (
    _check_action,
    _check_recovery,
    _check_step_edges,
    _reviews_result,
)

_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}")
_WORK = {"execute", "inspect", "repair"}
_CLOSED_ACTION = TERMINAL_ACTION_STATUSES | {"interrupted"}
_POLICY = "xscientist.paired-skill-evaluation.v1"


def _principal(item: dict) -> str:
    try:
        return canonical_principal(item["actor"]["actor_id"])
    except (KeyError, TypeError, ValueError):
        raise ResearchGitError("invalid actor in skill evaluation") from None


def _measure(
    repository: ResearchRepository,
    steps: list[dict],
    version: dict,
    *,
    trial: bool,
    used_actions: set[str],
) -> dict:
    skill = version["payload"]
    terminal = steps[-1]["payload"]
    if (
        terminal["step_type"] != "stop"
        or terminal["status"] not in _CLOSED_ACTION | {"blocked"}
        or any(step["payload"]["step_type"] == "stop" for step in steps[:-1])
    ):
        raise ResearchGitError("skill evaluation requires a terminal stop")
    completed = terminal["status"] == "completed"
    actors = {canonical_principal(skill["producer_id"])}
    attempts = {}
    receipts = {}
    last_work = reviewer = None
    targets = set()
    activated = False
    prior_steps = set()
    for number, step in enumerate(steps):
        payload = step["payload"]
        kind = payload["step_type"]
        activation = payload.get("skill_trial", {})
        if "agent_call" in payload:
            # A copied use label alone cannot attribute a workflow invocation.
            # _check_action also binds these refs to the terminal action.
            mounted = [
                ref
                for ref in payload["context_refs"]
                if repository.get(ref)["payload"].get("protocol_kind")
                == "xscientist.skill-event.v1"
            ]
            worker = payload["agent_call"]["role"] in {"inspector", "repair_planner"}
            expected = [version["object_id"]] if trial and worker else []
            if mounted != expected or bool(expected) != (
                activation.get("use") == "activated"
            ):
                raise ResearchGitError(
                    "workflow skill activation does not match the consumed version"
                )
        if activation.get("use") == "activated":
            if (
                not trial
                or kind not in _WORK
                or activation["skill_id"] != skill["skill_id"]
                or activation["skill_artifact_hash"] != skill["skill_artifact_hash"]
            ):
                raise ResearchGitError("unexpected skill activation in paired run")
            activated = True
        _check_step_edges(step, steps[number - 1]["object_id"] if number else None)
        if payload["action_ref"] is None:
            if kind not in {"plan", "stop"} or "agent_call" in payload:
                raise ResearchGitError("skill evaluation requires an action receipt")
            prior_steps.add(step["object_id"])
            continue
        receipt = _check_action(repository, payload, attempts, prior_steps)
        prior_steps.add(step["object_id"])
        if receipt["status"] not in _CLOSED_ACTION or _principal(
            attempts[receipt["action_id"]]
        ) != _principal(step):
            raise ResearchGitError(
                "skill evaluation requires a matching terminal action"
            )
        if receipt["action_id"] in used_actions:
            raise ResearchGitError("skill evaluation cannot reuse actions across runs")
        receipts[payload["action_ref"]] = receipt
        if kind == "judge":
            reviewer = None
            if (
                last_work
                and receipt["status"] == "completed"
                and _reviews_result(receipt, targets, last_work["output_hash"])
            ):
                reviewer = _principal(step)
        else:
            actors.add(_principal(step))
            if kind in _WORK:
                last_work = receipt
                targets = {
                    step["object_id"],
                    payload["action_ref"],
                    *receipt["produces"],
                }
                reviewer = None
    if last_work is None or (trial and not activated):
        raise ResearchGitError(
            "skill evaluation requires action-backed work and trial activation"
        )
    if completed:
        _check_recovery(steps, receipts)
        if (
            last_work["status"] != "completed"
            or not reviewer
            or reviewer in actors
            or terminal["next_action"] is not None
        ):
            raise ResearchGitError(
                "completed runs require an independent judge of the latest work"
            )
    used_actions.update(attempts)
    durations = [item["consumed_seconds"] for item in receipts.values()]
    return {
        "terminal_status": terminal["status"],
        "completed": completed,
        "action_count": len(durations),
        "consumed_seconds": (
            None if None in durations else round(math.fsum(durations), 6)
        ),
    }


def _decision(baseline: dict, trial: dict) -> str:
    """Compare outcomes first, then require a strict Pareto improvement in cost."""
    if baseline["completed"] != trial["completed"]:
        return "pass" if trial["completed"] else "regression"
    if not trial["completed"]:
        return "hold"
    before, after = baseline["consumed_seconds"], trial["consumed_seconds"]
    deltas = [trial["action_count"] - baseline["action_count"]]
    if before is not None and after is not None:
        deltas.append(after - before)
    if any(delta > 0 for delta in deltas):
        return "regression"
    if (before is None) != (after is None):
        return "hold"
    return "pass" if any(delta < 0 for delta in deltas) else "hold"


def evaluate_skill_pair(
    repository: ResearchRepository,
    version: dict,
    *,
    baseline_run: str,
    trial_run: str,
    split: str,
    evaluator_id: str,
) -> dict[str, Any]:
    """Bind a backtest to one stored version, task, pair of traces and evaluator."""
    if (
        not isinstance(split, str)
        or split not in BACKTEST_SPLITS
        or not all(
            isinstance(v, str) and _ID.fullmatch(v)
            for v in (baseline_run, trial_run, evaluator_id)
        )
        or not isinstance(version, dict)
        or not isinstance(version.get("object_id"), str)
        or not re.fullmatch(r"rso-[0-9a-f]{16}", version["object_id"])
    ):
        raise ResearchGitError("invalid skill evaluation parameters")
    stored = repository.get(version["object_id"])
    skill = stored["payload"]
    if (
        stored != version
        or stored["kind"] != "source_snapshot"
        or stored["state"] != "completed"
        or skill.get("protocol_kind") != "xscientist.skill-event.v1"
        or skill.get("event") != "version"
        or research_payload_issues("source_snapshot", skill)
    ):
        raise ResearchGitError("expected a stored skill version")
    training = skill.get("source_run_ids", [skill["source_run_id"]])
    if baseline_run == trial_run or {baseline_run, trial_run}.intersection(training):
        raise ResearchGitError("baseline, trial and training runs must be disjoint")
    independence = require_independent_evaluator(
        repository,
        evaluator_id=evaluator_id,
        target_ids=[stored["object_id"]],
        label="skill backtest",
    )
    ledger = ResearchRunLedger(repository)
    base, test = ledger.history(baseline_run), ledger.history(trial_run)
    if any(
        not 1 <= len(steps) <= 128
        or steps[0]["payload"]["step_type"] != "plan"
        or steps[0]["payload"]["status"] != "completed"
        for steps in (base, test)
    ):
        raise ResearchGitError("both skill evaluation runs must start with a plan")
    if (
        base[0]["payload"].get("skill_mode") is not None
        or test[0]["payload"].get("skill_mode") not in {None, "trial"}
        or any(
            "skill_trials" in step["payload"]
            for trace in (base, test)
            for step in trace
        )
    ):
        raise ResearchGitError(
            "paired evaluation requires an isolated single-skill trial"
        )
    case_hash = base[0]["payload"]["input_hash"]
    if case_hash != test[0]["payload"]["input_hash"]:
        raise ResearchGitError("skill runs must use the same plan input")
    control, treatment = base[0]["payload"], test[0]["payload"]
    if any(
        step["payload"]["step_id"] == "workflow-start"
        or "agent_call" in step["payload"]
        for trace in (base, test)
        for step in trace
    ):
        selection = {
            "skill_id": skill["skill_id"],
            "skill_artifact_hash": skill["skill_artifact_hash"],
            "use": "selected",
        }
        if (
            control["step_id"] != "workflow-start"
            or treatment["step_id"] != "workflow-start"
            or control["output_hash"] != treatment["output_hash"]
            or control["context_refs"] != treatment["context_refs"]
            or "skill_trial" in control
            or treatment.get("skill_trial") != selection
        ):
            raise ResearchGitError(
                "paired workflows require matching controls and a pinned trial"
            )
    source = [step for run in training for step in ledger.history(run)]
    if (
        [s["object_id"] for s in source] != skill["step_refs"]
        or case_hash in skill["input_hashes"]
        or any(s["payload"]["input_hash"] == case_hash for s in source)
    ):
        raise ResearchGitError("skill evaluation must be disjoint from training inputs")
    try:
        used_actions = {
            repository.get(ref)["payload"]["action_id"] for ref in skill["action_refs"]
        }
        before = _measure(
            repository, base, stored, trial=False, used_actions=used_actions
        )
        after = _measure(
            repository, test, stored, trial=True, used_actions=used_actions
        )
        pair = {
            "case_hash": case_hash,
            "baseline_run": baseline_run,
            "trial_run": trial_run,
            "baseline_steps": [s["object_id"] for s in base],
            "trial_steps": [s["object_id"] for s in test],
            "metrics": {
                "baseline": before,
                "trial": after,
                "decision": _decision(before, after),
            },
        }
        protocol_hash = canonical_content_hash(
            {
                "policy": _POLICY,
                "version_ref": stored["object_id"],
                "independence_hash": independence["receipt_hash"],
                "pair": pair,
            }
        )
        backtest = bind_skill_backtest(
            {
                **{
                    k: skill[k]
                    for k in (
                        "skill_id",
                        "skill_type",
                        "skill_artifact_hash",
                        "domain",
                        "producer_id",
                    )
                },
                "split": split,
                "passed": pair["metrics"]["decision"] == "pass",
                "evaluator_id": evaluator_id,
                "evaluator_authority": "independent_evaluator",
                "evaluator_protocol_hash": protocol_hash,
            }
        )
    except (KeyError, TypeError, ValueError, OverflowError, RecursionError):
        raise ResearchGitError("invalid skill evaluation receipts") from None
    return {**pair, "backtest": backtest}
