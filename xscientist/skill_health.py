"""Use native workflow receipts to measure reliability without reading model output.

A rejected worker response is a signal about workflow behavior. The receipt
alone cannot establish whether a procedure caused the rejection.
"""

from __future__ import annotations

import re

from ai_scientist.protocol.canonical_json import canonical_content_hash
from ai_scientist.protocol.research_vcs import research_payload_issues
from ai_scientist.utils.principal_identity import canonical_principal

from .research_git import ResearchGitError
from .research_run import ResearchRunLedger
from .research_vcs import ResearchRepository
from .skill_distill import (
    _check_action,
    _check_recovery,
    _check_step_edges,
    _reviews_result,
)

_EVENT = "xscientist.skill-event.v1"
_WINDOW = 5
_THRESHOLD = 3
_WORKERS = {"inspector", "repair_planner"}


def skill_health(observations: list[dict]) -> dict:
    """Count the last five distinct cases, retaining the first conclusion per case."""
    cases = {}
    inconclusive = duplicates = 0
    for row in observations:
        if not isinstance(row, dict):
            raise ResearchGitError("invalid skill observation")
        case, outcome = row.get("case_hash"), row.get("outcome")
        if not isinstance(case, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", case):
            raise ResearchGitError("invalid skill observation case")
        if outcome == "inconclusive":
            inconclusive += 1
        elif outcome not in ("success", "failure"):
            raise ResearchGitError("invalid skill observation outcome")
        elif case in cases:
            duplicates += 1
        else:
            cases[case] = outcome
    window = list(cases)[-_WINDOW:]
    failures = sum(cases[case] == "failure" for case in window)
    return {
        "window_size": _WINDOW,
        "failure_threshold": _THRESHOLD,
        "samples": len(window),
        "successes": len(window) - failures,
        "failures": failures,
        "inconclusive": inconclusive,
        "duplicates": duplicates,
        "case_hashes": window,
        "retire": len(window) == _WINDOW and failures >= _THRESHOLD,
    }


def _identity(payload: dict) -> tuple[str, str]:
    return payload["skill_id"], payload["skill_artifact_hash"]


def _labels(payload: dict, use: str) -> set[tuple[str, str]]:
    labels = payload.get("skill_trials", [])
    if "skill_trial" in payload:
        if "skill_trials" in payload:
            raise ResearchGitError("ambiguous skill labels")
        labels = [payload["skill_trial"]]
    if len({row["skill_id"] for row in labels}) != len(labels) or any(
        row["use"] != use for row in labels
    ):
        raise ResearchGitError("invalid skill use labels")
    return {_identity(row) for row in labels}


def _selection(repository, version, plan):
    mode = plan.get("skill_mode")
    labels = _labels(plan, "selected")
    if mode not in {"selected", "automatic"} or labels != (
        {_identity(version["payload"])} if mode == "selected" else set()
    ):
        raise ResearchGitError("skill health requires a selected or automatic workflow")
    selections = set()
    for ref in plan["context_refs"]:
        event = repository.get(ref)
        payload = event["payload"]
        if payload.get("protocol_kind") == _EVENT and payload["event"] in {
            "select",
            "rollback",
        }:
            if event["state"] != "completed":
                raise ResearchGitError("incomplete skill selection")
            selections.add(payload["version_ref"])
    if version["object_id"] not in selections:
        raise ResearchGitError("skill selection is missing from the workflow plan")
    return selections if mode == "automatic" else {version["object_id"]}


def _mounted(repository, step, allowed, finished):
    """Check that the version was present when the worker was dispatched."""
    labels = _labels(step, "activated")
    mounted = {}
    for ref in step["context_refs"]:
        payload = repository.get(ref)["payload"]
        if payload.get("protocol_kind") == _EVENT and payload["event"] == "version":
            mounted[ref] = _identity(payload)
    if (
        not allowed.issuperset(mounted)
        or len(mounted) != len(labels)
        or set(mounted.values()) != labels
    ):
        raise ResearchGitError("skill activation does not match workflow context")
    if mounted:
        start = next(
            edge["target"]
            for edge in finished["relations"]
            if edge["type"] == "supersedes"
        )
        if not set(mounted).issubset(repository.get(start)["payload"]["consumes"]):
            raise ResearchGitError("skill activation was not consumed at dispatch")
    return set(mounted)


def _verify_terminal_decisions(steps: list[dict], *, required: bool) -> None:
    """A completed judge call alone cannot certify a sufficient verdict."""
    calls = []
    repaired = False
    for index, item in enumerate(steps[1:-1], 1):
        call = item["payload"]
        agent = call.get("agent_call", {})
        if "repair_of" in agent:
            from .research_workflow import _REPAIR_HINTS
            from .workflow_comparison import JUDGE_REPAIR_HINTS

            failed = steps[index - 1]
            previous = failed["payload"]
            hints = JUDGE_REPAIR_HINTS if agent["role"] == "judge" else _REPAIR_HINTS
            # Exclude one rejected response only from the adjacency
            # check. It still counts as a disruption for skill attribution.
            if (
                repaired
                or not calls
                or agent["repair_of"] != failed["object_id"]
                or agent["role"] not in {"coordinator", "judge"}
                or previous.get("response_issue") not in hints
                or previous["status"] != "failed"
                or previous.get("error_code") != "workflow_invalid_response"
                or agent != {**previous["agent_call"], "repair_of": failed["object_id"]}
                or set(call["context_refs"])
                != {*previous["context_refs"], failed["object_id"]}
            ):
                raise ResearchGitError(f"unbound {agent['role']} repair")
            calls.pop()
            repaired = True
        calls.append(call)
    if (
        not required
        and not repaired
        and not any("workflow_decision" in call for call in calls)
    ):
        # Existing health receipts predate disposition commitments.
        return
    for call in calls:
        role = call.get("agent_call", {}).get("role")
        if role in {"judge", "coordinator"} and call["status"] == "completed":
            if "workflow_decision" not in call:
                raise ResearchGitError("missing bound workflow decision")
    stop = steps[-1]["payload"]
    final = calls[-1].get("workflow_decision", {}).get("decision")
    previous = (
        calls[-2].get("workflow_decision", {}).get("decision")
        if len(calls) > 1
        else None
    )
    if (stop["status"] == "completed") != (
        final == "stop" and previous == "sufficient"
    ):
        raise ResearchGitError("workflow stop disagrees with the final judgment")
    if (stop["status"] == "waiting") != (final == "wait") or (
        stop.get("error_code") == "workflow_judgment_required" and final != "stop"
    ):
        raise ResearchGitError("workflow stop disagrees with the coordinator")


def measure_skill_use(
    repository: ResearchRepository,
    version: dict,
    *,
    run_id: str,
    allow_ablation: bool = False,
) -> dict:
    """Replay one completed native workflow. Trial runs never supply health data."""
    if (
        not isinstance(version, dict)
        or version.get("kind") != "source_snapshot"
        or version.get("state") != "completed"
        or not isinstance(version.get("payload"), dict)
        or version["payload"].get("protocol_kind") != _EVENT
        or version["payload"].get("event") != "version"
        or research_payload_issues("source_snapshot", version["payload"])
        or not isinstance(version.get("object_id"), str)
        or not re.fullmatch(r"rso-[0-9a-f]{16}", version["object_id"])
        or repository.get(version["object_id"]) != version
    ):
        raise ResearchGitError("skill health requires a stored version")
    steps = ResearchRunLedger(repository).history(run_id)
    if not 3 <= len(steps) <= 128:
        raise ResearchGitError("missing or oversized skill workflow")
    plan, stop = steps[0]["payload"], steps[-1]["payload"]
    stop_state = (
        "running" if stop["status"] in {"blocked", "waiting"} else stop["status"]
    )
    if (
        plan["run_id"] != run_id
        or steps[0]["state"] != "completed"
        or plan["step_id"] != "workflow-start"
        or plan["step_type"] != "plan"
        or plan["status"] != "completed"
        or plan["action_ref"] is not None
        or not plan["output_hash"]
        or stop["step_type"] != "stop"
        or stop["step_id"] != "workflow-stop"
        or stop["action_ref"] is not None
        or steps[-1]["state"] != stop_state
        or stop["requires_human"] != (stop["status"] != "completed")
        or not stop["output_hash"]
        or stop["status"]
        not in {"completed", "failed", "blocked", "waiting", "interrupted"}
        or _labels(stop, "activated")
        or any("skill_mode" in s["payload"] for s in steps[1:])
    ):
        raise ResearchGitError("skill health requires a closed native workflow")
    _verify_terminal_decisions(steps, required=allow_ablation)
    if "skill_omission" in plan and not allow_ablation:
        raise ResearchGitError("an ablation cannot affect operating skill health")
    allowed = _selection(repository, version, plan)
    try:
        producer = canonical_principal(version["payload"]["producer_id"])
    except ValueError:
        raise ResearchGitError("invalid skill producer") from None
    prior, actions, receipts = set(), {}, {}
    activations, used = [], set()
    last, reviewed, disrupted = None, False, False
    call = 0
    for index, item in enumerate(steps):
        step = item["payload"]
        _check_step_edges(item, steps[index - 1]["object_id"] if index else None)
        if index == 0 or index == len(steps) - 1:
            prior.add(item["object_id"])
            continue
        if step["step_type"] == "stop":
            raise ResearchGitError("unexpected intermediate workflow stop")
        ref = step["action_ref"]
        if not ref:
            if (
                step.get("error_code") != "workflow_context_unusable"
                or step["status"] != "failed"
                or "agent_call" in step
                or _labels(step, "activated")
            ):
                raise ResearchGitError("workflow call requires an action receipt")
            disrupted = True
            call += 1
            prior.add(item["object_id"])
            continue
        receipt = _check_action(repository, step, actions, prior)
        prior.add(item["object_id"])
        receipts[ref] = receipt
        finished = actions[receipt["action_id"]]
        if (
            item["state"] != step["status"]
            or step.get("error_code") != receipt.get("error_code")
            or item["actor"] != finished["actor"]
        ):
            raise ResearchGitError("skill workflow step and action disagree")
        role = step.get("agent_call", {}).get("role")
        if role:
            call += 1
            expected = "workflow-" + canonical_content_hash(
                [run_id, call]
            ).removeprefix("sha256:")
            previous = steps[index - 1]["payload"]
            if (
                step["step_id"] != f"workflow-call-{call}"
                or receipt["action_id"] != expected
                or item["actor"]["actor_id"] != f"agent:workflow-{role}"
                or (
                    "repair_of" in step["agent_call"]
                    and receipt["parent_action_id"]
                    != receipts[previous["action_ref"]]["action_id"]
                )
                or (
                    role != "coordinator"
                    and "repair_of" not in step["agent_call"]
                    and (
                        previous["step_type"] != "delegate"
                        or previous["status"] != "completed"
                        or receipt["parent_action_id"]
                        != receipts[previous["action_ref"]]["action_id"]
                    )
                )
            ):
                raise ResearchGitError("workflow call does not belong to this run")
        elif receipt["action_type"] != "video.inspect":
            raise ResearchGitError("expected a native workflow action")
        mounted = _mounted(
            repository, step, allowed if role in _WORKERS else set(), finished
        )
        if role in _WORKERS and "skill_controls" in plan:
            expected = [
                ref
                for ref in plan["skill_controls"]["versions"][role]
                if ref != plan.get("skill_omission")
            ]
            labels = step.get(
                "skill_trials", [step["skill_trial"]] if "skill_trial" in step else []
            )
            if set(expected) != mounted or [
                _identity(repository.get(ref)["payload"]) for ref in expected
            ] != [_identity(label) for label in labels]:
                raise ResearchGitError("skill activation order differs from its plan")
        if role in _WORKERS and plan["skill_mode"] == "selected" and not mounted:
            raise ResearchGitError("worker is missing the selected skill")
        if step["status"] != "completed" and not (
            mounted and step.get("error_code") == "workflow_invalid_response"
        ):
            disrupted = True
        if mounted:
            used.update(mounted)
            if version["object_id"] in mounted:
                activations.append(item["object_id"])
            last, reviewed = item, False
        elif last and (role in _WORKERS or not role):
            # A later work result supersedes the observation being attributed.
            disrupted = True
        elif role == "judge" and last:
            work = last["payload"]
            reviewed = (
                receipt["status"] == "completed"
                and _reviews_result(
                    receipt,
                    {last["object_id"], work["action_ref"]},
                    work["output_hash"],
                )
                and producer != canonical_principal(item["actor"]["actor_id"])
            )
    if not activations:
        raise ResearchGitError("workflow has no verified activation of this skill")
    outcome, reason = "inconclusive", "unverified_outcome"
    if len(used) > 1:
        reason = "combined_use"
    elif not disrupted:
        work = last["payload"]
        if (
            stop["status"] == "completed"
            and reviewed
            and work["status"] == "completed"
            and not stop["next_action"]
        ):
            try:
                _check_recovery(steps, receipts)
            except ResearchGitError:
                pass
            else:
                outcome, reason = "success", "reviewed_completion"
        elif (
            stop["status"] in {"failed", "waiting", "blocked"}
            and stop.get("error_code")
            not in {"workflow_dispatch_limit", "workflow_video_repeated_request"}
            and work["status"] == "failed"
            and work.get("error_code") == "workflow_invalid_response"
        ):
            outcome, reason = "failure", "invalid_worker_response"
    return {
        "run_id": run_id,
        "case_hash": plan["input_hash"],
        "step_refs": [step["object_id"] for step in steps],
        "activation_refs": activations,
        "outcome": outcome,
        "reason_code": reason,
    }
