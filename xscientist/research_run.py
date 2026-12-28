"""Privacy-safe, append-only indexes for one agent research run.

The run index is deliberately smaller than an action or rollout receipt.  It
records the lifecycle of a run (plan, inspect, execute, repair, ...), while
large inputs, model messages and tool output stay in their existing stores.
Each step binds only hashes and Research Object IDs, so an interrupted video
inspection or experiment can be resumed from a deterministic, attention-first
summary without copying private context into the graph.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from time import monotonic_ns
from uuid import uuid4
from typing import Any

from ai_scientist.protocol.canonical_json import canonical_content_hash
from ai_scientist.protocol.research_vcs import (
    BUILTIN_RESEARCH_PROFILES,
    RESEARCH_RELATION_TYPES,
    research_payload_issues,
)
from ai_scientist.utils.privacy import redact_sensitive_text

from .research_git import (
    ReproductionBlocked,
    ResearchGitError,
    _repository_lock,
    list_research_objects,
    reproduce_checkpoint,
    show_checkpoint,
)
from .research_vcs import ResearchRepository

RUN_PROTOCOL = "xscientist.research-run.v1"
RUN_SUMMARY_PROTOCOL = "xscientist.research-run-summary.v1"
RUN_GOAL_VIEW_PROTOCOL = "xscientist.research-run-goal-view.v1"
RUN_STEP_TYPES = ("plan", "delegate", "execute", "inspect", "repair", "judge", "stop")
RUN_STEP_STATUSES = (
    "proposed",
    "running",
    "waiting",
    "ready",
    "blocked",
    "completed",
    "failed",
    "timed_out",
    "cancelled",
    "interrupted",
)
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$")
_HASH_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_OBJECT_RE = re.compile(r"^rso-[0-9a-f]{16}$")
_MAX_RUNS = 512
_ATTENTION_STATUSES = {"waiting", "blocked"}
_GOAL_EXCEPTION_STATUSES = _ATTENTION_STATUSES | {
    "failed", "timed_out", "cancelled", "interrupted",
}
_RUN_SEMANTIC_PROFILE = BUILTIN_RESEARCH_PROFILES.get(
    "https://xscientist.io/profiles/research-run/v1"
)
if _RUN_SEMANTIC_PROFILE is None:
    # Keep this extension kind usable with older protocol runtimes that do not
    # yet ship the builtin profile.  New runtimes resolve to the canonical
    # builtin descriptor above.
    _RUN_PROFILE_CORE = {
        "schema": "xscientist.research-semantic-profile.v1",
        "uri": "https://xscientist.io/profiles/research-run/v1",
        "version": "1.0.0",
        "kinds": ["research_run"],
        "relations": list(RESEARCH_RELATION_TYPES),
    }
    _RUN_SEMANTIC_PROFILE = {
        **_RUN_PROFILE_CORE,
        "schema_digest": canonical_content_hash(_RUN_PROFILE_CORE),
    }


def _name(value: Any, *, label: str) -> str:
    result = str(value or "").strip()
    if not _NAME_RE.fullmatch(result):
        raise ResearchGitError(f"{label} is invalid")
    return result


def _hash(value: Any, *, label: str, allow_none: bool = False) -> str | None:
    if value is None and allow_none:
        return None
    if isinstance(value, str) and _HASH_RE.fullmatch(value):
        return value
    try:
        return canonical_content_hash(value)
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise ResearchGitError(f"{label} cannot be canonically hashed") from exc


def _refs(
    repository: ResearchRepository,
    values: Sequence[str],
    *,
    label: str,
) -> list[str]:
    if isinstance(values, (str, bytes)):
        raise ResearchGitError(f"{label} must be a sequence of Research Object IDs")
    if len(values) > 64:
        raise ResearchGitError(f"{label} may contain at most 64 references")
    resolved: list[str] = []
    for value in values:
        try:
            resolved_id = repository.resolve(str(value))
        except (ResearchGitError, TypeError, ValueError) as exc:
            raise ResearchGitError(f"{label} contains an unknown Research Object") from exc
        if not _OBJECT_RE.fullmatch(resolved_id):
            raise ResearchGitError(f"{label} contains an invalid Research Object ID")
        resolved.append(resolved_id)
    return sorted(set(resolved))


def _validate_payload(payload: Mapping[str, Any]) -> None:
    issues = research_payload_issues("research_run", payload, _RUN_SEMANTIC_PROFILE)
    if issues:
        raise ResearchGitError("; ".join(issues))


def _object_state(status: str) -> str:
    if status in {"completed", "failed", "timed_out", "cancelled", "interrupted"}:
        return status
    return "running"


def _step_payload(
    *,
    run_id: str,
    sequence: int,
    step_id: str,
    step_type: str,
    status: str,
    input_hash: str,
    output_hash: str | None,
    action_ref: str | None,
    context_refs: Sequence[str],
    requires_human: bool,
    next_action: str | None,
    error_code: str | None,
    goal_path: Sequence[str],
    skill_trial: Mapping[str, Any] | None,
    skill_trials: Sequence[Mapping[str, Any]] | None,
    skill_mode: str | None,
    skill_controls: Mapping[str, Any] | None,
    workflow_decision: Mapping[str, Any] | None,
    field_repair: Mapping[str, Any] | None,
    scope_check: Mapping[str, Any] | None,
    response_issue: str | None,
    skill_omission: str | None,
    agent_call: Mapping[str, Any] | None,
    clock: Mapping[str, Any] | None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "protocol_kind": RUN_PROTOCOL,
        "run_id": run_id,
        "sequence": sequence,
        "step_id": step_id,
        "step_type": step_type,
        "status": status,
        "input_hash": input_hash,
        "output_hash": output_hash,
        "action_ref": action_ref,
        # These are context-only by contract.  They do not grant permission
        # to mutate or conclude anything in the referenced objects.
        "context_refs": list(context_refs),
        "requires_human": requires_human,
        "next_action": next_action,
    }
    if error_code is not None:
        payload["error_code"] = _name(error_code, label="error_code")
    if goal_path:
        payload["goal_path"] = list(goal_path)
    if skill_trial is not None:
        payload["skill_trial"] = dict(skill_trial)
    if skill_trials is not None:
        payload["skill_trials"] = [dict(item) for item in skill_trials]
    if skill_mode is not None:
        payload["skill_mode"] = skill_mode
    if skill_controls is not None:
        payload["skill_controls"] = dict(skill_controls)
    if workflow_decision is not None:
        payload["workflow_decision"] = dict(workflow_decision)
    if field_repair is not None:
        payload["field_repair"] = dict(field_repair)
    if scope_check is not None:
        payload["scope_check"] = dict(scope_check)
    if response_issue is not None:
        payload["response_issue"] = response_issue
    if skill_omission is not None:
        payload["skill_omission"] = skill_omission
    if agent_call is not None:
        payload["agent_call"] = dict(agent_call)
    if clock is not None:
        payload["clock"] = dict(clock)
    payload["step_hash"] = _hash(payload, label="run step")
    return payload


class ResearchRunLedger:
    """Append-only run steps bound to one :class:`ResearchRepository`."""

    def __init__(
        self, repository: ResearchRepository | str, *, record_clock: bool = False
    ):
        if type(record_clock) is not bool:
            raise ResearchGitError("record_clock must be a boolean")
        self.clock_id = uuid4().hex if record_clock else None
        self.repository = (
            repository
            if isinstance(repository, ResearchRepository)
            else ResearchRepository(repository)
        )

    def history(self, run_id: str) -> list[dict[str, Any]]:
        normalized = _name(run_id, label="run_id")
        rows = [
            item
            for item in self.repository.objects(kind="research_run")
            if (item.get("payload") or {}).get("protocol_kind") == RUN_PROTOCOL
            and (item.get("payload") or {}).get("run_id") == normalized
        ]
        return _validated_run_history(rows)

    def append(
        self,
        run_id: str,
        step_id: str,
        step_type: str,
        status: str,
        input_value: Any,
        *,
        output_value: Any = None,
        action_ref: str | None = None,
        context_refs: Sequence[str] = (),
        requires_human: bool = False,
        next_action: str | None = None,
        error_code: str | None = None,
        goal_path: Sequence[str] = (),
        skill_trial: Mapping[str, Any] | None = None,
        skill_trials: Sequence[Mapping[str, Any]] | None = None,
        skill_mode: str | None = None,
        skill_controls: Mapping[str, Any] | None = None,
        workflow_decision: Mapping[str, Any] | None = None,
        field_repair: Mapping[str, Any] | None = None,
        scope_check: Mapping[str, Any] | None = None,
        response_issue: str | None = None,
        skill_omission: str | None = None,
        agent_call: Mapping[str, Any] | None = None,
        sequence: int | None = None,
        actor_id: str = "agent:xscientist",
    ) -> dict[str, Any]:
        """Append one run step, returning the existing object for an idempotent retry."""

        normalized_run = _name(run_id, label="run_id")
        normalized_step = _name(step_id, label="step_id")
        normalized_type = str(step_type or "").strip().lower()
        if normalized_type not in RUN_STEP_TYPES:
            raise ResearchGitError("step_type is invalid")
        normalized_status = str(status or "").strip().lower()
        if normalized_status not in RUN_STEP_STATUSES:
            raise ResearchGitError("status is invalid")
        if type(requires_human) is not bool:
            raise ResearchGitError("requires_human must be a boolean")
        if not isinstance(goal_path, Sequence) or isinstance(goal_path, (str, bytes)):
            raise ResearchGitError("goal_path must be a sequence of goal IDs")
        for label, value in (
            ("skill_trial", skill_trial),
            ("agent_call", agent_call),
            ("skill_controls", skill_controls),
            ("workflow_decision", workflow_decision),
            ("field_repair", field_repair),
            ("scope_check", scope_check),
        ):
            if value is not None and not isinstance(value, Mapping):
                raise ResearchGitError(f"{label} must be a mapping")
        if skill_trials is not None and (
            not isinstance(skill_trials, (tuple, list))
            or not 2 <= len(skill_trials) <= 3
            or any(not isinstance(item, Mapping) for item in skill_trials)
        ):
            raise ResearchGitError("skill_trials must contain two or three skill activations")
        if next_action is not None:
            next_action = _name(next_action, label="next_action")
        normalized_actor = _name(actor_id, label="actor_id")
        if sequence is not None and (type(sequence) is not int or sequence < 0):
            raise ResearchGitError("sequence must be a non-negative integer")
        input_hash = _hash(input_value, label="input")
        output_hash = _hash(output_value, label="output", allow_none=True)

        with _repository_lock(self.repository.path):
            rows = self.history(normalized_run)
            expected_sequence = len(rows)
            actual_sequence = expected_sequence if sequence is None else sequence
            action = None
            if action_ref is not None:
                try:
                    action = self.repository.resolve(action_ref, kind="research_action")
                except (ResearchGitError, TypeError, ValueError) as exc:
                    raise ResearchGitError("action_ref must resolve to a research_action") from exc
            contexts = _refs(self.repository, context_refs, label="context_refs")
            clock = None
            if actual_sequence < expected_sequence:
                # Idempotent retries must keep the original receipt timestamp.
                clock = rows[actual_sequence]["payload"].get("clock")
            elif self.clock_id is None and rows and "clock" in rows[-1]["payload"]:
                raise ResearchGitError("cannot append an untimed step to a clocked run")
            elif self.clock_id is not None:
                stamp = monotonic_ns()
                previous = rows[-1]["payload"].get("clock") if rows else None
                if rows and (
                    not previous
                    or previous["clock_id"] != self.clock_id
                    or int(previous["monotonic_ns"]) > stamp
                ):
                    raise ResearchGitError("run clock changed or moved backwards")
                clock = {"clock_id": self.clock_id, "monotonic_ns": str(stamp)}
            payload = _step_payload(
                clock=clock,
                run_id=normalized_run,
                sequence=actual_sequence,
                step_id=normalized_step,
                step_type=normalized_type,
                status=normalized_status,
                input_hash=str(input_hash),
                output_hash=output_hash,
                action_ref=action,
                context_refs=contexts,
                requires_human=requires_human,
                next_action=next_action,
                error_code=error_code,
                goal_path=goal_path,
                skill_trial=skill_trial,
                skill_trials=skill_trials,
                skill_mode=skill_mode,
                skill_controls=skill_controls,
                workflow_decision=workflow_decision,
                field_repair=field_repair,
                scope_check=scope_check,
                response_issue=response_issue,
                skill_omission=skill_omission,
                agent_call=agent_call,
            )
            if actual_sequence != expected_sequence:
                if 0 <= actual_sequence < expected_sequence:
                    existing = rows[actual_sequence]
                    if (existing.get("payload") or {}).get("step_hash") == payload["step_hash"]:
                        return existing
                raise ResearchGitError("research run sequence must advance by one")
            relations: list[dict[str, str]] = []
            if rows:
                relations.append({"type": "supersedes", "target": rows[-1]["object_id"]})
            if action is not None:
                relations.append({"type": "consumes", "target": action, "role": "action"})
            relations.extend(
                {"type": "consumes", "target": ref, "role": "context_only"}
                for ref in contexts
            )
            result = self.repository.record(
                "research_run",
                payload,
                state=_object_state(normalized_status),
                relations=relations,
                actor={"actor_id": normalized_actor, "authority": "research_agent"},
                semantic_profile=_RUN_SEMANTIC_PROFILE,
            )
            return self.repository.get(result.object_id)


def list_research_run(
    repo: str | ResearchRepository, run_id: str
) -> list[dict[str, Any]]:
    return ResearchRunLedger(repo).history(run_id)


def _validated_run_history(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows.sort(key=lambda item: item["payload"]["sequence"])
    for expected, item in enumerate(rows):
        payload = item["payload"]
        if payload["sequence"] != expected:
            raise ResearchGitError("research run sequence is not contiguous")
        _validate_payload(payload)
    return rows


def _run_histories(
    repo: str | Path | ResearchRepository,
) -> dict[str, list[dict[str, Any]]]:
    path = repo.path if isinstance(repo, ResearchRepository) else repo
    histories: dict[str, list[dict[str, Any]]] = {}
    for item in list_research_objects(path, kind="research_run"):
        payload = item["payload"]
        if payload["protocol_kind"] == RUN_PROTOCOL:
            histories.setdefault(payload["run_id"], []).append(item)
    if len(histories) > _MAX_RUNS:
        raise ResearchGitError("research run index exceeds its safety limit")
    return histories


def _attention_steps(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    latest_by_step = {row["payload"]["step_id"]: row for row in rows}
    pending = [
        row
        for row in latest_by_step.values()
        if row["payload"]["requires_human"]
        or row["payload"]["status"] in _ATTENTION_STATUSES
    ]
    return sorted(
        pending,
        key=lambda row: (
            not row["payload"]["requires_human"],
            row["payload"]["sequence"],
        ),
    )


def summarize_research_run(
    repo: str | ResearchRepository,
    run_id: str,
) -> dict[str, Any]:
    """Return an attention-first, payload-free view of one run."""

    rows = list_research_run(repo, run_id)
    if not rows:
        raise ResearchGitError(f"no research run found for {run_id}")
    return _summarize_run_history(rows)


def _summarize_run_history(rows: list[dict[str, Any]]) -> dict[str, Any]:
    latest = rows[-1]["payload"]
    attention = [
        {
            key: row["payload"][key]
            for key in (
                "sequence",
                "step_id",
                "step_type",
                "status",
                "requires_human",
                "next_action",
            )
        }
        for row in _attention_steps(rows)
    ]
    context_refs = sorted(
        {ref for row in rows for ref in row["payload"].get("context_refs") or []}
    )
    action_refs = sorted(
        {
            str(ref)
            for row in rows
            if (ref := row["payload"].get("action_ref"))
        }
    )
    core = {
        "protocol_kind": RUN_SUMMARY_PROTOCOL,
        "run_id": latest["run_id"],
        "status": latest["status"],
        "sequence": latest["sequence"],
        "current_step": {
            "step_id": latest["step_id"],
            "step_type": latest["step_type"],
            "status": latest["status"],
        },
        "step_count": len(rows),
        "attention_required": bool(attention),
        "attention": attention,
        "context_refs": context_refs,
        "action_refs": action_refs,
        "raw_content_included": False,
    }
    return {**core, "summary_hash": canonical_content_hash(core)}


def build_research_run_goal_view(
    repo: str | ResearchRepository,
    run_id: str,
) -> dict[str, Any]:
    """Project explicit run goals and all their step receipts into a read-only tree."""

    rows = list_research_run(repo, run_id)
    if not rows:
        raise ResearchGitError(f"no research run found for {run_id}")

    goals: list[dict[str, Any]] = []
    unassigned_steps: list[dict[str, Any]] = []
    nodes: dict[tuple[str, ...], dict[str, Any]] = {}
    for row in rows:
        payload = row["payload"]
        goal_path = tuple(payload.get("goal_path", ()))
        children = goals
        steps = unassigned_steps
        for depth, goal_id in enumerate(goal_path, start=1):
            prefix = goal_path[:depth]
            node = nodes.get(prefix)
            if node is None:
                node = {
                    "goal_id": goal_id,
                    "step_count": 0,
                    "steps": [],
                    "children": [],
                }
                nodes[prefix] = node
                children.append(node)
            node["step_count"] += 1
            children = node["children"]
            steps = node["steps"]
        steps.append(
            {
                "run_step_ref": row["object_id"],
                "sequence": payload["sequence"],
                "step_id": payload["step_id"],
                "step_type": payload["step_type"],
                "status": payload["status"],
                "exception": bool(
                    payload["requires_human"]
                    or payload.get("error_code")
                    or payload["status"] in _GOAL_EXCEPTION_STATUSES
                ),
                "requires_human": payload["requires_human"],
                "next_action": payload["next_action"],
                "error_code": payload.get("error_code"),
                "action_ref": payload["action_ref"],
                "context_refs": payload["context_refs"],
                "skill_trial": payload.get("skill_trial"),
                **{
                    key: payload[key]
                    for key in (
                        "skill_trials", "skill_mode", "skill_controls", "skill_omission",
                        "response_issue", "workflow_decision", "field_repair", "scope_check",
                    )
                    if key in payload
                },
                **({"agent_call": payload["agent_call"]} if "agent_call" in payload else {}),
            }
        )
    core = {
        "protocol_kind": RUN_GOAL_VIEW_PROTOCOL,
        "run_id": rows[-1]["payload"]["run_id"],
        "step_count": len(rows),
        "goals": goals,
        "unassigned_steps": unassigned_steps,
        "raw_content_included": False,
    }
    return {**core, "view_hash": canonical_content_hash(core)}


def list_research_runs(repo: str | ResearchRepository) -> list[dict[str, Any]]:
    return [
        _summarize_run_history(_validated_run_history(rows))
        for _, rows in sorted(_run_histories(repo).items())
    ]


def list_research_run_attention(repo: str | Path) -> list[dict[str, Any]]:
    """List unresolved run steps and the exact objects behind them."""

    items = []
    for run_id, rows in sorted(_run_histories(repo).items()):
        for row in _attention_steps(_validated_run_history(rows)):
            step = row["payload"]
            items.append(
                {
                    "run_id": run_id,
                    "step_id": step["step_id"],
                    "status": step["status"],
                    "goal_path": step.get("goal_path", []),
                    "requires_human": step["requires_human"],
                    "next_action": step["next_action"],
                    "error_code": step.get("error_code"),
                    "run_step_ref": row["object_id"],
                    "action_ref": step["action_ref"],
                    "context_refs": step["context_refs"],
                }
            )
    return items


def reproduce_tracked_run(
    repo: str | Path,
    *,
    run_id: str,
    commit: str,
    destination: str | Path,
    timeout_seconds: int,
    environment_policy: str | None,
) -> dict[str, Any]:
    """Index the outcome of an explicit computational rerun."""

    run_id = _name(run_id, label="run_id")
    if redact_sensitive_text(run_id) != run_id:
        raise ResearchGitError("run_id must be a public identifier")
    repository = ResearchRepository(repo)
    ledger = ResearchRunLedger(repository)
    source = show_checkpoint(repository.path, commit)
    input_binding = {
        "commit": source["commit"],
        "checkpoint_hash": source["checkpoint"].get("content_hash"),
        "environment_policy": environment_policy or "strict",
        "timeout_seconds": timeout_seconds,
    }

    def record(
        status: str,
        error_code: str | None,
        receipt_hash: str | None = None,
        *,
        next_action: str = "reproduction.inspect",
    ) -> dict[str, Any]:
        return ledger.append(
            run_id,
            "reproduce-checkpoint",
            "execute",
            status,
            input_binding,
            output_value=receipt_hash,
            goal_path=("reproduce", "rerun-checkpoint"),
            requires_human=error_code is not None,
            next_action=next_action if error_code else None,
            error_code=error_code,
        )

    try:
        result = reproduce_checkpoint(
            repository.path,
            commit=source["commit"],
            destination=destination,
            execute=True,
            timeout_seconds=timeout_seconds,
            environment_policy=environment_policy,
        )
    except ReproductionBlocked as exc:
        record("blocked", exc.code, next_action=exc.next_action)
        raise
    except (ResearchGitError, OSError):
        record("blocked", "reproduction_blocked")
        raise
    except KeyboardInterrupt:
        record("interrupted", "reproduction_interrupted")
        raise
    receipt = result["receipt"]
    if receipt["timed_out"]:
        status, error_code = "timed_out", "reproduction_timed_out"
    elif receipt["verdict"] == "passed":
        status, error_code = "completed", None
    elif receipt["verdict"] == "warning":
        status, error_code = "waiting", "reproduction_environment_drift"
    else:
        status, error_code = "failed", "reproduction_command_failed"
    step = record(status, error_code, receipt["content_hash"])
    result["tracked_run"] = {"run_id": run_id, "run_step_ref": step["object_id"]}
    return result


__all__ = [
    "RUN_PROTOCOL",
    "RUN_STEP_STATUSES",
    "RUN_STEP_TYPES",
    "ResearchRunLedger",
    "build_research_run_goal_view",
    "list_research_run",
    "list_research_run_attention",
    "list_research_runs",
    "reproduce_tracked_run",
    "summarize_research_run",
]
