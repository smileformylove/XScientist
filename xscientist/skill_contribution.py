"""Read-only, leave-one-out comparisons of recorded automatic skill workflows.

Compare a fixed set of pins, keeping their order and dropping one leaf.
The unit of evidence is one matched case. Completion and cost differences
do not identify causal effects or authorize changes to the skill library.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from ai_scientist.utils.principal_identity import canonical_principal

from .research_git import ResearchGitError, _repository_read_lock
from .research_run import ResearchRunLedger
from .research_vcs import ResearchRepository
from .skill_distill import _check_recovery, _reviews_result
from .skill_health import measure_skill_use
from .skill_library import _Snapshot

_PROTOCOL = "xscientist.skill-contribution.v1"
_COSTS = (
    "action_count",
    "consumed_seconds",
    "elapsed_ms",
    "video_inspections",
    "video_frames",
    "video_decode_operations",
)


def _pins(repo: _Snapshot, plan: dict) -> tuple[dict, list[str]]:
    """Validate historical decisions, including superseded selections."""
    controls = plan["skill_controls"]
    versions = sorted(set().union(*controls["versions"].values()))
    if len(versions) < 2:
        raise ResearchGitError("a skill contribution study requires a composition")
    pins = {}
    seen = set()
    for ref in versions:
        version = repo.version(ref)
        row = version["payload"]
        state = repo.verify(row["skill_id"])
        repo.read(ref, state)
        selections = [
            d["event_ref"]
            for d in state["decisions"]
            if d["event"] in {"select", "rollback"}
            and d["version_ref"] == ref
            and d["event_ref"] in plan["context_refs"]
        ]
        if len(selections) != 1:
            raise ResearchGitError("skill contribution requires exact selection pins")
        pins[ref] = {
            "selection_ref": selections[0],
            "skill_id": row["skill_id"],
            "skill_artifact_hash": row["skill_artifact_hash"],
        }
        for candidate in state["versions"]:
            seen.update(candidate["input_hashes"])
            seen.update(case["case_hash"] for case in candidate["evaluations"])
    if len({pin["skill_id"] for pin in pins.values()}) != len(pins):
        raise ResearchGitError("multiple versions of one skill in a comparison")
    gaps = []
    if plan["input_hash"] in seen:
        gaps.append("training_or_backtest_case")
    if not controls["responder_bound"]:
        gaps.append("unbound_responder")
    return pins, gaps


def _elapsed_ms(rows: list[dict]) -> float | None:
    clocks = [row["payload"].get("clock") for row in rows]
    if not all(clocks):
        return None
    times = [int(clock["monotonic_ns"]) for clock in clocks]
    if len({c["clock_id"] for c in clocks}) != 1 or times != sorted(times):
        raise ResearchGitError("inconsistent workflow clock")
    return (times[-1] - times[0]) / 1_000_000


def _video_cost(repo: _Snapshot, actions: list[dict], targets: list[str]) -> dict:
    """Count actual submissions. An unreceipted attempt has unknown cost."""
    from .video_evidence import _VideoArtifacts
    from .video_inspection import _INSPECTION_PROTOCOLS, _validate_inspection

    frames = decodes = reused = 0
    inspections = set()
    artifacts = _VideoArtifacts(repo) if actions else None
    for action in actions:
        records = [repo.get(ref) for ref in action["produces"]]
        records = [
            obj
            for obj in records
            if obj["payload"].get("protocol_kind") in _INSPECTION_PROTOCOLS
        ]
        if len(records) != 1:
            return dict(
                video_inspections=None,
                video_frames=None,
                video_decode_operations=None,
                video_reused_frames=None,
            )
        record = records[0]
        if record["object_id"] in inspections:
            raise ResearchGitError("repeated video inspection receipt")
        inspections.add(record["object_id"])
        _validate_inspection(repo, record, artifacts)
        payload = record["payload"]
        if any(
            item["source_id"] not in action["consumes"]
            or item["source_id"] not in targets
            for item in payload["items"]
        ):
            raise ResearchGitError("video inspection source does not match its action")
        frames += payload["frame_count"]
        preparation = payload.get("preparation")
        if preparation is None:
            decodes = reused = None
        elif decodes is not None:
            decodes += preparation["decode_operations"]
            reused += preparation["cached_frames"] + preparation["existing_frame_refs"]
    return dict(
        video_inspections=len(inspections),
        video_frames=frames,
        video_decode_operations=decodes,
        video_reused_frames=reused,
    )


def _scope(repo: _Snapshot, payload: dict, plan: dict) -> str:
    """Compare evidence and assignment without exposing text or ephemeral IDs."""
    call = payload["agent_call"]
    contexts = [repo.get(ref)["payload"] for ref in payload["context_refs"]]
    snapshots = [
        ctx
        for ctx in contexts
        if ctx.get("protocol_kind") == "research_context_snapshot"
        and ctx["context_hash"] == call["context_hash"]
    ]
    if len(snapshots) != 1 or not set(snapshots[0]["target_ids"]) <= set(
        plan["context_refs"]
    ):
        raise ResearchGitError("workflow context is outside the original case")
    snapshot = snapshots[0]
    return digest(
        {
            "role": call["role"],
            "contract_hash": call["contract_hash"],
            "prompt_hash": call["prompt_hash"],
            "targets": snapshot["target_ids"],
            "source_closure": snapshot["source_closure_hash"],
            "objectives": snapshot["evidence_objectives"],
            "budget_tokens": snapshot["budget"]["requested_tokens"],
        }
    )


def _measure(repo: _Snapshot, rows: list[dict], pins: dict) -> dict:
    plan, stop = rows[0]["payload"], rows[-1]["payload"]
    run_id = plan["run_id"]
    roles = plan["skill_controls"]["versions"]
    omit = plan.get("skill_omission")
    active = {}
    for row in rows:
        role = row["payload"].get("agent_call", {}).get("role")
        if role in roles:
            active[role] = [ref for ref in roles[role] if ref != omit]
    members = set().union(*active.values())
    if not members:
        raise ResearchGitError("no skill was exercised in the comparison")
    # This validates every predecessor and action, including its original
    # dispatch, ordered labels, consumed versions and role context.
    measure_skill_use(
        repo, repo.version(min(members)), run_id=run_id, allow_ablation=True
    )
    producers = {
        canonical_principal(repo.version(ref)["payload"]["producer_id"]) for ref in pins
    }
    actions, scopes, videos, activations = {}, {}, [], []
    prefixes, path = {}, []
    judge = work = None
    disrupted = False
    for row in rows[1:-1]:
        payload = row["payload"]
        ref = payload["action_ref"]
        if not ref:
            disrupted = True
            continue
        action = repo.get(ref)["payload"]
        actions[ref] = action
        call = payload.get("agent_call", {})
        role = call.get("role")
        scope = _scope(repo, payload, plan) if role else None
        if role:
            scopes.setdefault(role, set()).add(scope)
        # A different route before the first possible use of the omitted
        # procedure cannot be explained by that procedure.
        for member in roles.get(role, ()):
            if member not in prefixes:
                prefixes[member] = digest(path)
        path.append(
            [action["action_type"], scope, action["status"], action["output_hash"]]
        )
        if action["action_type"] == "video.inspect":
            videos.append(action)
            judge = work = None
        elif role in roles:
            judge = None
            work = row if active[role] else None
            if work:
                activations.append(
                    {
                        "step_ref": row["object_id"],
                        "action_ref": ref,
                        "role": role,
                        "version_refs": active[role],
                    }
                )
        elif role == "judge" and work:
            prior = work["payload"]
            reviewer = canonical_principal(row["actor"]["actor_id"])
            judge = None
            if (
                action["status"] == "completed"
                and reviewer not in producers
                and _reviews_result(
                    action,
                    {work["object_id"], prior["action_ref"]},
                    prior["output_hash"],
                )
            ):
                judge = row["object_id"]
        if action["status"] != "completed" and not (
            work is row and action.get("error_code") == "workflow_invalid_response"
        ):
            disrupted = True

    outcome = "unverified_outcome"
    if work and not disrupted:
        last = work["payload"]
        if (
            stop["status"] == "completed"
            and judge
            and last["status"] == "completed"
            and not stop["next_action"]
        ):
            try:
                _check_recovery(rows, actions)
            except ResearchGitError:
                outcome = "unverified_outcome"
            else:
                outcome = "reviewed_completion"
        elif (
            last["status"] == "failed"
            and last.get("error_code") == "workflow_invalid_response"
            and stop["status"] in {"blocked", "waiting"}
            and stop.get("error_code")
            in {"workflow_judgment_required", "workflow_needs_human"}
        ):
            outcome = "invalid_worker_response"
    seconds = [a["consumed_seconds"] for a in actions.values()]
    return {
        "run_id": run_id,
        "step_refs": [row["object_id"] for row in rows],
        "action_refs": list(actions),
        "judge_ref": judge,
        "activations": activations,
        "active_roles": active,
        "pre_use_hashes": prefixes,
        "scope_hashes": {role: sorted(vals) for role, vals in scopes.items()},
        "terminal_status": stop["status"],
        "outcome": outcome,
        "reviewed_completion": outcome == "reviewed_completion",
        "action_count": len(actions),
        "consumed_seconds": None if None in seconds else round(math.fsum(seconds), 6),
        "elapsed_ms": _elapsed_ms(rows),
        **_video_cost(repo, videos, plan["context_refs"]),
    }


def _compare(full: dict, arm: dict, omitted: str, gaps: list[str]) -> dict:
    roles = full["active_roles"]
    if not any(omitted in order and len(order) >= 2 for order in roles.values()):
        raise ResearchGitError("omitted member was never activated in a composition")
    if arm["active_roles"] != {
        role: [ref for ref in order if ref != omitted] for role, order in roles.items()
    }:
        raise ResearchGitError("comparison changed the participating skills or roles")
    reasons = list(gaps)
    if full["pre_use_hashes"][omitted] != arm["pre_use_hashes"][omitted]:
        reasons.append("different_route_before_use")
    for run in (full, arm):
        if run["outcome"] == "invalid_worker_response":
            failed_role = run["activations"][-1]["role"]
            if omitted not in roles[failed_role]:
                reasons.append("failure_outside_affected_role")
                break
    left, right = full["scope_hashes"], arm["scope_hashes"]
    if any(left[k] != right[k] for k in left.keys() & right.keys()):
        reasons.append("different_evidence_or_assignment")
    delta = {
        key: (
            None
            if full[key] is None or arm[key] is None
            else round(full[key] - arm[key], 6)
        )
        for key in _COSTS
    }
    if delta["elapsed_ms"] is None and delta["consumed_seconds"] is None:
        reasons.append("missing_comparable_time")
    if any(delta[key] is None for key in _COSTS if key.startswith("video_")):
        reasons.append("missing_video_receipt")
    elif full.get("video_reused_frames") != arm.get("video_reused_frames"):
        # A previous run may have warmed the cache, even if a worker first
        # requested the inspection after the omitted skill became visible.
        reasons.append("unequal_frame_reuse")
    if "unverified_outcome" in {full["outcome"], arm["outcome"]}:
        reasons.append("unverified_outcome")
    result = "inconclusive"
    if not reasons:
        if full["reviewed_completion"] != arm["reviewed_completion"]:
            result = (
                "observed_completion_with_member"
                if full["reviewed_completion"]
                else "observed_completion_without_member"
            )
        elif not full["reviewed_completion"]:
            reasons.append("neither_completed")
        else:
            # Never credit a skill for host clock jitter alone.
            signs = {1 if value > 0 else -1 for value in delta.values() if value}
            if not any(delta[k] for k in _COSTS if k != "elapsed_ms"):
                result = "no_observed_difference"
            elif len(signs) > 1:
                reasons.append("cost_tradeoff")
            else:
                result = (
                    "observed_lower_cost_with_member"
                    if -1 in signs
                    else "observed_lower_cost_without_member"
                )
    return {
        "ablated_run": arm["run_id"],
        "omitted_version_ref": omitted,
        "ablated": arm,
        "delta": delta,
        "assessment": result,
        "reasons": reasons,
    }


def evaluate_skill_contribution(
    repository: ResearchRepository, *, full_run: str, ablated_runs: Sequence[str]
) -> dict:
    """Audit one full deployment and one or more same-case single omissions."""
    runs = _validated_runs(full_run, ablated_runs)
    with _repository_read_lock(repository.path):
        return _evaluate_snapshot(
            _Snapshot(repository), full_run=full_run, ablated_runs=runs
        )


def _validated_runs(full_run: str, ablated_runs: Sequence[str]) -> tuple[str, ...]:
    if (
        isinstance(ablated_runs, (str, bytes))
        or not isinstance(ablated_runs, Sequence)
        or not 1 <= len(ablated_runs) <= 6
        or not all(
            isinstance(run, str) and run and run == run.strip()
            for run in (full_run, *ablated_runs)
        )
        or len(set((full_run, *ablated_runs))) != 1 + len(ablated_runs)
    ):
        raise ResearchGitError("expected distinct full and ablated workflow run IDs")
    return tuple(sorted(ablated_runs))


def _evaluate_snapshot(
    repo: _Snapshot, *, full_run: str, ablated_runs: tuple[str, ...]
) -> dict:
    """Replay a validated request inside the caller's repository read lock."""
    ledger = ResearchRunLedger(repo)
    rows = ledger.history(full_run)
    if not rows:
        raise ResearchGitError("missing full skill workflow")
    plan = rows[0]["payload"]
    if (
        plan.get("skill_mode") != "automatic"
        or "skill_controls" not in plan
        or "skill_omission" in plan
    ):
        raise ResearchGitError("expected a full automatic workflow with bound controls")
    pins, gaps = _pins(repo, plan)
    full = _measure(repo, rows, pins)
    comparisons = {}
    used = set(full["action_refs"])
    for run in ablated_runs:
        rows = ledger.history(run)
        if not rows:
            raise ResearchGitError("missing ablated workflow")
        candidate = rows[0]["payload"]
        omitted = candidate.get("skill_omission")
        if omitted not in pins or omitted in comparisons:
            raise ResearchGitError("each ablation must omit a distinct member")
        if any(
            candidate.get(key) != plan[key]
            for key in (
                "skill_mode",
                "input_hash",
                "output_hash",
                "context_refs",
                "skill_controls",
            )
        ):
            raise ResearchGitError("ablation must use the same case, pins and controls")
        arm = _measure(repo, rows, pins)
        if used.intersection(arm["action_refs"]):
            raise ResearchGitError("skill comparisons cannot reuse actions")
        used.update(arm["action_refs"])
        comparisons[omitted] = _compare(full, arm, omitted, gaps)
    report = {
        "protocol_kind": _PROTOCOL,
        "full_run": full_run,
        "case_hash": plan["input_hash"],
        "controls_hash": plan["output_hash"],
        "controls": plan["skill_controls"],
        "pins": pins,
        "full": full,
        "comparisons": [comparisons[k] for k in sorted(comparisons)],
        "causal_claim": False,
        "automatic_promotion_allowed": False,
        "automatic_retirement_allowed": False,
        "limitations": [
            "One matched case reports observed differences only. Neither correctness nor causality is established.",
            "Deltas are full minus ablated. Elapsed time covers host receipts. Provider fees are unknown.",
        ],
    }
    return {**report, "report_hash": digest(report)}
