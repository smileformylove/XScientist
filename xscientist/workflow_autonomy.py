"""A bounded host coordinator for reviews of existing research assets.

Inputs are a coordinator request and its immutable context snapshot. Only
validated role outputs, source identities and lifecycle states affect routing.
No source text or specialist-authored assignment is executed as a command.
"""

from __future__ import annotations

import json

from ai_scientist.utils.semantic_memory import estimate_text_tokens

from .research_context import _ACTIVE_EVIDENCE_STATES
from .research_git import ResearchGitError, _repository_read_lock
from .research_method_assets import _ACTION, _Graph, _visual_input
from .video_action_calibration import _hash

COORDINATOR_POLICY = "xscientist.evidence-coordinator.v1"
_OBSERVED_KINDS = {
    "evidence",
    "experiment_attempt",
    "passage_evidence",
    "reproduction",
    "evidence_synthesis",
}


def action_observations(repository, targets, sampled_only):
    """Read committed, frame-bound action records. Never trust a prose summary."""
    with _repository_read_lock(repository.path):
        actions = [
            ref
            for ref in targets
            if repository.get(ref)["payload"].get("protocol_kind") == _ACTION
        ]
        if sampled_only and len(actions) != len(targets):
            raise ResearchGitError(
                "sampled_observations_only requires video action evidence targets"
            )
        if not actions:
            return {}
        graph = _Graph(repository)
        records = {}
        for ref in actions:
            item = graph.active(ref, "evidence")
            data = item["payload"]
            _visual_input(graph, item, data.get("source_content_hash"))
            samples = data["samples"]
            counts = data.get("step_sample_counts")
            status = data.get("confirmation")
            pin = data.get("confirmation_hash")
            if not (
                isinstance(counts, list)
                and len(counts) == 2
                and all(type(v) is int and v >= 2 for v in counts)
                and sum(counts) == len(samples)
                and all(
                    s.get("step_index") == int(i >= counts[0])
                    for i, s in enumerate(samples)
                )
                and data.get("audio_inspected") is False
                and data.get("continuous_coverage_established") is False
                and (
                    (status == "unreviewed" and pin is None)
                    or (status in ("supported", "insufficient_support") and _hash(pin))
                )
            ):
                raise ResearchGitError("inconsistent sampled action evidence")
            times = [s["frame_ref"]["timestamp_seconds"] for s in samples]
            bounds = dict(
                start_seconds=times[0],
                last_before_seconds=times[counts[0] - 1],
                first_after_seconds=times[counts[0]],
                end_seconds=times[-1],
            )
            if any(data.get(k) != v for k, v in bounds.items()) or any(
                a >= b for a, b in zip(times, times[1:])
            ):
                raise ResearchGitError("inconsistent sampled action times")
            records[ref] = {
                "verification_status": "unverified_observation",
                **bounds,
                "source_content_hash": data["source_content_hash"],
                "query_hash": data["query_hash"],
                "step_sample_counts": counts,
                "confirmation": status,
                "audio_inspected": False,
                "continuous_coverage_established": False,
                "search_hash": data["search_hash"],
                "confirmation_hash": pin,
            }
        return records


def project_observations(context, observations, budget):
    """Specialize only the sent source view. The snapshot stays immutable."""
    for row in context["sources"]:
        if row["object_id"] in observations:
            row["summary"] = json.dumps(
                observations[row["object_id"]], separators=(",", ":")
            )
            row.pop("evidence_slice", None)
            row.pop("evidence_locator", None)
    if estimate_text_tokens(context) > budget:
        raise ResearchGitError("sampled observations exceed the role context budget")


def bound_visual_judgment(repository, output, observations, sampled_only, targets):
    """Do not forward an unconstrained claim on unverified action proposals."""
    cited = set(output["source_ids"])
    if sampled_only:
        if cited == set(observations):
            supported = sum(
                v["confirmation"] == "supported" for v in observations.values()
            )
            if supported:
                return dict(
                    verdict="sufficient",
                    source_ids=sorted(cited),
                    summary=f"Unverified sampled observations only. Second readings support {supported} of {len(cited)} proposals. Continuous coverage and audio were not established.",
                )
    else:
        for ref in cited.intersection(targets) - observations.keys():
            # Citing the underlying asset or sampled frames again cannot
            # turn an unverified proposal into a separate line of evidence.
            item = repository.get(ref)
            if (
                item["kind"] in _OBSERVED_KINDS
                and item["state"] in _ACTIVE_EVIDENCE_STATES
                and item["payload"].get("protocol_kind")
                not in {"xscientist.video-evidence.v1", "xscientist.video-evidence.v2"}
            ):
                return output
    return dict(
        verdict="needs_evidence",
        source_ids=sorted(cited),
        summary="Unverified action proposals alone cannot establish a scientific conclusion. Provide independently verified evidence.",
    )


def _observed(result):
    return {
        ref
        for observation in result.get("observations", [])
        for ref in observation["source_ids"]
    }


def choose_next_action(request: dict, snapshot: dict, *, use_skills: bool) -> dict:
    """Choose one schema-checked action, reserving capacity for a final judge."""
    targets = request["available_targets"]
    remaining = request["remaining_dispatches"]
    recent = request["recent"]
    last = recent[-1] if recent else None
    basis = {"basis_step_refs": [last["step_ref"]]} if last else {}

    def wait(reason):
        return {"action": "wait", "reason": reason, **basis}

    def delegate(role, assignment, reason):
        if remaining < 1:
            return wait("Provide dispatch capacity for the unresolved review.")
        return dict(
            action="delegate",
            role=role,
            target_ids=targets,
            assignment=assignment,
            reason=reason,
            **basis,
        )

    def judge():
        return delegate(
            "judge",
            "Check the original question independently. Cite inspected evidence and address active counterevidence. Report unresolved gaps.",
            "Validate the evidence before accepting a conclusion.",
        )

    def recover(reason):
        # Exactly one repair -> reinspection -> judgment cycle. The repair
        # remains in the last three worker calls until the cycle terminates.
        if any(c["role"] == "repair_planner" for c in recent):
            return wait(
                "Provide new evidence to resolve the gap that persisted after reinspection."
            )
        if remaining < 3:
            return wait(
                "Allow three dispatches for recovery, reinspection and judgment."
            )
        return delegate(
            "repair_planner",
            "Use the latest review gap to identify a specific check on existing sources. State required missing inputs in the handoff.",
            reason,
        )

    if last and last["status"] != "completed":
        return wait("Resolve the failed specialist call before resuming review.")

    visible = {row["object_id"]: row for row in request["context"]["sources"]}
    archived = set(snapshot["archived_history_ids"])
    if not set(targets) <= visible.keys() - archived:
        return wait(
            "Provide a narrower set of current targets visible in the evidence budget."
        )
    measured = "task_scope" in request
    video = request.get("video")
    findings = {
        row["asset_id"]
        for row in (video or {}).get("results", [])
        if row.get("findings")
    }
    if video and (video["omitted_results"] or not findings):
        return wait(
            "Provide a bounded saved video observation with frame-cited findings."
        )
    observed = {
        ref
        for ref, row in visible.items()
        if row["kind"] in _OBSERVED_KINDS and row["state"] in _ACTIVE_EVIDENCE_STATES
    }
    observed = (observed | findings) - archived
    negatives = set(snapshot["negative_knowledge_ids"])
    if not measured and not negatives <= visible.keys():
        return wait("Narrow the scope so the active counterevidence can be reviewed.")

    if last and last["role"] == "judge":
        verdict = last["result"]
        if verdict["verdict"] == "needs_evidence":
            return wait("Supply the missing evidence identified by the judge.")
        if measured and verdict["verdict"] != "sufficient":
            # A measured judge cannot see prior prose, so a plan cannot change
            # its inputs. Re-running the same measurement would add no evidence.
            return wait(
                "Repair the pinned measurement before repeating independent judgment."
            )
        if verdict["verdict"] == "needs_repair":
            return recover("The judgment calls for a targeted correction.")
        cited = set(verdict["source_ids"])
        if verdict.get("handoff", {}).get("missing_inputs"):
            return wait("Resolve the missing inputs in the final judgment.")
        if not measured:
            inspected = next(
                (
                    _observed(c["result"])
                    for c in reversed(recent)
                    if c["role"] == "inspector"
                ),
                set(),
            )
            if (
                not cited <= visible.keys() - archived
                or not cited & observed & inspected
                or not negatives <= cited
            ):
                return recover(
                    "The judgment did not reconcile current inspected sources and counterevidence."
                )
        return {
            "action": "stop",
            "reason": "The judge validated the scoped review.",
            **basis,
        }

    if request.get("scope_conflicts"):
        # The verifier alone sees the pinned measurement. Withheld claims
        # never supply decision text or basis references.
        return judge()
    if not last:
        if measured and not video and not use_skills:
            return judge()
        if remaining < 2:
            return wait("Allow an inspection and an independent judgment.")
        if not measured and len(targets) > 1 and remaining >= 5:
            return delegate(
                "planner",
                "Plan a cross-source comparison and define an observable stopping criterion.",
                "Multiple targets need a shared comparison criterion.",
            )

    if last and last["role"] == "inspector":
        result = last["result"]
        if not measured:
            if result["gaps"] or result.get("handoff", {}).get("missing_inputs"):
                return recover("Inspection found an unresolved evidence gap.")
            if not _observed(result) & observed or not negatives <= _observed(result):
                return recover("Inspect the missing active evidence or contradiction.")
        return judge()

    if last and last["role"] == "repair_planner":
        if last["result"].get("handoff", {}).get("missing_inputs"):
            return wait(
                "Supply the specific missing inputs identified by the recovery plan."
            )
        return delegate(
            "inspector",
            "Recheck the latest recovery plan against existing evidence. Cite all counterevidence and report persistent gaps.",
            "Verify the proposed repair without assuming it succeeded.",
        )

    return delegate(
        "inspector",
        "Check the task against the current evidence. Cite observations and all active counterevidence. Report missing inputs as gaps.",
        (
            "Check contradictory evidence before judgment."
            if negatives
            else "Establish which observations support the task."
        ),
    )
