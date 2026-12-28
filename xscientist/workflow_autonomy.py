"""A bounded host coordinator for reviews of existing research assets.

Inputs are a coordinator request and its immutable context snapshot. Only
validated role outputs, source identities and lifecycle states affect routing.
No source text or specialist-authored assignment is executed as a command.
"""

from __future__ import annotations

from .research_context import _ACTIVE_EVIDENCE_STATES

COORDINATOR_POLICY = "xscientist.evidence-coordinator.v1"
_OBSERVED_KINDS = {
    "evidence",
    "experiment_attempt",
    "passage_evidence",
    "reproduction",
    "evidence_synthesis",
}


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
