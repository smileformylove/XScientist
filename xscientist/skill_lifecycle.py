"""Fold a Skill's append-only event history into an advisory selection."""

from __future__ import annotations

import re

from .research_git import ResearchGitError

MAX_SKILL_EVENTS = 256

REASON_CODES = {
    "select": ("validated",),
    "retire": ("superseded", "unsafe", "obsolete", "manual"),
    "rollback": ("regression", "unsafe", "manual"),
}

_SLUG = re.compile(r"(?=.{1,64}\Z)[a-z0-9]+(?:-[a-z0-9]+)*")
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}")
_REF = re.compile(r"rso-[0-9a-f]{16}")
_HASH = re.compile(r"sha256:[0-9a-f]{64}")


def _field(value: object, pattern: re.Pattern) -> str:
    if not isinstance(value, str) or not pattern.fullmatch(value):
        raise ResearchGitError("invalid Skill identifier, reference or digest")
    return value


def _version(row: dict, ref: str, number: int, parent: str | None) -> dict:
    from ai_scientist.utils.evolution_harness import SKILL_TYPES
    from .skill_health import skill_health

    inputs = row.get("input_hashes")
    if (
        type(row.get("version")) is not int
        or row["version"] != number
        or "parent_ref" not in row
        or row["parent_ref"] != parent
        or not isinstance(row.get("skill_type"), str)
        or row["skill_type"] not in SKILL_TYPES
        or not isinstance(inputs, list)
        or not 1 <= len(inputs) <= 128
    ):
        raise ResearchGitError("invalid Skill version, parent, type or inputs")
    hashes = [_field(digest, _HASH) for digest in inputs]
    if len(hashes) != len(set(hashes)):
        raise ResearchGitError("duplicate Skill input hash")
    primary = _field(row.get("source_run_id"), _ID)
    sources = row.get("source_run_ids", [primary])
    if not isinstance(sources, list) or not 1 <= len(sources) <= 8:
        raise ResearchGitError("invalid skill training sources")
    sources = [_field(source, _ID) for source in sources]
    if primary != sources[0] or sources != sorted(set(sources)):
        raise ResearchGitError("expected unique ordered skill training sources")
    return {
        "version_ref": ref,
        "version": number,
        "parent_ref": parent,
        **({"improvement": row["improvement"]} if "improvement" in row else {}),
        "skill_artifact_hash": _field(row.get("skill_artifact_hash"), _HASH),
        "skill_type": row["skill_type"],
        "producer_id": _field(row.get("producer_id"), _ID),
        "source_run_id": primary,
        "source_run_ids": sources,
        "input_hashes": hashes,
        "evaluations": [],
        "observations": [],
        "health": skill_health([]),
        "status": "candidate",
        "historical_verified": False,
        "holdout_verified": False,
        "independent_evaluator_verified": False,
        "quarantine_reasons": [],
        "ever_selected": False,
        "retired_by": None,
    }


def _evaluation(row: dict, ref: str, version: dict) -> dict:
    from ai_scientist.utils.evolution_harness import bind_skill_backtest

    evidence = row.get("evaluation")
    if not isinstance(evidence, dict) or not isinstance(evidence.get("backtest"), dict):
        raise ResearchGitError("expected a paired Skill evaluation")
    supplied = evidence["backtest"]
    try:
        bound = bind_skill_backtest(
            {key: value for key, value in supplied.items() if key != "backtest_hash"}
        )
    except (TypeError, ValueError, RecursionError):
        raise ResearchGitError("invalid Skill backtest") from None
    if (
        bound != supplied
        or bound["skill_id"] != row["skill_id"]
        or bound["domain"] != row["domain"]
        or any(
            bound[key] != version[key]
            for key in ("producer_id", "skill_type", "skill_artifact_hash")
        )
    ):
        raise ResearchGitError("Skill backtest does not match its version")
    return {
        "evaluation_ref": ref,
        "case_hash": _field(evidence.get("case_hash"), _HASH),
        "baseline_run": _field(evidence.get("baseline_run"), _ID),
        "trial_run": _field(evidence.get("trial_run"), _ID),
        "backtest": bound,
    }


def _assess(version: dict) -> None:
    # The harness's domain/split test requires *every* row to pass independently.
    # A missing split is pending. A failed or non-independent row is permanent.
    from ai_scientist.utils.evolution_harness import _split_validation

    reasons = []
    independent = True
    for split in ("historical", "holdout"):
        rows = [
            item["backtest"]
            for item in version["evaluations"]
            if item["backtest"]["split"] == split
        ]
        passed, external = _split_validation(rows)
        version[f"{split}_verified"] = passed
        independent &= external
        if rows and not passed:
            reasons.append(f"{split}_validation_incomplete")
        if rows and not external:
            reasons.append("independent_evaluator_missing")
    version["independent_evaluator_verified"] = independent
    version["quarantine_reasons"] = sorted(set(reasons))
    if reasons:
        version["status"] = "quarantined"
    elif version["historical_verified"] and version["holdout_verified"]:
        version["status"] = "reusable"


def reduce_skill_history(events: list[dict]) -> dict:
    """Validate ordered receipts for a single Skill and resolve its current version.

    Storage verifies Research Object identities, relations and paired run receipts.
    Here the event chain and version lineage are separate: intervening evaluations
    and decisions advance the event head without changing a version's parent.
    Selection permits advisory retrieval only. No Skill code is loaded or run.
    """
    if not isinstance(events, list) or not 1 <= len(events) <= MAX_SKILL_EVENTS:
        raise ResearchGitError("expected 1 to 256 Skill events")
    from .skill_health import skill_health

    versions = {}
    observed_runs = set()
    observed_cases = set()
    selection = None
    decisions = []
    seen = set()
    artifacts = set()
    inputs = set()
    sources = set()
    splits = {}
    baselines = {}
    trials = set()
    cases = set()
    head = parent = current = None
    selected_number = 0
    for sequence, event in enumerate(events):
        if not isinstance(event, dict) or not isinstance(event.get("payload"), dict):
            raise ResearchGitError("invalid Skill event")
        ref = _field(event.get("object_id"), _REF)
        row = event["payload"]
        if not sequence:
            skill = _field(row.get("skill_id"), _SLUG)
            domain = _field(row.get("domain"), _SLUG)
        if (
            ref in seen
            or row.get("skill_id") != skill
            or row.get("domain") != domain
            or type(row.get("sequence")) is not int
            or row["sequence"] != sequence
            or "previous_ref" not in row
            or row["previous_ref"] != head
        ):
            raise ResearchGitError("inconsistent Skill identity or event chain")
        head = ref
        seen.add(ref)
        kind = row.get("event")
        if kind == "version":
            # Audit variants may share the selected parent, but only within a
            # contiguous family derived from the exact same frozen treatment.
            change = row.get("improvement")
            if (
                isinstance(change, dict)
                and change.get("method") == "metric_audit.v1"
                and parent != current
            ):
                latest = versions.get(parent, {})
                sibling = latest.get("improvement", {})
                if (
                    latest.get("parent_ref") != current
                    or {**sibling, "fixes": change.get("fixes")} != change
                ):
                    raise ResearchGitError("expected the same pinned audit family")
                parent = current
            version = _version(row, ref, len(versions) + 1, parent)
            if "improvement" in row:
                change = row["improvement"]
                prior = versions.get(parent)
                if not isinstance(change, dict) or not prior:
                    raise ResearchGitError("invalid skill revision")
                if change.get("method") == "metric_audit.v1":
                    from ai_scientist.protocol.research_vcs import (
                        research_payload_issues,
                    )

                    if (
                        current != parent
                        or prior["status"] != "reusable"
                        or selection != change.get("selection_ref")
                        or research_payload_issues("source_snapshot", row)
                    ):
                        raise ResearchGitError(
                            "expected an audit of the selected parent"
                        )
                elif change.get("method") == "scientific_outcomes.v1":
                    from ai_scientist.protocol.research_vcs import (
                        research_payload_issues,
                    )

                    refs = change.get("observation_refs")
                    if (
                        current != parent
                        or prior["status"] != "reusable"
                        or research_payload_issues("source_snapshot", row)
                        or len(
                            {
                                obs["case_hash"]
                                for obs in prior["observations"]
                                if obs["outcome"] == "success"
                                and obs["observation_ref"] in refs
                            }
                        )
                        != len(refs)
                    ):
                        raise ResearchGitError(
                            "revision requires distinct reviewed observations on the selected parent"
                        )
                elif change.get("method") != "worker_contract.v1" or not any(
                    failure["observation_ref"] == change.get("observation_ref")
                    and failure["run_id"] == change.get("run_id")
                    and failure["outcome"] == "failure"
                    and failure.get("activation_refs")
                    and failure["activation_refs"][-1] == change.get("failed_step_ref")
                    for failure in prior["observations"]
                ):
                    raise ResearchGitError(
                        "revision requires a prior failure on its parent"
                    )
            training = set(version["source_run_ids"])
            artifact = version["skill_artifact_hash"]
            if artifact in artifacts:
                raise ResearchGitError("duplicate Skill artifact")
            if (
                training.intersection(baselines)
                or training.intersection(trials)
                or any(case in splits for case in version["input_hashes"])
            ):
                raise ResearchGitError("Skill training and evaluation must be disjoint")
            sources.update(training)
            artifacts.add(artifact)
            inputs.update(version["input_hashes"])
            versions[ref] = version
            parent = ref
            continue

        target = _field(row.get("version_ref"), _REF)
        version = versions.get(target)
        if version is None or version["retired_by"] is not None:
            raise ResearchGitError("unknown or retired Skill version")
        if kind == "observation":
            observation = row.get("observation")
            if (
                current != target
                or row.get("selection_ref") != selection
                or row.get("policy") != "xscientist.skill-health.v1"
                or not isinstance(observation, dict)
            ):
                raise ResearchGitError(
                    "skill observation requires the current selection"
                )
            run = _field(observation.get("run_id"), _ID)
            case = _field(observation.get("case_hash"), _HASH)
            if (
                run in sources
                or run in baselines
                or run in trials
                or run in observed_runs
                or case in inputs
                or case in splits
            ):
                raise ResearchGitError(
                    "skill observation requires a fresh operating case"
                )
            observed_cases.add(case)
            observed_runs.add(run)
            version["observations"].append({**observation, "observation_ref": ref})
            health = skill_health(version["observations"])
            version["health"] = health
            if health["retire"]:
                # The triggering receipt is the retirement decision. This cannot
                # leave a selection active if a second write were to fail.
                version.update(status="retired", retired_by=ref)
                current = None
                decisions.append(
                    {
                        "event_ref": ref,
                        "event": "retire",
                        "version_ref": target,
                        "reason_code": "sustained_failures",
                    }
                )
            continue
        if kind == "evaluation":
            item = _evaluation(row, ref, version)
            case = item["case_hash"]
            split = item["backtest"]["split"]
            baseline, trial = item["baseline_run"], item["trial_run"]
            if (
                case in inputs
                or case in observed_cases
                or baseline in observed_runs
                or trial in observed_runs
                or splits.get(case, split) != split
                or (target, case) in cases
            ):
                raise ResearchGitError("repeated or contaminated Skill evaluation case")
            if (
                baseline == trial
                or baseline in sources
                or trial in sources
                or baseline in trials
                or trial in trials
                or trial in baselines
                or baselines.get(baseline, case) != case
            ):
                raise ResearchGitError("invalid Skill baseline or trial run binding")
            splits[case] = split
            cases.add((target, case))
            baselines[baseline] = case
            trials.add(trial)
            version["evaluations"].append(item)
            _assess(version)
            if current == target and version["status"] != "reusable":
                current = None
            continue

        reason = row.get("reason_code")
        from .skill_rollback import ACTOR, REASON, proof

        guard = row.get("health_guard")
        if reason == REASON or "health_guard" in row:
            if (
                kind != "rollback"
                or reason != REASON
                or not isinstance(guard, dict)
                or not isinstance(guard.get("child_ref"), str)
                or current is not None
                or MAX_SKILL_EVENTS - sequence <= 2
                or not isinstance(event.get("actor"), dict)
                or event["actor"].get("actor_id") != ACTOR
                or guard != proof(versions, events[:sequence], guard["child_ref"])
                or target != versions[guard["child_ref"]]["parent_ref"]
            ):
                raise ResearchGitError("invalid automatic Skill rollback proof")
        elif not isinstance(kind, str) or reason not in REASON_CODES.get(kind, ()):
            raise ResearchGitError("invalid Skill decision or reason code")
        if kind == "retire":
            version.update(status="retired", retired_by=ref)
            if current == target:
                current = None
        else:
            if version["status"] != "reusable":
                raise ResearchGitError("Skill selection requires a reusable version")
            # Keep the last selection even if a failure has revoked the pointer.
            # This permits explicit recovery without silently choosing a fallback.
            number = version["version"]
            if kind == "rollback":
                if not version["ever_selected"] or number >= selected_number:
                    raise ResearchGitError(
                        "rollback needs a previously selected older Skill"
                    )
            elif number <= selected_number:
                raise ResearchGitError("Skill selection must advance the version")
            version["ever_selected"] = True
            current = target
            selection = ref
            selected_number = number
        decisions.append(
            {
                "event_ref": ref,
                "event": kind,
                "version_ref": target,
                "reason_code": reason,
                **({"health_guard": guard} if guard else {}),
            }
        )
    remaining = MAX_SKILL_EVENTS - len(events)
    if not remaining and current is not None:
        # A full history must never strand a selected version that can no
        # longer be withdrawn in response to a regression or a safety issue.
        raise ResearchGitError(
            "reserve the final skill event to withdraw the active version"
        )
    return {
        "skill_id": skill,
        "domain": domain,
        "event_count": len(events),
        "remaining_events": remaining,
        "operating_available": current is not None and remaining > 1,
        "head_ref": head,
        "current_ref": current,
        "selection_ref": selection if current else None,
        "versions": list(versions.values()),
        "decisions": decisions,
        "automatic_application_allowed": False,
        "production_promotion_allowed": False,
        "requires_fresh_evolution_gate": True,
    }
