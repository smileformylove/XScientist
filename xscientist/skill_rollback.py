"""Recover a previously selected parent from a verified health retirement."""

from __future__ import annotations

from .research_git import (
    ResearchGitError,
    _head,
    _repository_lock,
    _repository_read_lock,
)

ACTOR = "tool:skill-health-rollback"
REASON = "sustained_failures"
POLICY = "xscientist.skill-auto-rollback.v1"


def _require(condition, message):
    if not condition:
        raise ResearchGitError(message)


def proof(versions, events, child_ref):
    """Derive the only valid rollback proof from the event prefix, also on replay."""
    child = versions.get(child_ref)
    _require(child and events, "expected the retired child version")
    trigger = events[-1]
    parent = versions.get(child["parent_ref"])
    _require(
        child["status"] == "retired"
        and child["health"]["retire"]
        and trigger["object_id"] == child["retired_by"]
        and trigger["payload"]["event"] == "observation"
        and trigger["payload"]["version_ref"] == child_ref,
        "expected the latest automatic health retirement of this child",
    )
    _require(
        parent
        and parent["ever_selected"]
        and parent["status"] == "reusable"
        and parent["historical_verified"]
        and parent["holdout_verified"]
        and parent["independent_evaluator_verified"]
        and not parent["health"]["retire"]
        and parent["health"]["failures"] < parent["health"]["failure_threshold"],
        "expected the previously selected, healthy and verified direct parent",
    )
    selections = [
        event for event in events if event["payload"]["event"] in ("select", "rollback")
    ]
    _require(
        len(selections) >= 2
        and selections[-1]["payload"]["event"] == "select"
        and selections[-1]["payload"]["version_ref"] == child_ref
        and selections[-2]["payload"]["version_ref"] == parent["version_ref"],
        "only an explicit selection replacing its direct parent can trigger recovery",
    )
    selection = selections[-1]["object_id"]
    epochs = {
        event["object_id"]: event["payload"]["selection_ref"]
        for event in events
        if event["payload"]["event"] == "observation"
    }
    # Match skill_health's first conclusive result per case. Every vote in
    # its final window must come from this specific selection epoch.
    first = {}
    for obs in child["observations"]:
        if obs["outcome"] in ("success", "failure"):
            first.setdefault(obs["case_hash"], obs)
    votes = [first[case] for case in child["health"]["case_hashes"]]
    _require(
        all(epochs[item["observation_ref"]] == selection for item in votes)
        and votes[-1]["observation_ref"] == child["retired_by"]
        and sum(
            item["outcome"] == "failure"
            and item.get("reason_code") == "invalid_worker_response"
            and bool(item.get("activation_refs"))
            for item in votes
        )
        >= child["health"]["failure_threshold"],
        "expected distinct rejected worker receipts from this selection",
    )
    return {
        "policy": POLICY,
        "child_ref": child_ref,
        "child_selection_ref": selection,
        "parent_selection_ref": selections[-2]["object_id"],
        "observation_refs": [item["observation_ref"] for item in votes],
    }


def _verify_committed(repo, snapshot, events):
    from .research_commands import _ensure_direct_save_is_safe
    from .skill_evidence import _Committed

    try:
        _ensure_direct_save_is_safe(repo, commit=True)
    except ResearchGitError:
        raise ResearchGitError(
            "rollback requires a clean research worktree with committed sources"
        ) from None
    head = _head(repo.path)
    _require(
        head and repo.show(head).get("checkpoint_hash_valid") is True,
        "commit and verify all rollback sources",
    )
    graph = _Committed(repo, head)
    _require(
        all(graph.get(event["object_id"]) == event for event in events)
        and all(graph.get(ref) == row for ref, row in snapshot._by_id.items()),
        "rollback sources are not committed",
    )


def after_observation(library, observed):
    """Keep the verified observation even if optional recovery cannot complete."""
    if observed["status"] != "retired" or not observed["health"]["retire"]:
        result = {"status": "skipped", "reason_code": "no_health_retirement"}
    else:
        try:
            result = recover(
                library,
                observed["version_ref"],
                True,
                trigger_ref=observed["event_ref"],
            )
        except Exception:
            # The observation already exists. A retry can verify the last
            # event even if the previous checkpoint response was interrupted.
            result = {"status": "blocked", "reason_code": "rollback_unavailable"}
    if result["status"] == "applied":
        observed = {
            **observed,
            "current_ref": result["current_ref"],
            "remaining_events": observed["remaining_events"] - 1,
        }
    return {**observed, "auto_rollback": result}


def recover(library, child_ref, apply, *, trigger_ref=None):
    from .skill_library import _Snapshot

    _require(
        type(apply) is bool and isinstance(child_ref, str),
        "provide an exact child version and boolean apply flag",
    )
    repo = library.repo
    with (_repository_lock if apply else _repository_read_lock)(repo.path):
        snapshot = _Snapshot(repo)
        row = snapshot.version(child_ref)["payload"]
        state = snapshot.verify(row["skill_id"])
        events = snapshot.groups[row["skill_id"]]
        last = events[-1]
        existing = last["payload"].get("health_guard")
        if trigger_ref is not None:
            latest = existing["observation_refs"][-1] if existing else last["object_id"]
            if latest != trigger_ref:
                return {"status": "skipped", "reason_code": "not_retirement_trigger"}
        if existing is not None:
            _require(
                existing["child_ref"] == child_ref and state["operating_available"],
                "a different or unavailable version was restored",
            )
            guard = existing
        else:
            _require(
                not state["current_ref"] and state["remaining_events"] > 2,
                "expected a revoked selection and room to monitor the fallback",
            )
            versions = {v["version_ref"]: v for v in state["versions"]}
            guard = proof(versions, events, child_ref)
        parent = row["parent_ref"]
        for ref, epoch in (
            (child_ref, guard["child_selection_ref"]),
            (parent, guard["parent_selection_ref"]),
        ):
            snapshot.read(ref, state)
            prior = dict(state, current_ref=ref, selection_ref=epoch)
            snapshot.check_coverage(prior)
            _require(
                not prior["pending_runs"] and not prior["reserved_events"],
                "resolve all prior workflows before rollback",
            )
        _verify_committed(repo, snapshot, events)
        report = {
            "skill_id": state["skill_id"],
            "reason_code": REASON,
            "version_ref": parent,
            "trigger_ref": guard["observation_refs"][-1],
            "health_guard": guard,
            "current_ref": state["current_ref"],
            "event_ref": last["object_id"] if existing else None,
            "commit": None,
            "status": "already_applied" if existing else "eligible",
            "production_promotion_allowed": False,
        }
        if existing or not apply:
            return report
        result = library._append(
            snapshot,
            state["skill_id"],
            state["domain"],
            "rollback",
            {"version_ref": parent, "reason_code": REASON, "health_guard": guard},
            actor_id=ACTOR,
            commit=True,
        )
        return {
            **report,
            "status": "applied",
            "current_ref": result["current_ref"],
            "event_ref": result["event_ref"],
            "commit": result["commit"],
        }
