"""Build matched deployment decisions from a single read-only ARA snapshot."""

from __future__ import annotations

from ai_scientist.protocol.canonical_json import (
    CanonicalJSONError,
    canonical_content_hash as digest,
)

from .research_experiment_design import design_research_experiment
from .research_git import ResearchGitError, _repository_read_lock
from .research_method_assets import _Graph, method_history
from .research_task_profile import validate_task_profile
from .research_transfer_evaluation import lock_transfer_protocol
from .research_vcs import ResearchRepository

_KIND = "xscientist.research-transfer-snapshot.v1"
_ARMS = ("none", "global", "conditional")


def _cohort(profiles):
    if not isinstance(profiles, (list, tuple)) or not profiles:
        raise ResearchGitError("expected held-out training profiles")
    tasks = {}
    for profile in profiles:
        source = profile.get("source_hash") if isinstance(profile, dict) else None
        validated = validate_task_profile(profile, source_hash=source)
        if source in tasks:
            raise ResearchGitError("duplicate held-out source")
        tasks[source] = validated
    if len({p["baseline"] for p in tasks.values()}) != 1:
        raise ResearchGitError("expected a common transfer baseline")
    return tasks


def _study_history(repo, methods, domain, profiles):
    tasks = _cohort(profiles)
    repository = ResearchRepository(repo)
    with _repository_read_lock(repository.path):
        head = repository.status()["head"]
        for obj in _Graph(repository).objects.values():
            if obj["kind"] == "experiment_attempt" and not tasks.keys().isdisjoint(
                obj["provenance"].get("dataset_hashes", [])
            ):
                raise ResearchGitError("held-out source was used in an experiment")
        history = method_history(
            repository,
            methods=methods,
            domain=domain,
            source_hash=next(iter(tasks)),
            include_profiles=True,
        )
    sources = list(dict.fromkeys(r["source_hash"] for r in history))
    return tasks, head, history, sources


def snapshot_transfer(repo, *, methods, domain, profiles, step):
    """Choose one method per arm and source before any held-out scoring.

    Reject declared exposure even in an older or superseded experiment.
    The caller must still rule out overlaps outside the current branch,
    missing provenance and derived copies with different dataset hashes.
    """
    if type(step) is not int or not 0 <= step < 2**53:
        raise ResearchGitError("expected a nonnegative checkpoint index")
    tasks, head, history, sources = _study_history(repo, methods, domain, profiles)
    if bool(step) != bool(sources):
        raise ResearchGitError("only checkpoint zero can have empty history")
    decisions = {}
    cohort = []
    for source, profile in tasks.items():
        arms = {
            arm: design_research_experiment(
                methods,
                history,
                domain=domain,
                source_hash=source,
                profile=profile,
                memory=arm,
                phase="deploy",
            )
            for arm in _ARMS
        }
        decisions[source] = arms
        cohort.append(
            dict(
                source_hash=source,
                modality=profile["modality"],
                choices={arm: [plan["selected"]] for arm, plan in arms.items()},
            )
        )
    identities = {k: v["profile_hash"] for k, v in tasks.items()}
    policies = {a: p["policy_hash"] for a, p in next(iter(decisions.values())).items()}
    report = {
        "protocol_kind": _KIND,
        "head": head,
        "design_hash": digest([domain, identities, policies]),
        "history_hash": digest(history),
        "decisions": decisions,
        "checkpoint": dict(step=step, learning_sources=sources, tasks=cohort),
    }
    return {**report, "snapshot_hash": digest(report)}


def _check_snapshot(snapshot):
    """Detect stale material even when an outer envelope has been rebuilt."""
    try:
        point = snapshot["checkpoint"]
        decisions = snapshot["decisions"]
        if (
            snapshot["protocol_kind"] != _KIND
            or snapshot["snapshot_hash"]
            != digest({k: v for k, v in snapshot.items() if k != "snapshot_hash"})
            or set(decisions) != {task["source_hash"] for task in point["tasks"]}
        ):
            return False
        identities, policies, domains = {}, {}, set()
        for task in point["tasks"]:
            source = task["source_hash"]
            for arm in _ARMS:
                plan = decisions[source][arm]
                domains.add(plan["domain"])
                profile = validate_task_profile(plan["profile"], source_hash=source)
                if (
                    plan["memory"] != arm
                    or plan["phase"] != "deploy"
                    or plan["source_hash"] != source
                    or profile["modality"] != task["modality"]
                    or plan["decision_hash"]
                    != digest({k: v for k, v in plan.items() if k != "decision_hash"})
                    or task["choices"][arm] != [plan["selected"]]
                    or identities.setdefault(source, profile["profile_hash"])
                    != profile["profile_hash"]
                    or policies.setdefault(arm, plan["policy_hash"])
                    != plan["policy_hash"]
                ):
                    return False
        return len(domains) == 1 and snapshot["design_hash"] == digest(
            [domains.pop(), identities, policies]
        )
    except (
        KeyError,
        TypeError,
        IndexError,
        AttributeError,
        CanonicalJSONError,
        RecursionError,
    ):
        return False


def lock_transfer_snapshots(snapshots):
    """Require identical catalogs, policies and training summaries over time."""
    if not isinstance(snapshots, (list, tuple)) or not snapshots:
        raise ResearchGitError("expected deployment snapshots")
    checkpoints = []
    for snapshot in snapshots:
        if (
            not _check_snapshot(snapshot)
            or snapshot["design_hash"] != snapshots[0]["design_hash"]
        ):
            raise ResearchGitError("invalid snapshot or changed transfer design")
        checkpoints.append(snapshot["checkpoint"])
    return lock_transfer_protocol(checkpoints)


def snapshot_asset_contribution(repo, *, methods, domain, profiles, metric, direction):
    """Precommit a leave-one-method-out study against a single ARA history.

    The fixed baseline is always available. Removing the last challenger
    therefore reverts to the baseline. The same scoring task is shared by
    every arm, including forced use of methods the policy did not select.
    """
    from .research_asset_contribution import lock_asset_contribution

    tasks, head, history, sources = _study_history(repo, methods, domain, profiles)
    methods = list(methods)
    cohort = []
    policies = {}
    for source, profile in tasks.items():

        def select(catalog, memory):
            return design_research_experiment(
                catalog,
                history,
                domain=domain,
                source_hash=source,
                profile=profile,
                memory=memory,
                phase="deploy",
            )

        fixed = profile["baseline"]
        conditional = select(methods, "conditional")
        pooled = select(methods, "global")
        replacements = {}
        for removed in methods:
            remaining = [name for name in methods if name != removed]
            replacements[removed] = (
                select(remaining, "conditional")["selected"] if remaining else fixed
            )
        policies[source] = [conditional["decision_hash"], pooled["decision_hash"]]
        cohort.append(
            {
                "source_hash": source,
                "fixed": fixed,
                "global": pooled["selected"],
                "selected": conditional["selected"],
                "without": replacements,
            }
        )
    return lock_asset_contribution(
        {
            "metric": metric,
            "direction": direction,
            "assets": methods,
            "learning_sources": sources,
            "tasks": cohort,
            "context_hash": digest([head, domain, history, policies]),
        }
    )
