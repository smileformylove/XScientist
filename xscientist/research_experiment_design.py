"""Design a single paired experiment using only the training task and past receipts.

The caller provides verified outcomes in observation order. Global and conditional
memory use the same within-domain scorer and guards. Only conditional memory
restricts retrieval by training-profile similarity. Neither mode consults outcomes
from the query source. This module proposes an action and never runs a method.
"""

from __future__ import annotations

from collections.abc import Mapping

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest

from .research_git import ResearchGitError
from .research_method_learning import (
    _HASH,
    _NAME,
    _collect,
    _valid,
    rank_research_methods,
)
from .research_task_profile import task_similarity, validate_task_profile

_MIN_SIMILARITY = 0.65


def _retrieve(methods, history, domain, source_hash, profile, memory):
    # Validate and deduplicate before filtering on similarity. Changing a profile
    # must not allow two contradictory outcomes to look like independent votes.
    outcomes, profiles = [], {}
    for item in history:
        if not isinstance(item, Mapping) or not _valid(item.get("source_hash"), _HASH):
            raise ResearchGitError("invalid research outcome source")
        if item["source_hash"] == source_hash or item.get("method") not in methods:
            # _collect counts these without inspecting scores or profiles.
            outcomes.append(item)
            continue
        row = dict(item)
        descriptor = row.pop("profile", None)
        if descriptor is not None:
            descriptor = validate_task_profile(
                descriptor, source_hash=row["source_hash"]
            )
        key = (row["method"], row["source_hash"])
        if profiles.setdefault(key, descriptor) != descriptor:
            raise ResearchGitError("conflicting profiles for a method and source")
        outcomes.append(row)

    cases, skipped = _collect(methods, outcomes, source_hash)
    skipped.update(unprofiled=0, other_domain=0, other_baseline=0, dissimilar=0)
    records, retrieved = [], []
    for row in cases:
        past = profiles[row["method"], row["source_hash"]]
        if past is None:
            skipped["unprofiled"] += 1
            continue
        if row["domain"] != domain:
            skipped["other_domain"] += 1
            continue
        if past["baseline"] != profile["baseline"]:
            skipped["other_baseline"] += 1
            continue
        similarity = task_similarity(profile, past)
        if memory == "conditional" and similarity < _MIN_SIMILARITY:
            skipped["dissimilar"] += 1
            continue
        records.append(row)
        retrieved.append(
            {**row, "profile_hash": past["profile_hash"], "similarity": similarity}
        )
    return records, retrieved, skipped


def _choose(ranking, baseline, memory, budget, phase):
    if budget == 0:
        return None, "wait", "budget_exhausted"
    first = ranking["rows"][0]
    method = first["method"]
    if memory == "none":
        if phase == "learn":
            return method, "explore", "fixed_challenger"
        return baseline, "retain_baseline", "fixed_baseline"
    if first["demoted"]:
        if phase == "learn":
            return None, "wait", "all_demoted"
        return baseline, "retain_baseline", "all_demoted"
    if first["reason"] == "replicated_gain":
        return method, "exploit", "replicated_gain"
    if phase == "deploy":
        return baseline, "retain_baseline", "insufficient_support"
    if first["reason"] == "untried":
        return method, "explore", ranking["reason"]
    return method, "replicate", first["reason"]


def design_research_experiment(
    methods,
    history,
    *,
    domain,
    source_hash,
    profile,
    memory="conditional",
    budget=1,
    phase="deploy",
):
    """Choose one challenger, retain the baseline, or wait for review.

    A unit of budget covers a primary and replication pair. The caller debits
    cost after execution. In learn mode, an untried method precedes provisional
    ones until a supported leader emerges. A no-memory learner probes the first
    challenger, while a no-memory deployment always keeps the fixed control.
    """
    if (
        not isinstance(methods, (list, tuple))
        or not methods
        or not all(_valid(m, _NAME) for m in methods)
        or len(set(methods)) != len(methods)
        or not isinstance(history, (list, tuple))
        or not _valid(domain, _NAME)
        or not _valid(source_hash, _HASH)
        or memory not in ("none", "global", "conditional")
        or phase not in ("learn", "deploy")
        or type(budget) is not int
        or not 0 <= budget < 2**53
    ):
        raise ResearchGitError("invalid research experiment design inputs")
    profile = validate_task_profile(profile, source_hash=source_hash)
    baseline = profile["baseline"]
    if baseline in methods:
        raise ResearchGitError("the baseline cannot be a challenger")
    records, retrieved, skipped = _retrieve(
        methods,
        [] if memory == "none" else history,
        domain,
        source_hash,
        profile,
        memory,
    )
    ranking = rank_research_methods(
        methods, records, domain=domain, source_hash=source_hash
    )
    selected, action, reason = _choose(ranking, baseline, memory, budget, phase)
    rules = {
        "protocol_kind": "xscientist.research-experiment-policy.v1",
        "scoring": ranking["rules"],
        "min_similarity": _MIN_SIMILARITY if memory == "conditional" else None,
        "memory": memory,
        "phase": phase,
    }
    policy_hash = digest([rules, list(methods)])
    report = {
        "protocol_kind": "xscientist.research-experiment-design.v1",
        "domain": domain,
        "source_hash": source_hash,
        "profile": profile,
        "baseline": baseline,
        "methods": list(methods),
        "memory": memory,
        "phase": phase,
        "budget": budget,
        "cost": int(action not in ("wait", "retain_baseline")),
        "policy_hash": policy_hash,
        "rules": rules,
        "context_hash": digest(
            [policy_hash, domain, profile["profile_hash"], budget, retrieved]
        ),
        "order": ranking["order"],
        "rows": ranking["rows"],
        "retrieved": retrieved,
        "skipped": skipped,
        "selected": selected,
        "action": action,
        "reason": reason,
        "needs_review": action == "wait",
    }
    return {**report, "decision_hash": digest(report)}
