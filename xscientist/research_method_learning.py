"""Rank a closed catalog before seeing any outcomes from the new source.

The host supplies verified receipts in observation order. Gains must be in
comparable units, with larger values better. This is a proposal policy. It
cannot verify a replication, confer scientific approval or execute a method.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest

from .research_git import ResearchGitError

_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/+-]{0,95}")
_HASH = re.compile(r"sha256:[0-9a-f]{64}")
_REF = re.compile(r"rso-[0-9a-f]{16}")
_FIELDS = {
    "method",
    "domain",
    "source_hash",
    "gain",
    "replication_gain",
    "quality",
    "evidence_id",
}
_RULES = {
    "protocol_kind": "xscientist.research-method-policy.v1",
    "utility": "quality_times_min_gain",
    "min_quality": 0.5,
    "window": 6,
    "prior_count": 2,
    "transfer_weight": 0.25,
    "min_wins": 2,
    "harm_window": 3,
    "harm_limit": 2,
    "recovery_wins": 2,
}


def _valid(value, pattern):
    return isinstance(value, str) and pattern.fullmatch(value) is not None


def _collect(methods, history, source_hash):
    skipped = {"current_source": 0, "outside_catalog": 0, "duplicate": 0}
    cases, refs = {}, {}
    for row in history:
        if not isinstance(row, Mapping) or not _valid(row.get("source_hash"), _HASH):
            raise ResearchGitError("invalid research outcome source")
        if row["source_hash"] == source_hash:
            # Do not read even a score or label on this source.
            skipped["current_source"] += 1
            continue
        if not _valid(row.get("method"), _NAME):
            raise ResearchGitError("invalid research method")
        if row["method"] not in methods:
            skipped["outside_catalog"] += 1
            continue
        if (
            set(row) != _FIELDS
            or not _valid(row["domain"], _NAME)
            or not _valid(row["evidence_id"], _REF)
            or any(
                type(row[k]) not in (int, float) or not lower <= row[k] <= 1
                for k, lower in (("gain", -1), ("replication_gain", -1), ("quality", 0))
            )
        ):
            raise ResearchGitError("invalid research outcome evidence or gain")
        key = (row["method"], row["source_hash"])
        if refs.setdefault(row["evidence_id"], key) != key:
            raise ResearchGitError(
                "outcome evidence reused for another method or source"
            )
        if key in cases:
            if any(cases[key][k] != row[k] for k in _FIELDS - {"evidence_id"}):
                raise ResearchGitError(
                    "conflicting outcomes for a research method and source"
                )
            skipped["duplicate"] += 1
            continue
        cases[key] = dict(row)
    return list(cases.values()), skipped


def _utility(row):
    return row["quality"] * min(row["gain"], row["replication_gain"])


def _local_state(local):
    # A loss cannot be erased by changing domains or reusing a receipt.
    # Recovery needs two consecutive fresh improvements after the demotion.
    start = streak = 0
    demotion, recovery = [], []
    demoted = False
    for i, row in enumerate(local):
        if demoted:
            streak = streak + 1 if _utility(row) > 0 else 0
            if streak == _RULES["recovery_wins"]:
                demoted = False
                start = i + 1 - streak
                recovery = [r["evidence_id"] for r in local[start : i + 1]]
                streak = 0
        else:
            recent = local[max(start, i + 1 - _RULES["harm_window"]) : i + 1]
            losses = [r["evidence_id"] for r in recent if _utility(r) < 0]
            if len(losses) >= _RULES["harm_limit"]:
                demoted = True
                demotion, recovery = losses, []
    # Keep the latest state change auditable even after those sources age out.
    return local[max(start, len(local) - _RULES["window"]) :], {
        "demoted": demoted,
        "recovered": bool(recovery),
        "demotion_evidence_ids": demotion,
        "recovery_evidence_ids": recovery,
    }


def _assess(method, observations, domain):
    eligible = [r for r in observations if r["quality"] >= _RULES["min_quality"]]
    local, state = _local_state([r for r in eligible if r["domain"] == domain])
    other = [r for r in eligible if r["domain"] != domain][-_RULES["window"] :]
    # All out-of-domain observations together carry at most 1/4 local vote.
    weight = _RULES["transfer_weight"] if other else 0
    prior = weight * math.fsum(map(_utility, other)) / len(other) if other else 0
    score = (math.fsum(map(_utility, local)) + prior) / (
        _RULES["prior_count"] + len(local) + weight
    )
    score = round(score, 12)
    votes = local + other
    local_wins = sum(_utility(r) > 0 for r in local)
    wins = local_wins + sum(_utility(r) > 0 for r in other)
    if state["demoted"]:
        reason = "repeated_harm"
    elif not observations:
        reason = "untried"
    elif not eligible:
        reason = "low_quality"
    elif wins >= _RULES["min_wins"] and score > 0:
        reason = (
            "replicated_gain"
            if local_wins >= _RULES["min_wins"]
            else "transferred_gain"
        )
    else:
        reason = "provisional"
    return {
        "method": method,
        "reason": reason,
        "score": score,
        "local_sources": len(local),
        "transfer_sources": len(other),
        "low_quality": len(observations) - len(eligible),
        "replicated_wins": wins,
        "regressions": sum(_utility(r) < 0 for r in votes),
        **state,
        "evidence_ids": [r["evidence_id"] for r in votes],
    }


def _priority(row):
    if row["demoted"]:
        tier = 3
    elif row["reason"] in ("replicated_gain", "transferred_gain"):
        tier = 0
    elif row["reason"] == "untried":
        tier = 1
    else:
        tier = 2
    return tier, -row["score"]


def rank_research_methods(methods, history, *, domain, source_hash):
    """Recommend one method, using only past outcomes on other sources.

    Supply ordered lists. Input order breaks score ties. With no replicated
    leader, explore each untried catalog item at most once. An all-demoted
    catalog still returns a ranking and flags the need for review.
    """
    if (
        not isinstance(methods, (list, tuple))
        or not methods
        or not all(_valid(m, _NAME) for m in methods)
        or len(set(methods)) != len(methods)
        or not isinstance(history, (list, tuple))
        or not _valid(domain, _NAME)
        or not _valid(source_hash, _HASH)
    ):
        raise ResearchGitError("invalid research catalog, history, domain or source")
    groups = {m: [] for m in methods}
    cases, skipped = _collect(groups, history, source_hash)
    for row in cases:
        groups[row["method"]].append(row)
    rows = sorted(
        (_assess(m, group, domain) for m, group in groups.items()), key=_priority
    )
    first = rows[0]
    reason = first["reason"]
    if not cases:
        reason = "cold_start"
    elif first["demoted"]:
        reason = "all_demoted"
    elif reason == "untried":
        reason = "explore"
    report = {
        "protocol_kind": "xscientist.research-method-ranking.v1",
        "domain": domain,
        "source_hash": source_hash,
        "policy_hash": digest([_RULES, list(methods), domain, cases]),
        "rules": dict(_RULES),
        "order": [r["method"] for r in rows],
        "rows": rows,
        "selected": first["method"],
        "reason": reason,
        "needs_review": first["demoted"],
        "skipped": skipped,
    }
    return {**report, "decision_hash": digest(report)}
