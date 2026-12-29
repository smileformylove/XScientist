"""Measure the effects of enabling transfer protection on one frozen cohort."""

from __future__ import annotations

from collections import defaultdict

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest

from .research_asset_contribution import _score_table
from .research_asset_reuse import _growth_routes
from .research_git import ResearchGitError
from .research_transfer_evaluation import _NAME, _POLICY, _paired, _valid


def _matched_policy(first, second):
    # _growth_routes already verified the policy version and exact field set.
    def unpack(policy):
        shared = policy.copy()
        for level, (flag, version) in enumerate(
            (
                ("guard_negative_transfer", "guard_version"),
                ("risk_policy", "risk_version"),
                ("adaptive_risk", "adaptive_version"),
            ),
            start=1,
        ):
            if shared.pop(flag, False):
                shared.pop(version, None)
                return level, shared
        return 0, shared

    a, left = unpack(first)
    b, right = unpack(second)
    return a < b and left == right


def _reason(plain, guarded, source, before, after):
    old = plain["decisions"][source]
    new = guarded["decisions"][source]
    guard = new.get("guard")
    if (
        not _valid(old.get("domain"), _NAME)
        or old["domain"] != new.get("domain")
        or any(before[k] != after[k] for k in ("fixed", "global"))
        or type(guard) is not dict
        or guard.get("selected") != after["selected"]
        or guard.get("pooled") != after["global"]
        or not _valid(guard.get("reason"), _NAME)
    ):
        raise ResearchGitError("inconsistent guard audit or controls")
    # With tied neighbors the protected proposal itself may differ from
    # the plain route. Measure the two locked selections, never the proposal.
    return guard["reason"]


def _summary(rows):
    return dict(
        sources=len(rows),
        changed_routes=sum(r["changed"] for r in rows.values()),
        vs_plain={"sources": len(rows), **_paired(rows, "plain", "score")},
        losses_averted=sum(r["before"] < 0 <= r["after"] for r in rows.values()),
        wins_forgone=sum(r["before"] > 0 >= r["after"] for r in rows.values()),
    )


def audit_transfer_guard(plain, guarded, scores, *, plain_hash, guarded_hash):
    """Contrast independently pinned ARA snapshots using one held-out score table.

    Compare any earlier policy to a later one in this order: default,
    transfer guard, fixed risk, adaptive risk. Positive deltas favor the
    second snapshot. An averted loss or forgone win requires
    reaching or crossing the fixed baseline. Partial changes appear only in
    the paired contrast. Reasons group all tasks, including unchanged choices.
    """
    off = _growth_routes(plain, plain_hash)
    on = _growth_routes(guarded, guarded_hash)
    shared = ("settings", "provenance", "examples_hash", "tasks_hash", "global_rows")
    plan = guarded["protocol"]
    if (
        not _matched_policy(plain["policy"], guarded["policy"])
        or any(plain[k] != guarded[k] for k in shared)
        or plain["protocol"]["learning_sources"] != plan["learning_sources"]
        or off.keys() != on.keys()
    ):
        raise ResearchGitError(
            "expected matched snapshots differing only in guard policy"
        )
    reasons = {s: _reason(plain, guarded, s, off[s], on[s]) for s in on}
    index = _score_table(plan, scores)
    sign = 1 if plan["direction"] == "maximize" else -1
    scale = 10 ** _POLICY["delta_decimals"]
    rows, groups = {}, defaultdict(dict)
    for source, route in on.items():
        original = off[source]["selected"]
        current = route["selected"]
        fixed = sign * index[source, route["fixed"]]["score"]
        before = sign * index[source, original]["score"]
        after = sign * index[source, current]["score"]
        # Use the same source-level precision as _paired for baseline crossings.
        rows[source] = dict(
            plain={"score": before},
            conditional={"score": after},
            changed=original != current,
            before=round((before - fixed) * scale),
            after=round((after - fixed) * scale),
        )
        groups[reasons[source]][source] = rows[source]
    result = dict(
        protocol_kind="xscientist.research-transfer-guard-audit.v1",
        plain_hash=plain_hash,
        guarded_hash=guarded_hash,
        scores_hash=digest([index[k] for k in sorted(index)]),
        metric=plan["metric"],
        direction=plan["direction"],
        **_summary(rows),
        by_reason={k: _summary(v) for k, v in groups.items()},
        scientific_promotion_allowed=False,
    )
    return {**result, "report_hash": digest(result)}
