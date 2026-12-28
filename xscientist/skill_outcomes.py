"""Evaluate verified research associated with an operating skill version.

A workflow can review a result produced by another actor. Keep these associations
separate from operational health, controlled ablations and scientific approval.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from statistics import median

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest

from .research_git import ResearchGitError, _head, _repository_read_lock
from .research_vcs import ResearchRepository
from .skill_health import skill_health
from .skill_reflection import _scope

_WINDOW = 5
_MIN_CASES = 2
_AXES = {
    "metrics": ("improved", "regressed", "unchanged"),
    "reproductions": ("verified", "failed"),
    "evidence": ("verified", "deficient"),
}
_CHECKS = {
    "metrics": "recheck_paired_baseline",
    "reproductions": "investigate_failed_reruns",
    "evidence": "repair_evidence_chain",
}


def _cases(snapshot, version, excluded: set[str]):
    """Retain the first conclusive exposure per case in observation order."""
    seen, cases, skipped = set(), [], Counter()
    for observed in version["observations"]:
        case = observed["case_hash"]
        if observed["outcome"] == "inconclusive":
            skipped[observed["reason_code"]] += 1
            continue
        if case in seen:
            skipped["repeated_case"] += 1
            continue
        seen.add(case)
        if observed["outcome"] != "success":
            skipped["workflow_failure"] += 1
            continue
        # Health verifies the final work result and judge, not every earlier
        # dispatch in the workflow. Restrict research credit to that handoff.
        last = observed["activation_refs"][-1]
        judge = next(
            (
                ref
                for ref in reversed(observed["step_refs"])
                if snapshot.get(ref)["payload"].get("agent_call", {}).get("role")
                == "judge"
            ),
            None,
        )
        if not judge or last not in snapshot.get(judge)["payload"]["agent_call"].get(
            "handoff_step_refs", []
        ):
            skipped["missing_review_handoff"] += 1
            continue
        targets, contexts = _scope(snapshot, {**observed, "activation_refs": [last]})
        reviewed, _ = _scope(snapshot, {**observed, "activation_refs": [judge]})
        if not set(targets) <= set(reviewed):
            skipped["incomplete_review_scope"] += 1
            continue
        if excluded.intersection(targets):
            skipped["current_target"] += 1
            continue
        cases.append(
            {
                "case_hash": case,
                "observation_ref": observed["observation_ref"],
                "activation_refs": [last],
                "judge_ref": judge,
                "context_refs": contexts,
                "target_refs": targets,
            }
        )
    return cases, dict(sorted(skipped.items()))


def _units(axis, rows, cases):
    """A repeated source can supply one result, even under different target IDs."""
    first = {}
    for case in cases:
        for ref in case["target_refs"]:
            first.setdefault(ref, case["case_hash"])
    order = {case["case_hash"]: i for i, case in enumerate(cases)}
    by_unit = defaultdict(list)
    key = "comparison_hash" if axis == "metrics" else "unit_hash"
    for row in rows:
        if row["subject_ref"] in first:
            by_unit[row[key]].append(row)

    units = []
    for unit, group in sorted(by_unit.items()):
        # An unmeasured alias cannot erase a verified failure. Keep it
        # auditable without letting it determine the unit or its first case.
        measured = [r for r in group if r["status"] in _AXES[axis]]
        signatures = {
            (r["status"], r.get("metric"), r.get("delta")) for r in measured or group
        }
        conflict = len(signatures) != 1
        samples = sorted(
            measured or group,
            key=lambda r: (order[first[r["subject_ref"]]], r["subject_ref"]),
        )
        item = samples[0]
        status = "unverified" if conflict else item["status"]
        units.append(
            {
                "unit_hash": unit,
                "case_hash": first[item["subject_ref"]],
                "status": status,
                "reason_code": (
                    "conflicting_sources" if conflict else item["reason_code"]
                ),
                "target_refs": sorted({row["subject_ref"] for row in group}),
                "unverified_aliases": sorted(
                    (
                        {
                            "subject_ref": row["subject_ref"],
                            "reason_code": row["reason_code"],
                        }
                        for row in group
                        if measured and row["status"] == "unverified"
                    ),
                    key=lambda entry: entry["subject_ref"],
                ),
                "source_refs": sorted(
                    {ref for row in samples for ref in row["source_refs"]}
                ),
                **(
                    {"metric_hash": item["metric_hash"], "delta": item["delta"]}
                    if axis == "metrics" and status in _AXES[axis]
                    else {}
                ),
                **(
                    {
                        key: item[key]
                        for key in (
                            "trace_complete",
                            "replay_ready",
                            "blocker_codes",
                            "direction",
                            "sample_count",
                            "metric",
                            "comparison_scope_hash",
                        )
                        if key in item
                    }
                    if not conflict
                    else {}
                ),
            }
        )
    return sorted(units, key=lambda u: order[u["case_hash"]])


def _summary(axis, units):
    good, bad, *_ = _AXES[axis]
    counts = Counter(row["status"] for row in units)
    samples = sum(counts[k] for k in _AXES[axis])
    votes, deltas = defaultdict(int), defaultdict(list)
    for row in units:
        if row["status"] not in _AXES[axis]:
            continue
        votes[row["case_hash"]] += int(row["status"] == good) - int(
            row["status"] == bad
        )
        if axis == "metrics":
            deltas[
                (row["metric"], row["metric_hash"], row["comparison_scope_hash"])
            ].append(row["delta"])
    return {
        "samples": samples,
        "unverified": counts["unverified"],
        **{key: counts[key] for key in _AXES[axis]},
        "rate": counts[good] / samples if samples else None,
        "case_count": len(votes),
        "positive_cases": sum(value > 0 for value in votes.values()),
        "negative_cases": sum(value < 0 for value in votes.values()),
        **(
            {
                "metric_deltas": [
                    {
                        "metric": key[0],
                        "metric_hash": key[1],
                        "comparison_scope_hash": key[2],
                        "samples": len(vals),
                        "median_delta": median(vals),
                    }
                    for key, vals in sorted(deltas.items())
                ]
            }
            if axis == "metrics"
            else {}
        ),
    }


def _axis(axis, rows, cases):
    units = _units(axis, rows, cases)
    observed = list(
        dict.fromkeys(u["case_hash"] for u in units if u["status"] in _AXES[axis])
    )
    recent = set(observed[-_WINDOW:])
    lifetime = _summary(axis, units)
    window = _summary(axis, [u for u in units if u["case_hash"] in recent])

    # A batch with many measurements still gives one vote to the same case.
    def majority(summary, field):
        return (
            summary[field] >= _MIN_CASES and 2 * summary[field] > summary["case_count"]
        )

    if majority(window, "negative_cases"):
        trend = "review"
    elif majority(window, "positive_cases") and majority(lifetime, "positive_cases"):
        trend = "supported"
    else:
        trend = "insufficient" if window["case_count"] < _MIN_CASES else "mixed"
    return {
        "lifetime": lifetime,
        "recent": window,
        "trend": trend,
        "units": units,
        "recent_case_hashes": observed[-_WINDOW:],
    }


def _evolution(axes):
    concerns = [name for name, axis in axes.items() if axis["trend"] == "review"]
    supported = [name for name, axis in axes.items() if axis["trend"] == "supported"]
    if concerns:
        action = "review_revision"
    elif len(supported) == len(_AXES):
        action = "prioritize_holdout"
    elif supported:
        action = "monitor"
    else:
        action = "collect_more_evidence"
    return {
        "action": action,
        "supported": supported,
        "review": concerns,
        "next_checks": [_CHECKS[name] for name in concerns],
        "score_delta": -2 * len(concerns) if concerns else 2 * len(supported),
        "automatic_revision_allowed": False,
        "automatic_promotion_allowed": False,
        "automatic_retirement_allowed": False,
    }


def _holdout(snapshot, rows, current):
    """Withhold aliases of the current experiment, evidence or claim before ranking."""
    if not current:
        return set()

    # Plans, locked protocols and gates can be shared by unrelated experiments.
    # Follow the scientific inputs, stopping at the experiment or original source.
    def origins(refs):
        seen, pending = set(), list(refs)
        while pending:
            ref = pending.pop()
            if ref in seen:
                continue
            item = snapshot.get(ref)
            if item["kind"] not in {
                "claim",
                "evidence",
                "argument",
                "experiment_attempt",
                "source_snapshot",
            }:
                continue
            seen.add(ref)
            if item["kind"] in {"claim", "evidence", "argument"}:
                pending.extend(
                    edge["target"]
                    for edge in item["relations"]
                    if edge["type"]
                    in {"depends_on", "derived_from", "supports", "refutes"}
                )
        return seen

    excluded = origins(current) | set(current)
    # The audit can include inputs not directly listed on the claim.
    for entries in rows.values():
        for row in entries:
            if row["subject_ref"] in current:
                excluded.update(origins(row["source_refs"]))
    for axis, entries in rows.items():
        key = "comparison_hash" if axis == "metrics" else "unit_hash"
        blocked = {
            row[key]
            for row in entries
            if row["subject_ref"] in excluded
            or excluded.intersection(row["source_refs"])
            or excluded.intersection(origins([row["subject_ref"]]))
        }
        excluded.update(r["subject_ref"] for r in entries if r[key] in blocked)
        rows[axis] = [r for r in entries if r[key] not in blocked]
    return excluded


def _reports(
    snapshot, refs: Sequence[str], *, exclude_targets: Sequence[str] = ()
) -> dict:
    """Replay every version and batch the target checks under a single read lock."""
    from .skill_evidence import evaluate_skill_evidence
    from .skill_metrics import measure_skill_metrics

    head = _head(snapshot.path)
    scopes, targets = {}, set()
    for ref in sorted(refs):
        name = snapshot.version(ref)["payload"]["skill_id"]
        state = snapshot.verify(name)
        snapshot.read(ref, state)
        version = next(v for v in state["versions"] if v["version_ref"] == ref)
        cases, skipped = _cases(snapshot, version, set(exclude_targets))
        scopes[ref] = name, version, cases, skipped
        for case in cases:
            targets.update(case["target_refs"])
    rows = {name: [] for name in _AXES}
    if targets and head:
        claims, experiments = [], []
        for target in sorted(targets | set(exclude_targets)):
            kind = snapshot.get(target)["kind"]
            if kind == "claim":
                claims.append(target)
            elif kind in ("experiment_attempt", "evidence"):
                experiments.append(target)
        if claims:
            rows.update(
                evaluate_skill_evidence(snapshot, head=head, target_refs=claims)
            )
        if experiments:
            rows["metrics"] = measure_skill_metrics(
                snapshot, head=head, target_refs=experiments
            )
    excluded = _holdout(snapshot, rows, exclude_targets)
    reports = {}
    for ref, (name, version, cases, skipped) in scopes.items():
        observations = version["observations"]
        if excluded:
            observations = [
                row
                for row in observations
                if not excluded.intersection(
                    snapshot.get(row["step_refs"][0])["payload"]["context_refs"]
                )
            ]
            retained = {row["observation_ref"] for row in observations}
            cases = [case for case in cases if case["observation_ref"] in retained]
        health = skill_health(observations)
        axes = {key: _axis(key, rows[key], cases) for key in _AXES}
        observed = {
            r for axis in axes.values() for u in axis["units"] for r in u["target_refs"]
        }
        result = {
            "protocol_kind": "xscientist.skill-outcomes.v1",
            "skill_id": name,
            "version_ref": ref,
            "skill_artifact_hash": version["skill_artifact_hash"],
            "checkpoint_commit": head,
            "observation_count": len(version["observations"]),
            "reviewed_case_count": len(cases),
            "skipped": skipped,
            "cases": cases,
            "unmeasured_target_refs": sorted(
                {r for c in cases for r in c["target_refs"]} - observed
            ),
            "ranking_health": health,
            "window_size": _WINDOW,
            "minimum_cases": _MIN_CASES,
            **axes,
            "evolution": _evolution(axes),
            "causal_claim": False,
            "limitations": [
                "Results describe the targets of isolated, reviewed skill activations. They may predate the activation.",
                "Current checkpoint evidence can change when a reproduction or correction is added.",
                "Independence checks use declared provenance. Missing receipts do not count as failed reruns.",
            ],
        }
        # Exclude volatile checkpoint IDs and skipped observations from the control.
        # A new workflow on an excluded target must not invalidate its omission arm.
        result["signal_hash"] = digest(
            [result["protocol_kind"], ref, axes, result["evolution"], health]
        )
        reports[ref] = {**result, "report_hash": digest(result)}
    return reports


def skill_outcomes(repository: ResearchRepository, version_ref: str) -> dict:
    """Describe research outcomes for a single exact version, including retired ones."""
    from .skill_statistics import _StudySnapshot

    if not isinstance(version_ref, str):
        raise ResearchGitError("expected an exact skill version ID")
    with _repository_read_lock(repository.path):
        return _reports(_StudySnapshot(repository), [version_ref])[version_ref]
