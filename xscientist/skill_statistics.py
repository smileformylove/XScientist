"""Descriptive, case-weighted statistics for verified skill omission studies."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from statistics import median, stdev

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest

from .research_git import ResearchGitError, _repository_read_lock
from .research_vcs import ResearchRepository
from .skill_contribution import _COSTS, _evaluate_snapshot, _validated_runs
from .skill_library import _Snapshot


class _StudySnapshot(_Snapshot):
    """Share one verified skill history under a single read lease per batch."""

    def __init__(self, repository: ResearchRepository):
        super().__init__(repository)
        self._verified = {}

    def verify(self, skill_id: str) -> dict:
        if skill_id not in self._verified:
            self._verified[skill_id] = super().verify(skill_id)
        return self._verified[skill_id]


def _identity(report: dict, pair: dict) -> dict:
    """Keep ordered compositions separate, including planned but unused roles."""
    ref = pair["omitted_version_ref"]
    pin = report["pins"][ref]
    controls = report["controls"]
    return {
        "omitted_version_ref": ref,
        "skill_id": pin["skill_id"],
        "skill_artifact_hash": pin["skill_artifact_hash"],
        "planned_roles": controls["versions"],
        "active_roles": report["full"]["active_roles"],
        "remaining_roles": pair["ablated"]["active_roles"],
        "requires": controls["requires"],
        **{
            key: controls[key]
            for key in ("dependency_hash", "role_requires", "outcome_hash")
            if key in controls
        },
    }


def _observation(report: dict, pair: dict) -> dict:
    full, arm = report["full"], pair["ablated"]
    return {
        "full_run": report["full_run"],
        "ablated_run": pair["ablated_run"],
        "controls_hash": report["controls_hash"],
        "scope_hash": digest(
            [report["pins"], full["scope_hashes"], arm["scope_hashes"]]
        ),
        "full_outcome": full["outcome"],
        "ablated_outcome": arm["outcome"],
        "assessment": pair["assessment"],
        "reasons": sorted(pair["reasons"]),
        "delta": pair["delta"],
    }


def _case(case_hash: str, comparisons: list[dict]) -> dict:
    """One vote per case. Never pick a preferred repeat or impute missing costs."""
    signatures = {
        (
            row["controls_hash"],
            row["scope_hash"],
            row["full_outcome"],
            row["ablated_outcome"],
            row["assessment"],
            tuple(row["reasons"]),
        )
        for row in comparisons
    }
    conflict = len(signatures) != 1
    reasons = {reason for row in comparisons for reason in row["reasons"]}
    if conflict:
        reasons.add("conflicting_repeats")
    first = comparisons[0]
    # Two verified failures or two reviewed completions with opposing cost
    # directions are observed ties for completion. Dropping these biases rates.
    included = not conflict and (
        first["assessment"] != "inconclusive"
        or reasons in ({"neither_completed"}, {"cost_tradeoff"})
    )
    full = first["full_outcome"] == "reviewed_completion" if included else None
    arm = first["ablated_outcome"] == "reviewed_completion" if included else None
    costs = {}
    for key in _COSTS:
        values = [row["delta"][key] for row in comparisons]
        costs[key] = median(values) if full and arm and None not in values else None
    return {
        "case_hash": case_hash,
        "full_runs": sorted(row["full_run"] for row in comparisons),
        "included": included,
        "conflict": conflict,
        "reasons": sorted(reasons),
        "full_completed": full,
        "ablated_completed": arm,
        "cost_deltas": costs,
        "comparisons": sorted(comparisons, key=lambda row: row["full_run"]),
    }


def _completion(cases: list[dict]) -> dict:
    outcomes = Counter(
        (row["full_completed"], row["ablated_completed"]) for row in cases
    )
    differences = [row["full_completed"] - row["ablated_completed"] for row in cases]
    n, total = len(cases), sum(differences)
    return {
        "with_member_only": outcomes[True, False],
        "without_member_only": outcomes[False, True],
        "both": outcomes[True, True],
        "neither": outcomes[False, False],
        "full_rate": sum(row["full_completed"] for row in cases) / n if n else None,
        "ablated_rate": (
            sum(row["ablated_completed"] for row in cases) / n if n else None
        ),
        "rate_delta": total / n if n else None,
        "paired_standard_error": stdev(differences) / math.sqrt(n) if n > 1 else None,
        "leave_one_out_range": (
            {
                "min": (total - max(differences)) / (n - 1),
                "max": (total - min(differences)) / (n - 1),
            }
            if n > 1
            else None
        ),
    }


def _costs(cases: list[dict]) -> dict:
    result = {}
    for key in _COSTS:
        deltas = [row["cost_deltas"][key] for row in cases]
        values = [v for v in deltas if v is not None]
        result[key] = {
            "samples": len(values),
            "missing": len(cases) - len(values),
            "mean": math.fsum(values) / len(values) if values else None,
            "median": median(values) if values else None,
            "min": min(values, default=None),
            "max": max(values, default=None),
        }
    return result


def _stratum(identity: dict, by_case: dict) -> dict:
    cases = [_case(key, by_case[key]) for key in sorted(by_case)]
    included = [row for row in cases if row["included"]]
    completed = [
        row for row in included if row["full_completed"] and row["ablated_completed"]
    ]
    reasons = Counter(reason for row in cases for reason in row["reasons"])
    return {
        **identity,
        "stratum_hash": digest(identity),
        "case_count": len(cases),
        "duplicate_count": sum(len(row["comparisons"]) - 1 for row in cases),
        "conflict_count": sum(row["conflict"] for row in cases),
        "excluded_count": len(cases) - len(included),
        "sample_count": len(included),
        "reason_counts": dict(sorted(reasons.items())),
        "completion": _completion(included),
        "cost_deltas": _costs(completed),
        "cases": cases,
    }


def aggregate_skill_contributions(
    repository: ResearchRepository, *, studies: Mapping[str, Sequence[str]]
) -> dict:
    """Replay a bounded set of run IDs. Accept no caller-supplied scores or reports."""
    requests = _validate_studies(studies)
    with _repository_read_lock(repository.path):
        return _aggregate_snapshot(_StudySnapshot(repository), requests)


def _validate_studies(studies: Mapping[str, Sequence[str]]) -> dict:
    if not isinstance(studies, Mapping) or not 1 <= len(studies) <= 32:
        raise ResearchGitError("expected 1 to 32 skill studies keyed by full run ID")
    requests = {}
    used = set()
    for full, arms in studies.items():
        runs = _validated_runs(full, arms)
        if used.intersection((full, *runs)):
            raise ResearchGitError("each workflow run must belong to one study")
        requests[full] = runs
        used.update((full, *runs))
    return requests


def _aggregate_snapshot(repo: _StudySnapshot, requests: dict) -> dict:
    """Evaluate validated studies while sharing the caller's read lease."""
    sources, identities, groups = [], {}, defaultdict(lambda: defaultdict(list))
    actions = set()
    for full, arms in sorted(requests.items()):
        report = _evaluate_snapshot(repo, full_run=full, ablated_runs=arms)
        for side in [
            report["full"],
            *(pair["ablated"] for pair in report["comparisons"]),
        ]:
            if actions.intersection(side["action_refs"]):
                raise ResearchGitError("skill studies cannot share action receipts")
            actions.update(side["action_refs"])
        sources.append(
            {
                "full_run": full,
                "ablated_runs": list(arms),
                "case_hash": report["case_hash"],
                "report_hash": report["report_hash"],
            }
        )
        for pair in report["comparisons"]:
            identity = _identity(report, pair)
            key = digest(identity)
            identities[key] = identity
            groups[key][report["case_hash"]].append(_observation(report, pair))
    result = {
        "protocol_kind": "xscientist.skill-contribution-statistics.v1",
        "study_count": len(sources),
        "comparison_count": sum(len(row["ablated_runs"]) for row in sources),
        "unique_case_count": len({row["case_hash"] for row in sources}),
        "studies": sources,
        "evidence_hash": digest(sources),
        "strata": [_stratum(identities[key], groups[key]) for key in sorted(groups)],
        "causal_claim": False,
        "automatic_promotion_allowed": False,
        "automatic_retirement_allowed": False,
        "limitations": [
            "Selected cases may differ in controls across tasks. Rates measure reviewed workflow completion. Scientific correctness remains untested.",
            "Each case counts once per ordered composition. Conflicting repeats and confounded comparisons are excluded.",
            "Paired standard error assumes independent cases. Leave-one-out ranges show sensitivity to dropping one task.",
            "Costs are full minus ablated among pairs that both completed. Repeats use the median only if every value is available.",
        ],
    }
    return {**result, "report_hash": digest(result)}
