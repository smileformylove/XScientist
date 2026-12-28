"""Conservative, role-specific prerequisite suggestions from paired omissions."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence

from ai_scientist.protocol.canonical_json import canonical_content_hash

from .research_git import ResearchGitError, _repository_read_lock
from .research_vcs import ResearchRepository
from .skill_retrieval import _slug

_ROLES = ("inspector", "repair_planner")
_MIN_CASES = 2


def _validate_domain(domain: str) -> None:
    if not _slug(domain):
        raise ResearchGitError("invalid dependency domain")


def _discover(snapshot, domain: str) -> tuple[dict, dict, set[tuple[str, str]]]:
    """Pair closed arms by exact controls. Ambiguous repeats cannot pick a winner."""
    _validate_domain(domain)
    starts, closed = {}, set()
    workers = defaultdict(set)
    for item in snapshot.objects(kind="research_run"):
        row = item["payload"]
        if row["step_id"] == "workflow-stop" and row["step_type"] == "stop":
            closed.add(row["run_id"])
        role = row.get("agent_call", {}).get("role")
        if role in _ROLES:
            workers[row["run_id"]].add(role)
        if row["sequence"] or "skill_controls" not in row:
            continue
        refs = set().union(*row["skill_controls"]["versions"].values())
        if len(refs) != 2 or any(
            ref not in snapshot.versions
            or snapshot.version(ref)["payload"]["domain"] != domain
            for ref in refs
        ):
            continue
        run_id = row["run_id"]
        if run_id in starts:
            raise ResearchGitError("ambiguous skill study start")
        starts[run_id] = row

    skipped = Counter()
    groups = defaultdict(lambda: defaultdict(list))
    for run_id, plan in starts.items():
        controls = plan["skill_controls"]
        if "dependency_hash" in controls or "outcome_hash" in controls:
            continue
        if run_id not in closed:
            skipped["open_run"] += 1
        elif controls["requires"]:
            skipped["constrained_run"] += 1
        else:
            key = (plan["input_hash"], plan["output_hash"], tuple(plan["context_refs"]))
            groups[key][plan.get("skill_omission")].append(run_id)
    studies, ambiguous = {}, set()
    for arms in groups.values():
        if None not in arms or len(arms) != 3:
            skipped["incomplete_group"] += 1
            continue
        full = arms[None][0]
        omissions = sorted(ids[0] for key, ids in arms.items() if key)
        if any(len(runs) != 1 for runs in arms.values()):
            # Dropping a repeated counterexample could otherwise manufacture support.
            ambiguous.add(tuple(sorted(ref for ref in arms if ref)))
            skipped["ambiguous_group"] += 1
        elif len(workers[full]) != 1 or any(
            workers[run] != workers[full] for run in omissions
        ):
            skipped["unmatched_roles"] += 1
        elif (
            len(starts[full]["skill_controls"]["versions"][next(iter(workers[full]))])
            != 2
        ):
            skipped["unused_composition"] += 1
        else:
            studies[full] = omissions
    if len(studies) > 32:
        raise ResearchGitError(
            "more than 32 matched studies, specify a bounded study set"
        )
    return dict(sorted(studies.items())), dict(sorted(skipped.items())), ambiguous


def _paired_cases(stats: dict) -> dict:
    """Join opposite omissions on the same full execution within one role."""
    paired = defaultdict(dict)
    for row in stats["strata"]:
        active = row["active_roles"]
        if (
            row["requires"]
            or "dependency_hash" in row
            or "outcome_hash" in row
            or "role_requires" in row
            or len(active) != 1
        ):
            continue
        role, order = next(iter(active.items()))
        if role not in _ROLES or len(order) != 2:
            continue
        if set().union(*row.get("planned_roles", active).values()) != set(order):
            continue
        pair = tuple(sorted(order))
        for case in row["cases"]:
            for run in case["full_runs"]:
                key = role, pair, case["case_hash"], run
                ref = row["omitted_version_ref"]
                paired[key][ref] = (
                    {**case, "conflict": True} if ref in paired[key] else case
                )

    cases = defaultdict(lambda: defaultdict(set))
    for (role, pair, case_hash, _), arms in paired.items():
        if set(arms) != set(pair):
            continue
        first, second = (arms[ref] for ref in pair)
        vote = "excluded"
        if first["conflict"] or second["conflict"]:
            vote = "conflict"
        elif first["included"] and second["included"]:
            vote = "no_direction"
            if first["full_completed"] and second["full_completed"]:
                # Removing A leaves B alone. If that fails while removing B
                # succeeds, A is a candidate prerequisite for B.
                if first["ablated_completed"] != second["ablated_completed"]:
                    vote = pair[1] if first["ablated_completed"] else pair[0]
        cases[role, pair][case_hash].add(vote)
    return cases


def _unsafe_nodes(graph: dict[str, list[str]]) -> set[str]:
    """Reject complete affected chains on cycles or context overflow."""
    rejected = set()
    for child in graph:
        seen, pending = set(), [child]
        while pending:
            ref = pending.pop()
            if ref in seen:
                continue
            seen.add(ref)
            parents = graph.get(ref, [])
            if child in parents or len(seen) > 3:
                rejected.add(child)
                break
            pending.extend(parents)
    while True:
        indirect = {
            node for node, parents in graph.items() if rejected.intersection(parents)
        }
        if indirect <= rejected:
            return rejected
        rejected.update(indirect)


def _infer(stats: dict, available: set[str], ambiguous=()) -> tuple[dict, list]:
    graphs, decisions = {role: {} for role in _ROLES}, []
    for (role, pair), cases in sorted(_paired_cases(stats).items()):
        votes = {
            key: next(iter(values)) if len(values) == 1 else "conflict"
            for key, values in sorted(cases.items())
        }
        counts = Counter(votes.values())
        parent, child = sorted(pair, key=lambda key: (-counts[key], key))
        if pair in ambiguous:
            reason = "ambiguous_repeats"
        elif not set(pair) <= available:
            reason = "version_unavailable"
        elif counts["conflict"] or counts[child]:
            reason = "conflicting_cases"
        elif counts[parent] < _MIN_CASES:
            reason = "insufficient_support"
        elif counts[parent] <= counts["no_direction"]:
            reason = "weak_support"
        else:
            reason = "suggested"
            graphs[role].setdefault(child, []).append(parent)
        decisions.append(
            {
                "role": role,
                "pair": list(pair),
                "case_votes": votes,
                "support": counts[parent],
                "opposing": counts[child],
                "no_direction": counts["no_direction"],
                "excluded": counts["excluded"],
                "reason": reason,
                **(
                    {"child": child, "prerequisite": parent}
                    if counts[parent] > counts[child]
                    else {}
                ),
            }
        )
    for role, graph in graphs.items():
        rejected = _unsafe_nodes(graph)
        for decision in decisions:
            if (
                decision["role"] == role
                and decision["reason"] == "suggested"
                and decision["child"] in rejected
            ):
                decision["reason"] = "cycle_or_context_limit"
        graphs[role] = {
            child: sorted(parents)
            for child, parents in sorted(graph.items())
            if child not in rejected
        }
    return graphs, decisions


def learn_skill_dependencies(
    repository: ResearchRepository,
    *,
    domain: str,
    studies: Mapping[str, Sequence[str]] | None = None,
) -> dict:
    """Recompute suggestions from historical control arms and filter to current pins."""
    from .skill_statistics import _StudySnapshot

    _validate_domain(domain)
    with _repository_read_lock(repository.path):
        snapshot = _StudySnapshot(repository)
        _, pins = snapshot.available_skills(domain)
        return _learn_snapshot(snapshot, domain, set(pins), studies)


def _learn_snapshot(snapshot, domain: str, available: set[str], studies=None) -> dict:
    from .skill_statistics import _aggregate_snapshot, _validate_studies

    discover = studies is None
    skipped, ambiguous = {}, set()
    if discover:
        studies, skipped, ambiguous = _discover(snapshot, domain)
    stats = (
        _aggregate_snapshot(snapshot, _validate_studies(studies))
        if studies or not discover
        else {"studies": [], "strata": [], "report_hash": None}
    )
    for stratum in stats["strata"]:
        refs = set().union(*stratum["planned_roles"].values())
        if any(snapshot.version(ref)["payload"]["domain"] != domain for ref in refs):
            raise ResearchGitError(
                "study does not belong to the requested skill domain"
            )
    graphs, decisions = _infer(stats, available, ambiguous)
    result = {
        "protocol_kind": "xscientist.skill-dependencies.v1",
        "domain": domain,
        "minimum_cases": _MIN_CASES,
        "discovered": discover,
        "skipped": skipped,
        "ambiguous_pairs": [list(pair) for pair in sorted(ambiguous)],
        "studies": stats["studies"],
        "statistics_hash": stats["report_hash"],
        "role_requires": graphs,
        "decisions": decisions,
        "causal_claim": False,
        "automatic_promotion_allowed": False,
        "limitations": [
            "Suggestions use single-role two-member comparisons with both omissions.",
            "An asymmetric completion pattern can reflect a stronger standalone procedure.",
            "Only an explicit request applies suggestions to a new composition.",
        ],
    }
    return {**result, "report_hash": canonical_content_hash(result)}
