"""Version-pinned skill prerequisites for one advisory composition."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from ai_scientist.utils.semantic_memory import estimate_text_tokens

from .research_git import ResearchGitError

_CONTEXT = ("skill_id", "domain", "version_ref", "skill_artifact_hash", "markdown")


def parse_requirements(edges: Sequence[str]) -> dict[str, list[str]]:
    """Parse repeatable CLI edges. The planner verifies both endpoint pins."""
    result = {}
    for edge in edges:
        child, separator, parent = edge.partition("=")
        if not separator or not child or not parent:
            raise ResearchGitError(
                "expected --requires CHILD_VERSION=PREREQUISITE_VERSION"
            )
        result.setdefault(child, []).append(parent)
    return result


def _closures(
    requirements: Mapping[str, Sequence[str]], eligible: dict
) -> tuple[dict, dict]:
    """Validate the entire supplied DAG, even unreachable or oversized components."""
    if not isinstance(requirements, Mapping) or len(requirements) > 64:
        raise ResearchGitError("expected a bounded skill dependency graph")
    edges = {}
    for ref, parents in requirements.items():
        if (
            ref not in eligible
            or not isinstance(parents, (tuple, list))
            or not 1 <= len(parents) <= 2
            or not all(isinstance(p, str) and p in eligible for p in parents)
            or len(set(parents)) != len(parents)
        ):
            raise ResearchGitError(
                "skill dependencies require distinct available versions in this domain"
            )
        edges[ref] = sorted(parents)
    visiting, resolved = set(), {}

    def visit(ref):
        if ref in visiting:
            raise ResearchGitError("cycle in skill dependencies")
        if ref not in resolved:
            visiting.add(ref)
            order = {}
            for parent in edges.get(ref, ()):
                order.update(dict.fromkeys(visit(parent)))
            visiting.remove(ref)
            resolved[ref] = (*order, ref)
        return resolved[ref]

    for ref in edges:
        visit(ref)
    return edges, resolved


def role_skill_context(skills: list[dict], edges: Mapping[str, Sequence[str]]) -> dict:
    """Use exactly the same fields for costing and for the worker handoff."""
    if not skills:
        return {}
    refs = {item["version_ref"] for item in skills}
    active = {
        child: parents for child, parents in sorted(edges.items()) if child in refs
    }
    return {"skills": skills, **({"skill_requires": active} if active else {})}


def compose_ranked(
    ranked: list,
    eligible: dict,
    *,
    requires: Mapping[str, Sequence[str]] | None,
    limit: int,
    budget_tokens: int,
) -> dict:
    """Pack complete prerequisite closures in rank order. No partial admissions."""
    edges, closures = _closures({} if requires is None else requires, eligible)
    ranked_matches = {match["version_ref"]: match for match, _, _ in ranked}
    chosen, skills, matches = set(), [], []
    names, procedures = set(), set()
    estimated = 0
    for match, _, _ in ranked:
        ref = match["version_ref"]
        new = [key for key in closures.get(ref, (ref,)) if key not in chosen]
        if not new or len(new) + len(chosen) > limit:
            continue
        rows = [eligible[key] for key in new]
        new_names = names.union(item["skill_id"] for item, _ in rows)
        new_procedures = procedures.union(procedure for _, procedure in rows)
        if len(new_names) != len(chosen) + len(rows) or len(new_names) != len(
            new_procedures
        ):
            continue
        proposed = skills + [
            {**{key: item[key] for key in _CONTEXT}, "mode": "automatic"}
            for item, _ in rows
        ]
        cost = estimate_text_tokens(role_skill_context(proposed, edges))
        if cost > budget_tokens:
            continue
        for item, _ in rows:
            key = item["version_ref"]
            info = ranked_matches.get(key)
            if info is None:
                info = {
                    "version_ref": key,
                    "skill_id": item["skill_id"],
                    "score": 0,
                    "reasons": [],
                    "semantic_score": 0.0,
                    "samples": item["health"]["samples"],
                    "failures": item["health"]["failures"],
                }
            if key != ref:
                info = {**info, "reasons": [*info["reasons"], "prerequisite"]}
            matches.append(info)
        chosen.update(new)
        skills, estimated = proposed, cost
        names, procedures = new_names, new_procedures
        if len(chosen) == limit:
            break
    result = {"skills": skills, "matches": matches, "estimated_tokens": estimated}
    if edges:
        result["requires"] = {
            ref: parents for ref, parents in sorted(edges.items()) if ref in chosen
        }
    return result
