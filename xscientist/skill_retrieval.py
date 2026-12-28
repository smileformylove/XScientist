"""Deterministic, offline retrieval of selected advisory procedures."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Mapping, Sequence

from .research_git import ResearchGitError
from .skill_graph import compose_ranked
from .skill_semantic import (
    ACTIONS,
    CONCEPTS,
    GENERIC,
    VISUAL,
    PrecomputedEmbeddings,
    concept_similarity,
    terms,
)

_SLUG = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_ROLE_TYPE = {"inspector": "procedure_template", "repair_planner": "repair_strategy"}


def _slug(value: object) -> bool:
    return (
        isinstance(value, str)
        and 1 <= len(value) <= 64
        and bool(_SLUG.fullmatch(value))
    )


def _eligible(candidate: dict, domain: str) -> bool:
    if not isinstance(candidate, dict):
        return False
    ref = candidate.get("version_ref")
    text = candidate.get("markdown")
    health = candidate.get("health")
    if (
        candidate.get("domain") != domain
        or candidate.get("status") != "reusable"
        or candidate.get("operating_available", True) is not True
        or candidate.get("pending_runs")
        or candidate.get("selected") is not True
        or candidate.get("current_ref") != ref
        or candidate.get("automatic_application_allowed", False) is not False
        or candidate.get("production_promotion_allowed", False) is not False
        or not _slug(candidate.get("skill_id"))
        or candidate.get("skill_type") not in _ROLE_TYPE.values()
        or not isinstance(ref, str)
        or not re.fullmatch(r"rso-[0-9a-f]{16}", ref)
        or not isinstance(text, str)
        or len(text) > 6144
        or not text.strip()
        or not isinstance(health, dict)
    ):
        return False
    samples, failures = health.get("samples"), health.get("failures")
    if (
        type(samples) is not int
        or type(failures) is not int
        or not 0 <= failures <= samples <= 5
        or health.get("retire", False) is not False
        or (samples == 5 and failures >= 3)
    ):
        return False
    try:
        digest = "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()
    except UnicodeEncodeError:
        return False
    return digest == candidate.get("skill_artifact_hash")


def _induced_terms(induction: dict | None) -> set[str]:
    # Only shared operations count. A one-off branch may not apply to this task.
    if (
        not isinstance(induction, dict)
        or induction.get("method") != "ordered_common_steps.v1"
    ):
        return set()
    steps = induction.get("shared_steps")
    count = induction.get("run_count")
    if type(count) is not int or not 2 <= count <= 8 or not isinstance(steps, list):
        return set()
    terms = {step for step in steps if isinstance(step, str) and step in ACTIONS}
    if "video.inspect" in steps:
        terms.update(("inspect", "video"))
    return terms


def _procedure(markdown: str) -> str:
    # Generated SKILL.md files vary in name and description even when their
    # actual procedure is identical. Ignore front matter and generic guard text.
    body = markdown.replace("\r\n", "\n").strip()
    if body.startswith("---\n"):
        _, separator, content = body[4:].partition("\n---\n")
        if separator:
            body = content
    if "## Procedure\n" in body:
        body = body.partition("## Procedure\n")[2].partition("\n## Exit checks")[0]
    return " ".join(body.casefold().split())


def _match(
    candidate: dict,
    task: str,
    query: set[str],
    role: str,
    procedure: str,
    embeddings: PrecomputedEmbeddings,
) -> dict | None:
    name = candidate["skill_id"]
    name_terms = terms(name)
    # Neither generic guard language nor the numbering of steps is a topic.
    procedure_terms = set()
    body = procedure.partition("## failure handling")[0]
    for sentence in re.split(r"[。.!?]", body):
        features = terms(sentence)
        # "Sampled video frames" does not mean a sample-review procedure.
        if "video" in features:
            features.discard("sample")
        procedure_terms.update(features & (CONCEPTS | ACTIONS))
    if candidate["skill_type"] == "repair_strategy":
        procedure_terms.update(("repair", "failure"))
    exact = re.search(r"(?<![a-z0-9-])" + re.escape(name) + r"(?![a-z0-9-])", task)
    topics = query - GENERIC
    if not name_terms - GENERIC and "-" not in name:
        exact = False
    if not topics and not exact:
        return None
    named = topics & name_terms
    described = topics & procedure_terms
    actions = query & ACTIONS & (name_terms | procedure_terms)
    semantic = concept_similarity(query, name_terms, procedure_terms)
    embedded = embeddings.similarity(candidate["skill_artifact_hash"])
    # Keep imprecise semantic neighbors and weak external vectors from
    # triggering a dispatch without a literal topic match.
    if not (exact or named or described or semantic >= 0.4 or embedded >= 0.85):
        return None
    health = candidate["health"]
    samples, failures = health["samples"], health["failures"]
    signals = {
        "exact_id": 128 if exact else 0,
        "name_terms": 18 * min(3, len(named)),
        "procedure_terms": 10
        * min(3, len(described - VISUAL) + bool(described & VISUAL)),
        "semantic_similarity": round(12 * semantic) if semantic >= 0.4 else 0,
        "embedding_similarity": round(20 * embedded) if embedded >= 0.85 else 0,
        "operation": 8 if actions else 0,
        "role_fit": 10 if candidate["skill_type"] == _ROLE_TYPE[role] else 0,
        "shared_steps": 6 if query & _induced_terms(candidate.get("induction")) else 0,
        "successful_use": samples - failures,
        "recent_failures": -3 * failures,
    }
    return {
        "skill_id": name,
        "version_ref": candidate["version_ref"],
        "score": sum(signals.values()),
        "semantic_score": semantic,
        **({"embedding_score": embedded} if embedded else {}),
        "reasons": [reason for reason, points in signals.items() if points],
        "samples": samples,
        "failures": failures,
    }


def compose_skills(
    candidates: list[dict],
    *,
    task: str,
    domain: str,
    role: str = "inspector",
    limit: int = 3,
    budget_tokens: int = 1536,
    requires: Mapping[str, Sequence[str]] | None = None,
    query_vector: Sequence[float] | None = None,
    skill_vectors: Mapping[str, Sequence[float]] | None = None,
) -> dict:
    """Rank SkillLibrary.show results enriched with type and recent usage.

    The caller verifies the stored history and CAS bytes. Only the complete
    `skills` array enters role context. Match explanations stay on the host and
    never include query terms. No field is sent for an empty selection.

    Optionally supply a query vector and precomputed vectors keyed by the
    exact skill_artifact_hash. Missing entries use the offline matcher alone.
    """
    return _compose(
        candidates,
        task=task,
        domain=domain,
        role=role,
        limit=limit,
        budget_tokens=budget_tokens,
        requires=requires,
        query_vector=query_vector,
        skill_vectors=skill_vectors,
        reports=None,
    )


def _compose(
    candidates: list[dict],
    *,
    task: str,
    domain: str,
    role: str,
    limit: int,
    budget_tokens: int,
    requires: Mapping[str, Sequence[str]] | None,
    query_vector: Sequence[float] | None,
    skill_vectors: Mapping[str, Sequence[float]] | None,
    reports: dict | None,
) -> dict:
    """Only SkillLibrary passes reports, recomputed under its read lease."""
    if (
        not isinstance(candidates, list)
        or not _slug(domain)
        or not isinstance(role, str)
        or role not in _ROLE_TYPE
        or not isinstance(task, str)
        or len(task) > 4096
        or not task.strip()
        or type(limit) is not int
        or not 1 <= limit <= 3
        or type(budget_tokens) is not int
        or not 1 <= budget_tokens <= 1536
    ):
        raise ResearchGitError("invalid automatic Skill retrieval request")

    task = unicodedata.normalize("NFKC", task).casefold()
    query = terms(task)
    embeddings = PrecomputedEmbeddings(query_vector, skill_vectors)
    eligible = {}
    ranked = []
    for candidate in candidates:
        if not _eligible(candidate, domain):
            continue
        procedure = _procedure(candidate["markdown"])
        if not procedure:
            continue
        ref = candidate["version_ref"]
        if ref in eligible:
            if eligible[ref][0] != candidate:
                raise ResearchGitError("ambiguous skill version in retrieval")
            continue
        eligible[ref] = (candidate, procedure)
        scoring = candidate
        if reports is not None:
            # Eligibility and retirement always use the unfiltered operating state.
            scoring = {**candidate, "health": reports[ref]["ranking_health"]}
        match = _match(scoring, task, query, role, procedure, embeddings)
        if match is not None:
            if reports is not None:
                report = reports[ref]
                policy = report["evolution"]
                delta = policy["score_delta"]
                match.update(
                    outcome_delta=delta,
                    outcome_action=policy["action"],
                    signal_hash=report["signal_hash"],
                )
                if delta:
                    match["score"] += delta
                    match["reasons"].append("research_outcomes")
            ranked.append((match, candidate, procedure))
    ranked.sort(
        key=lambda row: (-row[0]["score"], row[0]["skill_id"], row[0]["version_ref"])
    )

    return compose_ranked(
        ranked, eligible, requires=requires, limit=limit, budget_tokens=budget_tokens
    )
