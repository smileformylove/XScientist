"""Pair development observations without forwarding individual source records."""

from fractions import Fraction

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest

from .research_git import ResearchGitError
from .research_proposals import _fields, _number, validate_proposal_history
from .research_transfer_evaluation import _HASH, _valid

_SCORES = ("parent_score", "candidate_score", "baseline_score")


def _summary(key, context, by_source):
    rows = [by_source[source] for source in sorted(by_source)]
    direction = 1 if context["direction"] == "maximize" else -1
    # Compare the declared decimal threshold exactly, including equality
    # (e.g. a 20.3 score against 20.1 with a 0.2 target).
    parent_gain = baseline_gain = 0
    for row in rows:
        parent, candidate, baseline = (Fraction(str(row[k])) for k in _SCORES)
        parent_gain += direction * (candidate - parent)
        baseline_gain += direction * (candidate - baseline)
    return {
        "proposal_hash": key,
        "scores_hash": digest(rows),
        "sources": len(rows),
        "mean_gain_vs_parent": float(parent_gain / len(rows)),
        "mean_gain_vs_baseline": float(baseline_gain / len(rows)),
        "met_threshold": parent_gain >= len(rows) * Fraction(str(context["min_gain"])),
        "evidence_scope": "caller_supplied_pairs_only",
    }


def summarize_proposal_feedback(history, observations=()):
    """Report observed proposals in design order. Positive gains favor the candidate.

    The caller is responsible for stratum membership, isolation from holdouts and
    measurement provenance. A threshold match does not establish replication.
    """
    designs = {
        row["proposal_hash"]: row["context"]
        for row in validate_proposal_history(history)
    }
    if type(observations) not in (list, tuple):
        raise ResearchGitError("expected a sequence of proposal observations")
    pairs = {}
    for row in observations:
        _fields(row, "proposal_hash", "source_hash", *_SCORES)
        key, source = row["proposal_hash"], row["source_hash"]
        if not _valid(key, _HASH) or key not in designs:
            raise ResearchGitError("observation must reference a proposal in history")
        if not _valid(source, _HASH) or source in pairs.setdefault(key, {}):
            raise ResearchGitError("invalid or duplicate proposal and source pair")
        if any(not _number(row[k]) for k in _SCORES):
            raise ResearchGitError("expected finite, portable proposal scores")
        if (
            designs[key]["parent"] == designs[key]["baseline"]
            and row["parent_score"] != row["baseline_score"]
        ):
            raise ResearchGitError("identical parent and baseline require equal scores")
        pairs[key][source] = row
    return [
        _summary(key, context, pairs[key])
        for key, context in designs.items()
        if key in pairs
    ]
