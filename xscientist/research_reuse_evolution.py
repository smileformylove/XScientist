"""Separate changes in paired development history and a versioned ARA catalog.

Each of the four routes must be committed and pinned before opening holdout
scores. A common evidence projection detects revised measurements. It cannot
prove chronology, independence of related sources or equal execution costs.
"""

from __future__ import annotations

import math

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest

from .research_asset_contribution import _score_table
from .research_asset_reuse import _growth_routes, _validate_rows
from .research_git import ResearchGitError
from .research_transfer_evaluation import _NAME, _fields, _paired, _valid

_CELLS = ("initial", "history", "catalog", "both")
_CONTRASTS = {
    "total": ("both", "initial"),
    "history_only": ("history", "initial"),
    "catalog_only": ("catalog", "initial"),
    "history_on_new_catalog": ("both", "catalog"),
    "catalog_on_new_history": ("both", "history"),
}


def _check_panel(snapshots, routes, examples):
    full = snapshots["both"]
    settings = full["settings"]
    sources = {k: set(snapshots[k]["protocol"]["learning_sources"]) for k in _CELLS}
    programs = {k: snapshots[k]["settings"]["programs"] for k in _CELLS}
    if not (
        sources["initial"] == sources["catalog"]
        and sources["history"] == sources["both"]
        and sources["initial"] < sources["both"]
    ):
        raise ResearchGitError("expected a strict history expansion in both catalogs")
    if not (
        programs["initial"] == programs["history"]
        and programs["catalog"] == programs["both"]
        and programs["initial"].items() < programs["both"].items()
    ):
        raise ResearchGitError(
            "expected a strict catalog expansion preserving all versions"
        )

    seen = set()
    _validate_rows(examples, settings, training=True, seen=seen)
    if seen != sources["both"]:
        raise ResearchGitError(
            "expected complete examples for exactly the expanded history"
        )
    ordered = sorted(examples, key=lambda r: r["source_hash"])
    for cell in _CELLS:
        snap = snapshots[cell]
        if (
            snap["policy"] != full["policy"]
            or snap["tasks_hash"] != full["tasks_hash"]
            or routes[cell].keys() != routes["both"].keys()
            or any(
                snap["settings"][k] != settings[k] for k in settings if k != "programs"
            )
            or any(
                not _valid(d.get("domain"), _NAME)
                or d["domain"] != full["decisions"][s].get("domain")
                for s, d in snap["decisions"].items()
            )
        ):
            raise ResearchGitError(
                "expected identical policy, metric, baseline, features and holdouts"
            )
        projection = [
            dict(row, scores={m: row["scores"][m] for m in programs[cell]})
            for row in ordered
            if row["source_hash"] in sources[cell]
        ]
        if digest(projection) != snap["examples_hash"]:
            raise ResearchGitError(
                f"revised examples or measurements in {cell} projection"
            )


def compare_reuse_evolution(snapshots, scores, *, expected_hashes, examples):
    """Compare a frozen 2×2 panel using one complete table of holdout scores.

    Both mappings use initial (old history, old catalog), history (new history,
    old catalog), catalog (old history, new catalog), and both (new history,
    new catalog). Supply matching independent protocol hashes and all development
    rows from both. New methods need paired results on the old sources too.

    Positive changes favor the expanded condition, including for a minimized
    metric. The interaction is the change in the history effect when adding
    methods. The sign test and deletion diagnostics use one unit per holdout.
    """
    _fields(snapshots, *_CELLS)
    _fields(expected_hashes, *_CELLS)
    routes = {k: _growth_routes(snapshots[k], expected_hashes[k]) for k in _CELLS}
    _check_panel(snapshots, routes, examples)
    plan = snapshots["both"]["protocol"]
    index = _score_table(plan, scores)
    sign = 1 if plan["direction"] == "maximize" else -1
    values = {
        s: {k: index[s, routes[k][s]["selected"]]["score"] for k in _CELLS}
        for s in routes["both"]
    }
    contrasts = {}
    for name, (later, earlier) in _CONTRASTS.items():
        rows = {
            s: {
                "conditional": {"score": sign * v[later]},
                "control": {"score": sign * v[earlier]},
            }
            for s, v in values.items()
        }
        contrasts[name] = dict(
            sources=len(rows),
            changed_routes=sum(
                routes[later][s]["selected"] != routes[earlier][s]["selected"]
                for s in rows
            ),
            **_paired(rows, "control", "score"),
        )
    # Form the difference of differences within each holdout before rounding,
    # so that four evaluations of the same source never become four votes.
    interaction = {
        s: {
            "conditional": {
                "score": sign
                * math.fsum((v["both"], -v["catalog"], -v["history"], v["initial"]))
            },
            "control": {"score": 0},
        }
        for s, v in values.items()
    }
    initial = snapshots["initial"]["protocol"]
    report = dict(
        protocol_kind="xscientist.research-reuse-evolution.v1",
        protocol_hashes=expected_hashes.copy(),
        scores_hash=digest([index[k] for k in sorted(index)]),
        examples_hash=snapshots["both"]["examples_hash"],
        metric=plan["metric"],
        direction=plan["direction"],
        sources=len(values),
        earlier_learning_sources=len(initial["learning_sources"]),
        later_learning_sources=len(plan["learning_sources"]),
        added_methods=sorted(set(plan["assets"]) - set(initial["assets"])),
        mean_scores={
            k: math.fsum(row[k] for row in values.values()) / len(values)
            for k in _CELLS
        },
        **contrasts,
        interaction=dict(
            sources=len(values), **_paired(interaction, "control", "score")
        ),
        scientific_promotion_allowed=False,
    )
    return {**report, "report_hash": digest(report)}
