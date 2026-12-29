"""Measure the contribution of a deployed asset library on matched sources.

Lock all choices before opening holdout scores, including the result of rerunning
the policy without each asset. One score per source and method is shared across
all comparisons. This assumes that removing an asset only changes selection,
not the behavior of the remaining methods. Version a changed implementation
separately. A hash cannot establish chronology or unreported source overlaps.
"""

from __future__ import annotations

from copy import deepcopy

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest

from .research_git import ResearchGitError
from .research_transfer_evaluation import (
    _HASH,
    _NAME,
    _distinct,
    _fields,
    _paired,
    _valid,
)

_PROTOCOL = "xscientist.research-asset-contribution-protocol.v1"


def lock_asset_contribution(spec):
    """Pin a single metric and the full counterfactual routing table.

    Each task supplies source_hash, fixed, global, selected, and without.
    The latter maps every evaluated asset name to the replacement choice.
    Choices come from the assets plus the task's fixed baseline. Include
    that baseline in assets to measure its own removal. An optional context_hash
    can bind the policy, library revisions and evidence used to make choices.
    """
    keys = ["metric", "direction", "assets", "learning_sources", "tasks"]
    if type(spec) is dict and "context_hash" in spec:
        keys.append("context_hash")
        if not _valid(spec["context_hash"], _HASH):
            raise ResearchGitError("expected a contribution context hash")
    _fields(spec, *keys)
    if not _valid(spec["metric"], _NAME) or spec["direction"] not in (
        "maximize",
        "minimize",
    ):
        raise ResearchGitError("expected a named metric and optimization direction")
    if not _distinct(spec["assets"], _NAME) or not spec["assets"]:
        raise ResearchGitError("expected distinct asset names")
    if not _distinct(spec["learning_sources"], _HASH):
        raise ResearchGitError("expected distinct learning sources")
    if type(spec["tasks"]) is not list or not spec["tasks"]:
        raise ResearchGitError("expected nonempty holdout tasks")

    assets = set(spec["assets"])
    seen = set(spec["learning_sources"])
    for task in spec["tasks"]:
        _fields(task, "source_hash", "fixed", "global", "selected", "without")
        source = task["source_hash"]
        if not _valid(source, _HASH) or source in seen:
            raise ResearchGitError("invalid, duplicate or previously used holdout")
        seen.add(source)
        if not _valid(task["fixed"], _NAME):
            raise ResearchGitError("invalid fixed method")
        choices = assets | {task["fixed"]}
        _fields(task["without"], *spec["assets"])
        for method in (task["global"], task["selected"], *task["without"].values()):
            if not _valid(method, _NAME) or method not in choices:
                raise ResearchGitError("choice outside the frozen asset catalog")
        if any(asset == pick for asset, pick in task["without"].items()):
            raise ResearchGitError("removed asset cannot be reselected")

    plan = {"protocol_kind": _PROTOCOL, **deepcopy(spec)}
    return {**plan, "protocol_hash": digest(plan)}


def _score_table(plan, scores):
    required = {
        (task["source_hash"], method)
        for task in plan["tasks"]
        for method in set(plan["assets"]) | {task["fixed"]}
    }
    if type(scores) is not list or len(scores) != len(required):
        raise ResearchGitError("expected one score per holdout and method")
    index = {}
    for row in scores:
        _fields(row, "source_hash", "method", "score")
        value = row["score"]
        if (
            not _valid(row["source_hash"], _HASH)
            or not _valid(row["method"], _NAME)
            or type(value) not in (int, float)
            or not -(2**53) < value < 2**53
        ):
            raise ResearchGitError("invalid source, method or finite score")
        key = row["source_hash"], row["method"]
        if key not in required or key in index:
            raise ResearchGitError("unexpected or duplicate source and method")
        index[key] = row.copy()
    return index


def evaluate_asset_contribution(protocol, scores, *, expected_protocol_hash):
    """Evaluate locked choices, with positive deltas always indicating benefit.

    Removal measures the full policy effect, including indirect reroutes. Realized
    contribution counts the same paired contrasts only on selected sources and
    zero elsewhere. On_selected changes the denominator to selected sources.
    Forced use versus fixed is a separate diagnostic, never a deployment gain.
    """
    if (
        type(protocol) is not dict
        or protocol.get("protocol_kind") != _PROTOCOL
        or not _valid(expected_protocol_hash, _HASH)
        or protocol.get("protocol_hash") != expected_protocol_hash
    ):
        raise ResearchGitError("expected a pinned asset contribution protocol")
    plan = lock_asset_contribution(
        {
            k: v
            for k, v in protocol.items()
            if k not in ("protocol_kind", "protocol_hash")
        }
    )
    if plan["protocol_hash"] != expected_protocol_hash:
        raise ResearchGitError("asset contribution protocol hash mismatch")
    index = _score_table(plan, scores)
    tasks = {t["source_hash"]: t for t in plan["tasks"]}
    sign = 1 if plan["direction"] == "maximize" else -1

    def paired(left, right):
        # Reuse transfer's source-level rounding, sign test and sensitivity.
        rows = {
            s: {
                "conditional": {"score": sign * index[s, method]["score"]},
                "control": {"score": sign * index[s, right[s]]["score"]},
            }
            for s, method in left.items()
        }
        return {"sources": len(rows), **_paired(rows, "control", "score")}

    fixed = {s: task["fixed"] for s, task in tasks.items()}
    selected = {s: task["selected"] for s, task in tasks.items()}
    effects = {}
    for asset in plan["assets"]:
        without = {s: t["without"][asset] for s, t in tasks.items()}
        used = {s: pick for s, pick in selected.items() if pick == asset}
        effects[asset] = {
            "selected_count": len(used),
            "selected_sources": list(used),
            "indirect_reroutes": [
                s for s in tasks if s not in used and without[s] != selected[s]
            ],
            "forced_vs_fixed": paired(dict.fromkeys(tasks, asset), fixed),
            "removal": paired(selected, without),
            "realized": paired({**without, **used}, without),
            "on_selected": paired(used, without) if used else None,
        }
    report = {
        "protocol_kind": "xscientist.research-asset-contribution.v1",
        "protocol_hash": expected_protocol_hash,
        "scores_hash": digest([index[key] for key in sorted(index)]),
        "metric": plan["metric"],
        "direction": plan["direction"],
        "sources": len(tasks),
        "vs_fixed": paired(selected, fixed),
        "vs_global": paired(selected, {s: t["global"] for s, t in tasks.items()}),
        "assets": effects,
    }
    return {**report, "report_hash": digest(report)}
