"""Select versioned methods from independent paired development measurements.

Task features are input-only, comparable in the declared feature order. Domains
are reported for cross-task auditing, never inferred from scores. The caller
owns source independence, domain definitions and the program-to-hash mapping.
"""

from __future__ import annotations

import math
from copy import deepcopy
from fractions import Fraction

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest

from .research_asset_contribution import lock_asset_contribution
from .research_git import ResearchGitError, _repository_lock, _repository_read_lock
from .research_method_assets import _Graph, _REF
from .research_transfer_evaluation import _HASH, _NAME, _distinct, _fields, _valid

_KIND = "xscientist.research-asset-reuse.v1"
_SETTINGS = ("metric", "direction", "baseline", "programs", "feature_names")
_POLICY = dict(neighbors=5, max_rms_distance=2.5, min_sources=2, min_win_fraction="2/3")


def _number(x):
    return type(x) in (int, float) and -(2**52) < x < 2**52


def _validate_rows(rows, spec, *, training, seen):
    if type(rows) is not list or not rows:
        raise ResearchGitError("expected nonempty independent task rows")
    for row in rows:
        _fields(
            row, "source_hash", "domain", "features", *(("scores",) if training else ())
        )
        source = row["source_hash"]
        if not _valid(source, _HASH) or source in seen:
            raise ResearchGitError("invalid, duplicate or previously used source")
        seen.add(source)
        x = row["features"]
        if not (
            _valid(row["domain"], _NAME)
            and type(x) is list
            and len(x) == len(spec["feature_names"])
            and all(map(_number, x))
        ):
            raise ResearchGitError("expected a domain and aligned numeric features")
        if training:
            _fields(row["scores"], *spec["programs"])
            if not all(map(_number, row["scores"].values())):
                raise ResearchGitError("expected finite paired measurements")


def _validate(spec):
    _fields(spec, *_SETTINGS, "examples")
    programs = spec["programs"]
    if not (
        _valid(spec["metric"], _NAME)
        and spec["direction"] in ("maximize", "minimize")
        and type(programs) is dict
        and len(programs) >= 2
        and _distinct(list(programs), _NAME)
        and _distinct(list(programs.values()), _HASH)
        and _valid(spec["baseline"], _NAME)
        and spec["baseline"] in programs
        and _distinct(spec["feature_names"], _NAME)
        and spec["feature_names"]
    ):
        raise ResearchGitError("invalid metric, program versions, baseline or features")
    seen = set()
    _validate_rows(spec["examples"], spec, training=True, seen=seen)
    return seen


def _assess(spec, rows, threshold):
    """One vote per source. No single outlier can establish a positive gain."""
    sign = 1 if spec["direction"] == "maximize" else -1
    baseline = spec["baseline"]
    result = {}
    for asset in sorted(spec["programs"].keys() - {baseline}):
        # Compare the declared decimals exactly. A gain of 0.2 from 21.9 to
        # 22.1 must not clear a strictly greater than 0.2 cutoff.
        deltas = [
            sign
            * (Fraction(str(r["scores"][asset])) - Fraction(str(r["scores"][baseline])))
            for r in rows
        ]
        n = len(deltas)
        wins = sum(x > 0 for x in deltas)
        total = sum(deltas)
        avg = float(total / n) if n else None
        worst_loo = (total - max(deltas)) / (n - 1) if n > 1 else None
        if n < _POLICY["min_sources"]:
            reason = "insufficient_support"
        elif 3 * wins < 2 * n:
            reason = "inconsistent_gain"
        elif worst_loo <= Fraction(str(threshold)):
            reason = "unstable_gain"
        else:
            reason = "supported"
        result[asset] = dict(
            reason=reason,
            sources=n,
            wins=wins,
            mean_gain=avg,
            min_leave_one_out_gain=float(worst_loo) if worst_loo is not None else None,
        )
    return result


def _select(rows, baseline, removed=None):
    # Removing an asset changes the eligible catalog, never the neighborhood.
    eligible = [m for m in rows if m != removed and rows[m]["reason"] == "supported"]
    return max(eligible, key=lambda m: rows[m]["mean_gain"], default=baseline)


def _design(spec, tasks, min_gain, provenance):
    seen = _validate(spec)
    _validate_rows(tasks, spec, training=False, seen=seen)
    if not _number(min_gain) or min_gain < 0:
        raise ResearchGitError("expected a finite nonnegative min_gain")
    rows = sorted(spec["examples"], key=lambda r: r["source_hash"])
    baseline = spec["baseline"]
    global_rows = _assess(spec, rows, min_gain)
    pooled = _select(global_rows, baseline)
    # Compute scale from development only. A constant feature cannot establish
    # support for an unseen level, even if all other dimensions are close.
    scales = []
    for values in zip(*(r["features"] for r in rows)):
        if min(values) == max(values):
            scales.append(0)
            continue
        center = math.fsum(values) / len(values)
        scales.append(
            math.sqrt(math.fsum((x - center) ** 2 for x in values) / len(values))
        )

    def distance(row, query):
        offsets = []
        for x, y, scale in zip(row["features"], query["features"], scales):
            if scale == 0 and x != y:
                return math.inf
            offsets.append((x - y) / scale if scale else 0)
        return math.hypot(*offsets) / math.sqrt(len(scales))

    decisions, routes = {}, []
    for query in tasks:
        source = query["source_hash"]
        neighbors = sorted(
            ((distance(r, query), r) for r in rows), key=lambda pair: pair[0]
        )
        local = [(d, r) for d, r in neighbors if d <= _POLICY["max_rms_distance"]][
            : _POLICY["neighbors"]
        ]
        stats = _assess(spec, [r for _, r in local], min_gain)
        selected = _select(stats, baseline)
        routes.append(
            {
                "source_hash": source,
                "fixed": baseline,
                "global": pooled,
                "selected": selected,
                "without": {m: _select(stats, baseline, m) for m in stats},
            }
        )
        decisions[source] = {
            "domain": query["domain"],
            "selected": selected,
            "global": pooled,
            "rows": stats,
            "neighbors": [
                dict(
                    source_hash=r["source_hash"],
                    domain=r["domain"],
                    cross_domain=r["domain"] != query["domain"],
                    distance=d,
                )
                for d, r in local
            ],
        }
    context = {
        "protocol_kind": _KIND,
        "policy": dict(_POLICY, min_gain=min_gain),
        "settings": {k: deepcopy(spec[k]) for k in _SETTINGS},
        "examples_hash": digest(rows),
        "tasks_hash": digest(tasks),
        "provenance": provenance,
        "global_rows": global_rows,
        "decisions": decisions,
    }
    protocol = lock_asset_contribution(
        {
            "metric": spec["metric"],
            "direction": spec["direction"],
            "assets": list(global_rows),
            "learning_sources": [r["source_hash"] for r in rows],
            "tasks": routes,
            "context_hash": digest(context),
        }
    )
    return {**context, "protocol": protocol}


def design_asset_reuse(spec, tasks, *, min_gain=0.0):
    """Lock routes from caller-supplied development measurements.

    spec binds a metric, direction, baseline, programs (name to code digest),
    feature_names and examples. Each example has source_hash, domain, features
    and scores (one per program). Tasks have the same fields except scores.
    Save the returned protocol and pin its hash before evaluating any task
    with evaluate_asset_contribution.
    """
    return _design(spec, tasks, min_gain, None)


def _records(spec):
    sources = sorted(_validate(spec))
    provenance = {"dataset_hashes": sources, "code_hash": digest(spec["programs"])}
    common = {"protocol_kind": _KIND, "measurement_hash": digest(spec)}
    return (
        {**common, "status": "completed", "metrics": deepcopy(spec)},
        {**common, "result": "Paired development scores for versioned methods."},
        provenance,
    )


def record_reuse_evidence(repo, spec):
    """Record a paired batch in ARA. The caller commits it after review."""
    attempt, evidence, provenance = _records(spec)
    with _repository_lock(repo.path):
        aid = repo.record(
            "experiment_attempt", attempt, state="completed", provenance=provenance
        ).object_id
        eid = repo.record(
            "evidence",
            evidence,
            state="completed",
            provenance=provenance,
            relations=[{"type": "derived_from", "target": aid}],
        ).object_id
    return dict(attempt_id=aid, evidence_id=eid)


def _read(graph, ref):
    evidence = graph.active(ref, "evidence")
    links = evidence["relations"]
    if len(links) != 1 or links[0]["type"] != "derived_from":
        raise ResearchGitError("expected one linked reuse experiment")
    attempt = graph.active(links[0]["target"], "experiment_attempt")
    spec = attempt["payload"].get("metrics")
    measurement, summary, provenance = _records(spec)
    if (
        digest(attempt["payload"]) != digest(measurement)
        or digest(evidence["payload"]) != digest(summary)
        or any(
            obj["provenance"].get(k) != v
            for obj in (attempt, evidence)
            for k, v in provenance.items()
        )
    ):
        raise ResearchGitError("inconsistent committed reuse evidence")
    return spec


def snapshot_asset_reuse(repo, *, evidence_ids, tasks, min_gain=0.0):
    """Replay active committed batches, rejecting even secondary source exposure."""
    if not _distinct(evidence_ids, _REF) or not evidence_ids:
        raise ResearchGitError("expected distinct evidence IDs")
    with _repository_read_lock(repo.path):
        graph = _Graph(repo)
        batches = [_read(graph, ref) for ref in evidence_ids]
        head = repo.status()["head"]
        exposed = {
            h
            for obj in graph.objects.values()
            if obj["kind"] == "experiment_attempt"
            for h in obj["provenance"].get("dataset_hashes", [])
        }
    settings = {k: batches[0][k] for k in _SETTINGS}
    if any(any(batch[k] != v for k, v in settings.items()) for batch in batches[1:]):
        raise ResearchGitError("changed reuse metric, catalog or feature contract")
    _validate_rows(tasks, settings, training=False, seen=exposed)
    examples = [r for b in batches for r in b["examples"]]
    return _design(
        dict(settings, examples=examples),
        tasks,
        min_gain,
        {"head": head, "evidence_ids": sorted(evidence_ids)},
    )
