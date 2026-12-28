"""Calibrate a two-phase detector with source-disjoint hard negatives."""

from __future__ import annotations

import json
import math
import re
from decimal import Decimal
from collections import defaultdict
from pathlib import Path

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from ai_scientist.utils.safe_files import read_bounded_regular_file

from .research_git import ResearchGitError

SEARCH = "xscientist.video-action-search.v1"
PROFILE = "xscientist.video-action-calibration.v1"
_HASH = re.compile(r"sha256:[0-9a-f]{64}")
_KINDS = {"reverse", "missing"}


def _require(ok, message):
    if not ok:
        raise ResearchGitError(message)


def _object(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError
    return value


def load_record(path: str | Path):
    try:
        data = read_bounded_regular_file(
            path, maximum=512 * 1024, label="action_record"
        )
        result = json.loads(data.decode("utf-8"), object_pairs_hook=_object)
        if not isinstance(result, dict):
            raise ValueError
        digest(result)
        return result
    except (ValueError, TypeError, RecursionError, OSError, OverflowError):
        raise ResearchGitError("invalid video action record") from None


def _hash(value):
    return isinstance(value, str) and _HASH.fullmatch(value) is not None


def _profile(space, rows, target):
    _require(
        _hash(space) and type(target) in (int, float) and 0 < target < 1,
        "provide an encoder policy and a false positive target between zero and one",
    )
    _require(
        isinstance(rows, list) and 8 <= len(rows) <= 512,
        "provide 8-512 negative reports",
    )
    grouped = defaultdict(dict)
    seen = set()
    for row in rows:
        _require(
            isinstance(row, dict)
            and set(row) == {"source", "case", "kind", "score", "search_hash"},
            "invalid calibration case",
        )
        source, case, kind, score, pin = (
            row[k] for k in ("source", "case", "kind", "score", "search_hash")
        )
        _require(
            _hash(source)
            and _hash(case)
            and _hash(pin)
            and isinstance(kind, str)
            and kind in _KINDS
            and type(score) in (int, float)
            and 0 <= score <= 1,
            "invalid calibration values",
        )
        _require(case not in seen, "duplicate negative query or relabeled case")
        seen.add(case)
        grouped[source].setdefault(kind, []).append(score)
    _require(
        len(grouped) >= 4 and all(set(g) == _KINDS for g in grouped.values()),
        "each of at least four independent sources needs reverse and missing-step examples",
    )
    maxima = sorted(
        max(max(values) for values in group.values()) for group in grouped.values()
    )
    # One vote per source. Accept strictly ABOVE the empirical order statistic.
    # Decimal arithmetic avoids a spurious extra rank for decimal CLI values.
    rank = math.ceil((len(maxima) + 1) * (1 - Decimal(str(target))))
    _require(
        rank <= len(maxima),
        "more calibration sources required for this false positive target",
    )
    threshold = maxima[rank - 1]
    profile = {
        "protocol_kind": PROFILE,
        "policy_hash": space,
        "source_count": len(maxima),
        "case_count": len(rows),
        "target_fpr": target,
        "rank": rank,
        "exclusive_threshold": threshold,
        "sources_above_threshold": sum(s > threshold for s in maxima),
        "negatives": sorted(rows, key=lambda x: x["case"]),
        "limitations": "Labels are caller declarations. The per-source cutoff assumes comparable sampling and sources. It does not guarantee a deployment error rate.",
    }
    return {**profile, "calibration_hash": digest(profile)}


def calibrate_action_negatives(examples, *, target_fpr=0.2):
    """Fit from (kind, uncalibrated search report, trusted search_hash) triples."""
    rows = []
    space = None
    _require(
        isinstance(examples, (tuple, list)) and 8 <= len(examples) <= 512,
        "provide 8-512 negative reports",
    )
    for example in examples:
        _require(
            isinstance(example, (list, tuple)) and len(example) == 3,
            "invalid calibration example",
        )
        kind, report, pin = example
        try:
            if not isinstance(report, dict) or not _hash(pin):
                raise ValueError
            unsigned = {k: v for k, v in report.items() if k != "search_hash"}
            if (
                report["protocol_kind"] != SEARCH
                or report["search_hash"] != pin
                or digest(unsigned) != pin
                or report["calibration_hash"] is not None
                or digest(report["policy"]) != report["policy_hash"]
            ):
                raise ValueError
            source = report["source_content_hash"]
            query = report["query_hash"]
            frames = report["frame_refs"]
            if (
                not _hash(query)
                or not isinstance(frames, list)
                or not 1 <= len(frames) <= 32
            ):
                raise ValueError
            # Do not grant extra votes for a renamed asset, changed evidence ID
            # or slightly shifted selector resolving to the same sampled points.
            points = [[f["timestamp_seconds"], f["artifact_hash"]] for f in frames]
            if any(
                type(t) not in (int, float) or t < 0 or not _hash(h) for t, h in points
            ) or any(a[0] >= b[0] for a, b in zip(points, points[1:])):
                raise ValueError
            case = digest([source, query, points])
            policy = report["policy_hash"]
            _require(
                _hash(policy) and space in (None, policy),
                "cannot mix action scoring policies",
            )
            space = policy
            rows.append(
                dict(
                    source=source,
                    case=case,
                    kind=kind,
                    score=report["candidate_score"],
                    search_hash=pin,
                )
            )
        except (ValueError, KeyError, TypeError, RecursionError, OverflowError):
            raise ResearchGitError(
                "expected a pinned, uncalibrated action search"
            ) from None
    return _profile(space, rows, target_fpr)


def calibration_threshold(profile, pin, policy_hash, source):
    """Recompute every summary field and reject self-calibration."""
    if profile is None and pin is None:
        return 0.0
    _require(
        isinstance(profile, dict)
        and _hash(pin)
        and profile.get("policy_hash") == policy_hash,
        "calibration requires the matching policy and a trusted hash",
    )
    rebuilt = _profile(policy_hash, profile.get("negatives"), profile.get("target_fpr"))
    try:
        valid = rebuilt["calibration_hash"] == pin and digest(rebuilt) == digest(
            profile
        )
    except (ValueError, TypeError, RecursionError, OverflowError):
        valid = False
    _require(valid, "invalid or untrusted action calibration")
    _require(
        all(row["source"] != source for row in rebuilt["negatives"]),
        "action source overlaps the calibration set",
    )
    return rebuilt["exclusive_threshold"]
