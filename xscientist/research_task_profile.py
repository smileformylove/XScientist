"""Bounded training summaries for comparing classification tasks.

The host supplies the source identity and isolates the training partition.
The digest binds this summary to the declared source, not to a verified split.
"""

from __future__ import annotations

import math
import re
from collections import Counter

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest

from .research_git import ResearchGitError

_KIND = "xscientist.research-task-profile.v1"
_OBJECTIVE = "classification_accuracy"
_HASH = re.compile(r"sha256:[0-9a-f]{64}")
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/+-]{0,95}")
_ORDERED = ("image", "video", "signal")
_MAX_ROWS, _MAX_COLUMNS, _MAX_CELLS = 100_000, 65_536, 16_000_000
_COUNTS = ("samples", "features", "classes")
# Distances per doubling of a count, or per full range of a fraction.
_WEIGHTS = {
    "log2_samples": 0.11,
    "log2_features": 0.12,
    "log2_classes": 0.14,
    "imbalance": 0.5,
    "sparsity": 0.5,
    "constant_fraction": 0.35,
    "mean_abs_correlation": 0.35,
    "class_separation": 0.45,
    "adjacent_variation": 0.4,
    "change_fraction": 0.4,
}
_FIELDS = {
    "protocol_kind",
    "objective",
    "source_hash",
    "modality",
    "baseline",
    "profile_hash",
    *_COUNTS,
    *_WEIGHTS,
}


def _require(ok):
    if not ok:
        raise ResearchGitError("invalid research task profile or training data")


def _identity(source_hash, modality, baseline):
    _require(
        type(source_hash) is str
        and _HASH.fullmatch(source_hash)
        and type(modality) is str
        and modality in ("tabular", "text", *_ORDERED)
        and type(baseline) is str
        and _NAME.fullmatch(baseline)
    )


def _shape(samples, features, classes):
    _require(
        all(type(x) is int for x in (samples, features, classes))
        and 2 <= classes <= samples <= _MAX_ROWS
        and 1 <= features <= _MAX_COLUMNS
        and samples * features <= _MAX_CELLS
    )
    return {
        "log2_" + k: round(math.log2(n), 12)
        for k, n in zip(_COUNTS, (samples, features, classes))
    }


def _ordered_stats(row):
    # Scale before subtracting to keep differences finite for opposite extremes.
    scale = max(map(abs, row)) or 1
    span = max(row) / scale - min(row) / scale
    if not span:
        return 0.0, 0.0
    changes = [abs(x / scale - y / scale) for x, y in zip(row, row[1:])]
    return math.fsum(changes) / span / len(changes), sum(
        bool(x) for x in changes
    ) / len(changes)


def _columns(features, labels, counts):
    # Bound column work by inspecting up to 32 evenly spaced coordinates.
    # Only the previous centered column is retained for adjacent correlation.
    width = len(features[0])
    size = min(32, width)
    previous = None
    constant = 0
    correlations, separation = [], []
    for i in range(size):
        j = i * (width - 1) // max(1, size - 1)
        column = [row[j] for row in features]
        if min(column) == max(column):
            constant += 1
            previous = None
            continue
        scale = max(map(abs, column))
        mean = math.fsum(x / scale for x in column) / len(column)
        centered = [x / scale - mean for x in column]
        norm = math.sqrt(math.fsum(x * x for x in centered))
        unit = [x / norm for x in centered]
        if previous is not None:
            correlations.append(abs(math.fsum(x * y for x, y in zip(unit, previous))))
        previous = unit
        # Correlation ratio squared, invariant to class identifiers and row order.
        groups = {k: [] for k in counts}
        for label, x in zip(labels, unit):
            groups[label].append(x)
        separation.append(
            math.fsum(math.fsum(v) ** 2 / len(v) for v in groups.values())
        )
    return {
        "constant_fraction": constant / size,
        "mean_abs_correlation": math.fsum(correlations) / max(1, len(correlations)),
        "class_separation": math.fsum(separation) / size,
    }


def build_task_profile(features, labels, *, source_hash, modality, baseline):
    """Use training rows only. Ordered rows are flattened pixels or a single
    clip's time series of frame measurements, never a sequence across samples.
    """
    _identity(source_hash, modality, baseline)
    _require(
        type(features) is list
        and type(labels) is list
        and 2 <= len(features) == len(labels) <= _MAX_ROWS
        and type(features[0]) is list
        and all(type(y) is int and y.bit_length() <= 53 for y in labels)
    )
    n, width = len(features), len(features[0])
    counts = Counter(labels)
    k = len(counts)
    logs = _shape(n, width, k)
    zeros = 0
    variations, changes = [], []
    for row in features:
        _require(
            type(row) is list
            and len(row) == width
            and all(
                (type(x) is float and math.isfinite(x))
                or (type(x) is int and x.bit_length() <= 53)
                for x in row
            )
        )
        zeros += row.count(0)
        if modality in _ORDERED:
            variation, change = _ordered_stats(row)
            variations.append(variation)
            changes.append(change)
    fractions = {
        "imbalance": (k * max(counts.values()) - n) / (n * (k - 1)),
        "sparsity": zeros / (n * width),
        "adjacent_variation": math.fsum(variations) / n,
        "change_fraction": math.fsum(changes) / n,
        **_columns(features, labels, counts),
    }
    body = {
        "protocol_kind": _KIND,
        "objective": _OBJECTIVE,
        "source_hash": source_hash,
        "modality": modality,
        "baseline": baseline,
        "samples": n,
        "features": width,
        "classes": k,
        **logs,
        **{name: min(1.0, round(value, 12)) for name, value in fractions.items()},
    }
    return {**body, "profile_hash": digest(body)}


def validate_task_profile(profile, *, source_hash):
    """Validate a closed versioned schema and return a detached summary."""
    _require(type(profile) is dict and profile.keys() == _FIELDS)
    _identity(source_hash, profile["modality"], profile["baseline"])
    _require(
        profile["source_hash"] == source_hash
        and profile["protocol_kind"] == _KIND
        and profile["objective"] == _OBJECTIVE
        and type(profile["profile_hash"]) is str
        and _HASH.fullmatch(profile["profile_hash"])
    )
    n, width, k = (profile[name] for name in _COUNTS)
    logs = _shape(n, width, k)
    for key in _WEIGHTS:
        value = profile[key]
        _require(
            type(value) in (float, int)
            and (
                value == logs[key]
                if key in logs
                else 0 <= value <= 1 and round(value, 12) == value
            )
        )
    majority = round(n * (1 + (k - 1) * profile["imbalance"]) / k)
    _require(
        majority * k >= n
        and majority <= n - k + 1
        and profile["imbalance"] == round((k * majority - n) / (n * (k - 1)), 12)
        and profile["adjacent_variation"] <= profile["change_fraction"]
        and (
            profile["modality"] in _ORDERED
            and width > 1
            or profile["change_fraction"] == 0
        )
        and (width > 1 or profile["mean_abs_correlation"] == 0)
    )
    body = dict(profile)
    _require(body.pop("profile_hash") == digest(body))
    return dict(profile)


def task_similarity(left, right):
    """Exponential of negative weighted Euclidean distance, ignoring source ID."""
    for profile in (left, right):
        _require(type(profile) is dict)
        validate_task_profile(profile, source_hash=profile.get("source_hash"))
    if any(left[key] != right[key] for key in ("modality", "baseline")):
        return 0.0
    distance = math.sqrt(
        math.fsum(
            ((left[key] - right[key]) * weight) ** 2 for key, weight in _WEIGHTS.items()
        )
    )
    return round(math.exp(-distance), 12)
