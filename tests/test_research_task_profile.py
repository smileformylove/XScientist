"""Source-bound training descriptors and deterministic similarity."""

import json
import math

import pytest

from ai_scientist.protocol.canonical_json import (
    canonical_content_hash as digest,
    canonical_json,
)
from xscientist.research_git import ResearchGitError
from xscientist.research_task_profile import (
    build_task_profile,
    task_similarity,
    validate_task_profile,
)

SOURCE = digest("a")
OPTIONS = dict(source_hash=SOURCE, modality="tabular", baseline="linear-v1")
X = [[0, 0, 7], [0, 0, 7], [0, 0, 7], [1, 2, 7]]
Y = [-3, -3, -3, 9]


def _build(**options):
    return build_task_profile(X, Y, **{**OPTIONS, **options})


def test_canonical_training_summary():
    result = _build()
    other = build_task_profile(X[::-1], [10, 20, 20, 20], **OPTIONS)
    assert result == other
    saved = json.loads(canonical_json(result))
    assert validate_task_profile(saved, source_hash=SOURCE) == result
    assert result["objective"] == "classification_accuracy"
    assert result["imbalance"] == result["sparsity"] == 0.5
    assert result["log2_samples"] == 2
    assert result["constant_fraction"] == pytest.approx(1 / 3)
    assert result["class_separation"] == pytest.approx(2 / 3)
    assert result["mean_abs_correlation"] == 1
    assert all(type(value) in (str, int, float) for value in result.values())
    assert result["profile_hash"] == digest(
        {k: v for k, v in result.items() if k != "profile_hash"}
    )
    with pytest.raises(ResearchGitError):
        validate_task_profile(result, source_hash=digest("b"))
    with pytest.raises(ResearchGitError):
        task_similarity(result, {**result, "sparsity": 0.0})


def test_similarity_depends_on_descriptors_and_compatibility():
    first, second = _build(), _build(source_hash=digest("b"))
    assert first["profile_hash"] != second["profile_hash"]
    assert task_similarity(first, second) == 1
    assert task_similarity(first, _build(modality="text")) == 0
    assert task_similarity(first, _build(baseline="linear-v2")) == 0
    near = build_task_profile(X * 2, Y * 2, **OPTIONS)
    far = build_task_profile(X * 16, Y * 16, **OPTIONS)
    assert 0 < task_similarity(first, far) < 0.65 < task_similarity(first, near) < 1
    assert task_similarity(first, near) == task_similarity(near, first)


@pytest.mark.parametrize("modality", ["image", "video", "signal"])
def test_variation_within_each_sample(modality):
    opts = {**OPTIONS, "modality": modality}
    a = build_task_profile([[0, 0, 1, 1]] * 4, Y, **opts)
    b = build_task_profile([[0, 1, 0, 1]] * 4, Y, **opts)
    assert a["sparsity"] == b["sparsity"]
    assert a["adjacent_variation"] == pytest.approx(1 / 3)
    assert b["change_fraction"] == b["adjacent_variation"] == 1
    assert task_similarity(a, b) < 1
    assert _build(modality=modality) == build_task_profile(X[::-1], Y[::-1], **opts)


@pytest.mark.parametrize("x", [0, 1e308, 5e-324])
def test_finite_extremes_and_constant_columns(x):
    profile = build_task_profile(
        [[x, -x], [-x, x]], [0, 1], **{**OPTIONS, "modality": "image"}
    )
    assert task_similarity(profile, profile) == 1


@pytest.mark.parametrize(
    "features,labels",
    [
        ([], []),
        ([[], []], [1, 2]),
        (X, Y[:-1]),
        (X, [1] * 4),
        (X, [1, 1, 1, True]),
        (X, [1, 1, 1, 2.0]),
        ([[0], [1, 2]], [1, 2]),
        ([[1], [True]], [1, 2]),
        ([[1], [math.nan]], [1, 2]),
        ([[1], [math.inf]], [1, 2]),
        ([[1], [10**500]], [1, 2]),
        ([[0] * 65537] * 2, [1, 2]),
        ([[0] * 1024] * 16000, [1, 2] * 8000),
    ],
)
def test_reject_invalid_matrix_or_labels(features, labels):
    with pytest.raises(ResearchGitError):
        build_task_profile(features, labels, **OPTIONS)


@pytest.mark.parametrize(
    "override",
    [
        {"protocol_kind": "future"},
        {"objective": "auc"},
        {"modality": "unknown"},
        {"baseline": "not a versioned ID"},
        {"raw": [0]},
        {"classes": True},
        {"features": 0},
        {"log2_samples": 0},
        {"imbalance": 0.75},
        {"sparsity": 1.1},
        {"constant_fraction": False},
        {"change_fraction": 1},
    ],
)
def test_resigning_cannot_bypass_schema(override):
    body = {**_build(), **override}
    del body["profile_hash"]
    with pytest.raises(ResearchGitError):
        validate_task_profile(
            {**body, "profile_hash": digest(body)}, source_hash=SOURCE
        )
