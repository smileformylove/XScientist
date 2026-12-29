"""Occlusion, standalone edits, typed inputs and the path allocation boundary."""

import json

import pytest

from xscientist.research_git import ResearchGitError
from xscientist.research_vector_allocation import execute_allocation, lock_allocation
from xscientist.research_vector_measurement import measure_vector_paths

np = pytest.importorskip("numpy")
BLACK = [0, 0, 0]


def path(rgb, loc=(0,), opacity=(1.0,)):
    return dict(
        rgb=rgb,
        indices=np.array(loc, dtype=int),
        opacity=np.array(opacity),
        bytes=18,
    )


def render(paths):
    canvas = np.zeros((3, 3), dtype=float)
    for p in paths:
        i = p["indices"]
        canvas[i] += p["opacity"][:, None] * (p["rgb"] - canvas[i])
    return canvas.reshape(1, 3, 3)


def inputs():
    paths = [
        path([0, 120, 80], [0, 1], [0.5, 1]),
        path([80, 60, 0], [0, 2], [0.5, 1]),
        path([0, 0, 100], [1, 2], [1, 1]),
    ]
    return dict(
        paths=paths,
        draft=render(paths).astype(np.uint8),
        source=np.array([[[48, 60, 20], [200, 0, 0], [0, 0, 100]]], dtype=np.uint8),
        background=BLACK,
    )


def test_matches_brute_force_removal_and_independent_addition():
    args = inputs()
    paths = args["paths"]
    additions = [path([0, 0, 0]), path([48, 60, 20])]
    groups = measure_vector_paths(
        **args,
        details=additions,
        interest=np.array([[1, 0, 1]]),
        edges=np.array([[0.5, 0, 1]]),
    )

    def loss(ps):
        return np.square(args["source"] - render(ps)).sum()

    assert len(groups) == 5
    for i in range(len(paths)):
        assert groups[i][0]["gain"] == loss(paths[:i] + paths[i + 1 :]) - loss(paths)
    for i, paint in enumerate(additions, len(paths)):
        assert groups[i][0]["gain"] == loss(paths) - loss(paths + [paint])
        assert groups[i][0]["detail"] == 1
    assert groups[0][0]["area"] == 1.5
    assert groups[0][0]["hidden"] == pytest.approx(1 - 0.25 / 1.5)
    assert groups[0][0]["focus"] == 0.5
    assert groups[0][0]["edge"] == 0.25
    assert groups[-2][0]["gain"] < 0 < groups[-1][0]["gain"]


def test_wholly_hidden_and_empty_paths_free_up_budget():
    args = inputs()
    args["paths"] = [path([48, 60, 20]), path(BLACK), path(BLACK, [], [])]
    args["draft"].fill(0)
    groups = measure_vector_paths(**args, details=[path([48, 60, 20])])
    assert groups[0][0]["hidden"] == 1
    assert groups[1][0]["gain"] < 0  # Dropping black alone reveals a better color.
    assert groups[0][0]["gain"] == groups[2][0]["gain"] == 0
    plan = lock_allocation(dict(utility="gain", fraction=1))
    selection = execute_allocation(
        plan,
        groups=json.loads(json.dumps(groups, allow_nan=False)),
        byte_budget=18,
        expected_allocation_hash=plan["allocation_hash"],
    )
    assert selection["selected"] == [-1, -1, -1, 0]


@pytest.mark.parametrize(
    "edit",
    [
        dict(opacity=np.array([np.nan])),
        dict(opacity=np.array([0])),
        dict(opacity=np.array([1.1])),
        dict(opacity=np.array([1, 1])),
        dict(indices=np.array([-1])),
        dict(indices=np.array([3])),
        dict(indices=np.array([0.0])),
        dict(indices=np.array([1, 1]), opacity=np.ones(2)),
        dict(indices=np.array([2, 0], dtype=np.uint8), opacity=np.ones(2)),
        dict(rgb=[0, 1, 256]),
        dict(rgb=[0, False, 0]),
        dict(bytes=True),
        dict(unsupported=0),
    ],
)
def test_rejects_corrupt_layers(edit):
    with pytest.raises(ResearchGitError):
        measure_vector_paths(**inputs(), details=[dict(path(BLACK), **edit)])


@pytest.mark.parametrize(
    "edit",
    [
        dict(source=np.zeros((1, 3, 3))),
        dict(background=[0]),
        dict(draft=np.zeros((3, 1, 3), dtype=np.uint8)),
        dict(edges=np.ones((1, 2))),
        dict(interest=np.full((1, 3), np.nan)),
        dict(interest=np.full((1, 3), 1.5)),
        dict(paths=[path(BLACK)] * 8193),
    ],
)
def test_rejects_invalid_host_inputs(edit):
    with pytest.raises(ResearchGitError):
        measure_vector_paths(**dict(inputs(), **edit))
