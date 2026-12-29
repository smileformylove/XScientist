from copy import deepcopy
import json
import pytest

from tests.test_research_image_representation import _program
from xscientist.research_git import ResearchGitError
from xscientist.research_vector_design import lock_vector_design
from xscientist.research_vector_hierarchy import (
    _cut,
    _forest,
    execute_vector_hierarchy,
    invent_vector_hierarchy,
    lock_vector_hierarchy,
)

np = pytest.importorskip("numpy")


def _spec():
    geometry = _program()
    layer = geometry["layers"][0]
    geometry["layers"].insert(0, dict(layer, width=8, height=8))
    return dict(geometry=geometry, allocation=dict(utility="gain", fraction=1))


def _fit(source, budget=512, **kw):
    plan = lock_vector_hierarchy(_spec())
    return execute_vector_hierarchy(
        **dict(
            dict(
                plan=plan,
                expected_design_hash=plan["design_hash"],
                source=source,
                draft=np.zeros_like(source),
                byte_budget=budget,
            ),
            **kw,
        )
    )


def test_coarse_paint_replaces_repetitions_and_detail_splits():
    image = np.full((8, 16, 3), 100, dtype=np.uint8)
    image[:4, 8:] = 200
    fit = _fit(image)
    assert fit["levels"] == [[8, 8, 0, 0], [4, 4, 0, 0]]
    assert fit["nested"] == 8
    assert fit["bytes"] == len(fit["paths"].encode("ascii"))
    assert fit["paths"].count("<path ") == 5
    assert fit["selected"][0]["level"] == 0
    assert all(row["x"] >= 8 and row["level"] == 1 for row in fit["selected"][1:])
    assert fit == _fit(image)
    assert fit["scientific_promotion_allowed"] is False


@pytest.mark.parametrize("budget", [0, 1, 38, 57, 60, 65, 70, 91, 121, 250, 500])
def test_plateau_and_budget(budget):
    image = np.ones((8, 32, 3), dtype=np.uint8)
    result = _fit(image, budget)
    assert result["bytes"] == sum(x["bytes"] for x in result["selected"]) <= budget
    if budget >= 70:
        assert result["selected"]
    covered = np.zeros(image.shape[:2], dtype=bool)
    for cell in result["selected"]:
        w, h, *_ = result["levels"][cell["level"]]
        x, y = cell["x"], cell["y"]
        rect = covered[y : y + h, x : x + w]
        assert rect.size and not rect.any()
        rect[:] = True


def test_skips_empty_ancestor_and_respects_alignment():
    levels = [(16, 16, 13, 0), (8, 8, 5, 0), (4, 4, 1, 0)]
    cells, parents = _forest(levels, {(2, 17, 0): 1, (2, 1, 0): 2, (0, 13, 0): 3})
    assert cells == [(0, 13, 0), (2, 1, 0), (2, 17, 0)]
    assert parents == [None, None, 0]


def test_cut_finds_different_resolution_under_tighter_budget():
    choices = [[(100, 10, "a")], [(60, 7, "b")], [(65, 7, "c")]]
    assert _cut(choices, [None, 0, 0], 14) == ["b", "c"]
    assert _cut(choices, [None, 0, 0], 10) == ["a"]


@pytest.mark.parametrize(
    "edit", [dict(width=9), dict(height=7), dict(dx=1), dict(dy=1)]
)
def test_misaligned_hierarchies_rejected(edit):
    s = _spec()
    s["geometry"]["layers"][0].update(edit)
    with pytest.raises(ResearchGitError):
        lock_vector_hierarchy(s)


def test_investigator_correction_and_pins():
    valid = _spec()
    invalid = deepcopy(valid)
    invalid["geometry"]["layers"].pop()
    proposals = [invalid, valid]

    def respond(system, req, fmt):
        assert "hierarchy" in system
        if req["attempt"] == 2:
            assert req["correction"]
        return json.dumps(
            dict(
                result=dict(
                    hypothesis="Compare alternate partitions", program=proposals.pop(0)
                )
            )
        )

    plan = invent_vector_hierarchy(
        brief="Compress.", failures={"loss": 12}, prior=[], respond=respond
    )
    assert len(plan["dispatches"]) == 2
    img = np.ones((8, 8, 3), dtype=np.uint8)
    _fit(img, plan=plan)
    with pytest.raises(ResearchGitError):
        _fit(img, plan=lock_vector_design(valid))
    plan["levels"][1][0] = 9
    with pytest.raises(ResearchGitError):
        _fit(img, plan=plan)


@pytest.mark.parametrize(
    "kw",
    [
        dict(budget=True),
        dict(budget=-1),
        dict(budget=1048577),
        dict(interest=np.zeros((1, 1))),
        dict(interest=np.full((8, 8), np.nan)),
        dict(expected_design_hash="changed"),
        dict(plan={}),
    ],
)
def test_rejects_invalid_request(kw):
    with pytest.raises(ResearchGitError):
        _fit(np.ones((8, 8, 3), dtype=np.uint8), **kw)
