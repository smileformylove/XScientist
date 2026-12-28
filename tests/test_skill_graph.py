"""Version-pinned prerequisite closures fit or are declined as a whole."""

from itertools import permutations

import pytest

from tests.test_skill_retrieval import _compose, _names, _skill
from xscientist.research_git import ResearchGitError
from xscientist.skill_graph import parse_requirements


def _chain():
    rows = [
        _skill(name, markdown=name) for name in ("origin", "normalize", "calibrate")
    ]
    first, middle, last = [row["version_ref"] for row in rows]
    return rows, {last: [middle], middle: [first]}


def test_transitive_prerequisites_rank_once_even_without_a_direct_match():
    rows, edges = _chain()
    result = _compose(*rows, requires=edges)
    assert result["requires"] == edges
    assert _names(result) == ["origin", "normalize", "calibrate"]
    assert [row["reasons"] for row in result["matches"][:-1]] == [
        ["prerequisite"],
        ["prerequisite"],
    ]
    for permutation in permutations(rows):
        assert _compose(*permutation, requires=edges) == result
    assert _compose(*rows, requires=edges, limit=2)["skills"] == []
    assert (
        _compose(*rows, requires=edges, budget_tokens=result["estimated_tokens"] - 1)[
            "skills"
        ]
        == []
    )
    assert not _compose(*rows, requires=edges, task="write poetry")["skills"]


def test_shared_prerequisite_and_duplicate_steps():
    rows, _ = _chain()
    rows[1] = _skill("calibration-review", markdown="independently review")
    a, b, c = [item["version_ref"] for item in rows]
    result = _compose(*rows, requires=parse_requirements([f"{b}={a}", f"{c}={a}"]))
    assert len(result["skills"]) == 3
    assert _names(result)[0] == "origin"
    assert result["requires"] == {b: [a], c: [a]}
    same = _skill("calibrate", markdown="origin")
    assert not _compose(rows[0], same, requires={c: [a]})["skills"]


def test_invalid_prerequisite_never_silently_downgrades_a_plan():
    rows, edges = _chain()
    a, b, c = [item["version_ref"] for item in rows]
    for invalid in (
        {a: [b], b: [a]},
        {a: [a]},
        {c: [a, a]},
        {b: []},
        {b: a},
        {c: ["rso-" + "a" * 16]},
        [b],
    ):
        with pytest.raises(ResearchGitError):
            _compose(*rows, requires=invalid)
    for change in (
        {"domain": "other"},
        {"selected": False},
        {"pending_runs": ["pending"]},
        {"status": "retired"},
        {"markdown": "forged"},
    ):
        with pytest.raises(ResearchGitError):
            _compose({**rows[0], **change}, *rows[1:], requires=edges)
    with pytest.raises(ResearchGitError):
        parse_requirements(["no-edge"])
