"""One portable research proposal binds geometry and its deletion policy."""

from copy import deepcopy
import json
import pytest

from tests.test_research_image_representation import _program
from xscientist.research_vector_design import invent_vector_design, lock_vector_design
from xscientist.research_git import ResearchGitError


def proposal(k=0):
    g = _program()
    g["layers"][0]["width"] += k
    return dict(
        geometry=g, allocation=dict(utility=f"gain*(focus+{1+k})", fraction=0.97)
    )


def test_proposal_diagnoses_duplicate_and_binds_both_programs():
    old = proposal()
    fresh = proposal(1)
    answers = [old, dict(fresh, allocation=old["allocation"]), fresh]
    corrections = []

    def respond(system, req, fmt):
        assert req["prior"] == [old] and req["failures"] == {"missed": 2}
        assert fmt["json_schema"]["strict"] and req["round"] == 2
        corrections.append(req["correction"])
        req["prior"].clear()
        req["failures"].clear()
        return json.dumps(
            dict(
                result=dict(hypothesis="Spend on thin strokes.", program=answers.pop(0))
            )
        )

    p = invent_vector_design(
        brief="Save bytes", prior=[old], failures={"missed": 2}, respond=respond
    )
    assert p["design_hash"] == lock_vector_design(fresh)["design_hash"]
    assert p["design_hash"] != lock_vector_design(old)["design_hash"]
    assert corrections[0] is None
    assert "geometry" in corrections[1] and "allocation" in corrections[2]
    assert len(set(p["dispatches"])) == 3
    assert not p["scientific_promotion_allowed"]
    copy = deepcopy(fresh)
    copy["allocation"]["fraction"] = 0.88
    assert p["design_hash"] != lock_vector_design(copy)["design_hash"]


@pytest.mark.parametrize(
    "kw",
    [
        dict(failures={}),
        dict(prior=[{}]),
        dict(attempts=True),
        dict(failures={"x": float("nan")}),
        dict(brief=" "),
    ],
)
def test_bad_request_fails_before_dispatch(kw):
    ctx = dict(
        brief="fit", failures={"miss": 3}, prior=[], respond=lambda *args: pytest.fail()
    )
    with pytest.raises(ResearchGitError):
        invent_vector_design(**dict(ctx, **kw))


def test_both_grammars_must_pass():
    q = proposal()
    q["allocation"]["utility"] = "open('foo')"
    with pytest.raises(ResearchGitError):
        lock_vector_design(q)
    with pytest.raises(ResearchGitError, match="exhausted"):
        invent_vector_design(
            brief="fit",
            failures={"miss": 3},
            prior=[],
            respond=lambda *args: "{}",
            attempts=1,
        )
