"""Sequential development feedback is never a held-out evaluation."""

import json
from copy import deepcopy

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from tests.test_research_operation_search import _receipt, _wire
from xscientist.research_continual_search import (
    advance_continual_search,
    start_continual_search,
)
from xscientist.research_git import ResearchGitError
from xscientist.research_operation_program import validate_operation_program

CONTRACT = dict(
    inputs=["x"], outputs=["out"], arities=dict(abs=1, neg=1, square=1, sqrt=1)
)


def _program(op="abs", alias="a", repeat=1, stop=False):
    graph = json.loads(_wire(op, alias))["result"]["graph"]
    return dict(stages=[dict(graph=graph, repeat=repeat, stop_on_no_gain=stop)])


def _response(op, **kwargs):
    return json.dumps(
        dict(
            result=dict(
                hypothesis="Test edge retention after weak detections.",
                program=_program(op, **kwargs),
            )
        )
    )


def _start(**kwargs):
    seed = validate_operation_program(_program(), **CONTRACT)
    settings = dict(seeds=[seed], brief="Reduce edge loss", batches=2, **CONTRACT)
    return start_continual_search(**{**settings, **kwargs})


def _advance(s, *receipts, **kwargs):
    it = iter(receipts)
    args = dict(
        expected_state_hash=s["state_hash"],
        controls=dict.fromkeys(receipts[0], 10),
        respond=lambda *_: _response("neg"),
        evaluate=lambda _: next(it),
    )
    return advance_continual_search(s, **{**args, **kwargs})


def test_new_batch_replays_all_prior_programs_before_inventing(tmp_path):
    state = _start()
    original = deepcopy(state)
    # The new program loses a match and fails the adoption gate, but its
    # diagnosis still reaches the second batch and it can be retested.
    old = _receipt(tmp_path, 11) | _receipt(tmp_path, 10, source=6)
    new = _receipt(tmp_path, 8, candidate=3) | _receipt(
        tmp_path, 11, source=6, candidate=5
    )
    groups = dict.fromkeys(old, "coarse")
    first = _advance(state, old, new, groups=groups)
    assert state == original
    assert first["status"] == "completed" and first["spent"] == 2
    assert first["trace"][0]["previous_state_hash"] == state["state_hash"]
    assert first["trace"][0]["selected"] == state["catalog"][0]["program_hash"]
    assert first["trace"][0]["diagnosis"]["groups"]["coarse"]["lost"] == 1
    assert first["trace"][0]["diagnosis"]["groups"]["coarse"]["mean_downside"] == 1
    assert "incumbent_match_regression" in first["trace"][0]["diagnosis"]["reasons"]
    assert len(first["catalog"]) == 2
    roundtrip = json.loads(json.dumps(first))
    seen = []
    requests = []

    def evaluate(plan):
        op = plan["program"]["stages"][0]["graph"]["nodes"][0]["op"]
        seen.append(op)
        plan.clear()
        score, candidate = {"abs": (8, 2), "neg": (11, 4), "square": (12, 5)}[op]
        return _receipt(tmp_path, score, candidate=candidate, source=20)

    replies = iter([_response("abs", alias="renamed"), _response("square")])

    def respond(system, request, fmt):
        assert seen == ["abs", "neg"]
        assert request["round"] == 2
        assert request["recent"][0]["diagnosis"]["lost"] == 1
        assert request["remeasured"][0]["diagnosis"]["regressions_vs_baseline"] == 1
        assert request["incumbent"] == first["catalog"][-1]
        requests.append(deepcopy(request))
        request.clear()
        return next(replies)

    controls = _receipt(tmp_path, 10, source=20)
    result = _advance(
        roundtrip,
        controls,
        evaluate=evaluate,
        respond=respond,
        groups=dict.fromkeys(controls, "singleton"),
    )
    assert roundtrip == first
    assert "duplicate" in requests[1]["correction"]
    assert seen == ["abs", "neg", "square"]
    assert result["completed"] == 2 and result["spent"] == 5
    assert result["catalog"][:2] == first["catalog"]
    last = result["trace"][-1]
    assert last["parent"] == first["catalog"][-1]["program_hash"]
    assert last["selected"] == result["catalog"][-1]["program_hash"]
    assert last["previous_state_hash"] == first["state_hash"]
    assert list(last["measurement_hashes"]) == [
        p["program_hash"] for p in result["catalog"]
    ]
    assert result["scientific_promotion_allowed"] is False
    public = json.dumps(requests)
    assert not any(
        v in public
        for v in [*controls, *old, "private", "coffee cup", "singleton", str(tmp_path)]
    )
    with pytest.raises(ResearchGitError, match="out of batches"):
        _advance(result, old)
    assert result.pop("state_hash") == digest(result)


def test_rejects_reused_sources_or_bad_pin_before_any_callback(tmp_path):
    r = _receipt(tmp_path, 10)
    state = _advance(_start(), r, _receipt(tmp_path, 11, candidate=4))
    never = lambda _: pytest.fail("called evaluator")
    extra = r | _receipt(tmp_path, 12, source=20)
    with pytest.raises(ResearchGitError, match="source reused"):
        _advance(state, extra, evaluate=never)
    bad = deepcopy(state)
    bad["settings"]["program_steps"] += 1
    with pytest.raises(ResearchGitError, match="hash mismatch"):
        _advance(bad, extra, evaluate=never)
    with pytest.raises(ResearchGitError):
        _advance(state, extra, evaluate=never, expected_state_hash=digest("another"))
    for groups in (
        {},
        dict.fromkeys(r, next(iter(r))),
        dict.fromkeys(r, "not public!"),
    ):
        with pytest.raises(ResearchGitError):
            _advance(_start(), r, evaluate=never, groups=groups)


def test_failed_measurements_do_not_expand_catalog(tmp_path):
    r = _receipt(tmp_path, 10)
    for changed in [
        _receipt(tmp_path, 12),  # same bytes, changed score
        _receipt(tmp_path, 12, candidate=4, baseline=6),
        _receipt(tmp_path, 12, candidate=4, source=6),
        _receipt(tmp_path, 12, candidate=4, threshold=0.3),
        {},
    ]:
        failed = _advance(_start(), r, changed)
        assert failed["status"] == "invalid_measurement"
        assert failed["spent"] == 2 and failed["completed"] == 0
        assert len(failed["catalog"]) == 1
        with pytest.raises(ResearchGitError, match="stopped"):
            _advance(failed, r)
    first = _advance(_start(), r, _receipt(tmp_path, 12, candidate=4))

    def never(*_):
        pytest.fail("do not send mismatched evidence")

    changed = _advance(
        first, _receipt(tmp_path, 11, source=5, threshold=0.3), respond=never
    )
    assert changed["status"] == "invalid_measurement" and changed["spent"] == 3


def test_distinct_execution_schedule_and_preflight(tmp_path):
    seed = validate_operation_program(_program(repeat=2), **CONTRACT)
    split = dict(stages=_program()["stages"] * 2)
    duplicate = validate_operation_program(split, **CONTRACT)
    with pytest.raises(ResearchGitError, match="duplicate seed"):
        _start(seeds=[seed, duplicate])
    with pytest.raises(ResearchGitError, match="contract"):
        _start(seeds=[seed], max_nodes=16)
    for opts in [
        dict(preflight=1),
        dict(batches=0),
        dict(seeds=[]),
        dict(attempts=True),
    ]:
        with pytest.raises(ResearchGitError):
            _start(**opts)
    r = _receipt(tmp_path, 11)
    with pytest.raises(ResearchGitError, match="callbacks"):
        _advance(_start(preflight=True), r)
    rejected = _advance(
        _start(attempts=2), r, respond=lambda *_: _response("abs", stop=True)
    )
    assert rejected["spent"] == 1 and rejected["status"] == "invalid_proposal"
    assert len(rejected["trace"][0]["dispatches"]) == 2
    approvals = iter([False, True])
    valid = _advance(
        _start(preflight=True, direction="minimize"),
        r,
        _receipt(tmp_path, 9, candidate=5),
        feasible=lambda _: next(approvals),
    )
    assert valid["trace"][0]["diagnosis"]["mean_gain_vs_baseline"] == 1
    assert valid["trace"][0]["selected"] == valid["catalog"][-1]["program_hash"]


@pytest.mark.parametrize(
    "cb,status", [("evaluate", "evaluation_failed"), ("respond", "proposal_failed")]
)
def test_callback_failure_is_terminal_and_private(tmp_path, cb, status):
    def error(*_):
        raise ValueError("private host data")

    s = _advance(_start(), _receipt(tmp_path, 10), **{cb: error})
    assert s["status"] == status and s["spent"] == 1
    assert "private host data" not in json.dumps(s)
