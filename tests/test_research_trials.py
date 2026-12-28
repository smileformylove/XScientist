"""A resampled pair can inform the next task but cannot promote a claim."""

from copy import deepcopy
import pytest
from ai_scientist.protocol.canonical_json import canonical_content_hash as digest

from xscientist.research_git import ResearchGitError
from xscientist.research_trials import (
    run_method_trial,
    propose_research_method,
    _metrics,
)
from tests.test_research_workflow import _repo

OPTIONS = dict(
    methods=["scaled", "tree"], domain="features-v1", source_hash=digest("a")
)


def _evaluate(method):
    return dict(
        method=method,
        source_hash=OPTIONS["source_hash"],
        primary=[[digest(i), i < 3, i < 1] for i in range(4)],
        replication=[[digest(i + 4), i < 2, i < 3] for i in range(4)],
    )


def test_study_trial_from_real_ledger_to_next_decision(tmp_path):
    repo = _repo(tmp_path)
    opts = dict(repo=repo.path, **OPTIONS)
    p = propose_research_method(**opts)
    assert p["reason"] == "cold_start"
    run = run_method_trial(
        **opts, quality=1, evaluate=_evaluate, decision_hash=p["decision_hash"]
    )
    assert run["review"]["status"] == "completed"
    assert run["review"]["comparison"]["difference"] == 50
    assert run["gain"] == 0.5 and run["replication_gain"] == -0.25
    assert run["scientific_promotion_allowed"] is False
    assert propose_research_method(**opts) == p
    other = propose_research_method(**{**opts, "source_hash": digest("b")})
    assert other["selected"] == "tree" and other["reason"] == "explore"
    assert other["rows"][1]["evidence_ids"] == [run["evidence_id"]]
    with pytest.raises(ResearchGitError, match="already"):
        run_method_trial(**opts, quality=1, evaluate=lambda _: pytest.fail())
    with pytest.raises(ResearchGitError, match="stale"):
        run_method_trial(
            **opts,
            quality=1,
            decision_hash=other["decision_hash"],
            evaluate=lambda _: pytest.fail(),
        )


@pytest.mark.parametrize(
    "case", ["overlap", "dup", "empty", "number", "method", "source", "identifier"]
)
def test_paired_rows_must_be_disjoint_and_bound(case):
    d = _evaluate("scaled")
    bad = deepcopy(d)
    if case == "overlap":
        bad["replication"][1] = bad["primary"][2]
    if case == "dup":
        bad["primary"][0] = bad["primary"][2]
    if case == "empty":
        bad["primary"] = []
    if case == "number":
        bad["primary"][0][1] = 1
    if case == "method":
        bad["method"] = "other"
    if case == "source":
        bad["source_hash"] = digest("b")
    if case == "identifier":
        bad["primary"][0][0] = "raw-id"
    with pytest.raises(ResearchGitError):
        _metrics({**OPTIONS, "selected": "scaled"}, bad, 1)


def test_do_not_checkpoint_concurrent_changes(tmp_path):
    repo = _repo(tmp_path)

    def change(method):
        repo.record("evidence", {"summary": "External work"}, state="completed")
        return _evaluate(method)

    old = repo.status()["head"]
    with pytest.raises(ResearchGitError, match="clean research"):
        run_method_trial(repo.path, **OPTIONS, quality=1, evaluate=change)
    assert repo.status()["head"] == old
