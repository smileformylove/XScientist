"""Closed-loop training, decision pins, and deployment controls."""

import pytest
from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from tests.test_research_trials import OPTIONS, _evaluate, _repo
from xscientist.research_git import ResearchGitError
from xscientist.research_task_profile import build_task_profile
from xscientist.research_trials import propose_research_method, run_method_trial


def _opts(source, modality="image"):
    profile = build_task_profile(
        [[1, 2], [2, 4]],
        [1, 2],
        source_hash=source,
        modality=modality,
        baseline="standard",
    )
    return {**OPTIONS, "source_hash": source, "profile": profile}


def test_retrieval_after_learning_and_independent_deployment(tmp_path):
    repo = _repo(tmp_path).path
    opts = _opts(OPTIONS["source_hash"])
    plan = propose_research_method(repo, **opts)
    assert plan["action"] == "explore"
    with pytest.raises(ResearchGitError, match="stale"):
        run_method_trial(
            repo,
            **opts,
            budget=2,
            quality=1,
            evaluate=lambda _: pytest.fail(),
            decision_hash=plan["decision_hash"],
        )
    result = run_method_trial(
        repo, **opts, quality=1, evaluate=_evaluate, decision_hash=plan["decision_hash"]
    )
    assert result["decision"] == plan
    assert propose_research_method(repo, **opts) == plan
    other = _opts(digest("b"))
    second = propose_research_method(repo, **other)
    assert second["selected"] == "tree"
    assert second["retrieved"][0]["evidence_id"] == result["evidence_id"]
    assert second["retrieved"][0]["profile_hash"] == opts["profile"]["profile_hash"]
    assert (
        propose_research_method(repo, **other, phase="deploy")["selected"] == "standard"
    )
    video = _opts(digest("c"), "video")
    assert not propose_research_method(repo, **video)["retrieved"]
    assert propose_research_method(repo, **video, memory="global")["retrieved"]
    assert not propose_research_method(repo, **other, memory="none")["retrieved"]


def test_zero_budget_and_invalid_options_do_not_run(tmp_path):
    repo = _repo(tmp_path).path
    opts = _opts(OPTIONS["source_hash"])
    with pytest.raises(ResearchGitError, match="budget"):
        run_method_trial(
            repo, **opts, budget=0, quality=1, evaluate=lambda _: pytest.fail()
        )
    with pytest.raises(ResearchGitError, match="profile"):
        propose_research_method(repo, **OPTIONS, phase="learn")
    with pytest.raises(ResearchGitError, match="comparable"):
        propose_research_method(repo, **opts, include_other_domains=True)
