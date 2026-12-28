"""Checked sequential experiments over disjoint source identities."""

import pytest
from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from tests.test_research_workflow import _repo
from xscientist.research_campaign import run_research_campaign
from xscientist.research_git import ResearchGitError
from xscientist.research_task_profile import build_task_profile
from xscientist.research_trials import propose_research_method


def _profile(i, baseline="raw"):
    return build_task_profile(
        [[0], [1]], [0, 1], source_hash=digest(i), baseline=baseline, modality="image"
    )


def _measure(source, method, win=True):
    return {
        "method": method,
        "source_hash": source,
        "primary": [[digest([source, 0]), win, not win]],
        "replication": [[digest([source, 1]), win, not win]],
    }


def _run(path, **options):
    kwargs = dict(
        methods=["scale"],
        domain="image-v1",
        budget=2,
        quality=1,
        profiles=[_profile(i) for i in (1, 2, 3)],
        evaluate=_measure,
    )
    return run_research_campaign(path, **{**kwargs, **options})


def test_campaign_freezes_schedule_replans_and_stops_at_budget(tmp_path):
    repo = _repo(tmp_path)
    profiles = [_profile(i) for i in (3, 1, 2)]
    methods = ["scale", "tree"]
    calls = []

    def evaluate(source, method):
        calls.append((source, method))
        # The host cannot change future tasks or the catalog during a trial.
        profiles[-1].clear()
        profiles.reverse()
        methods.clear()
        return _measure(source, method)

    result = _run(repo.path, profiles=profiles, methods=methods, evaluate=evaluate)
    assert calls == [(digest(3), "scale"), (digest(1), "tree")]
    assert result["status"] == "budget_exhausted"
    assert result["summary"] == {"planned": 3, "completed": 2, "unrun": 1}
    assert result["spent"] == 2 and result["remaining"] == 0
    assert result["methods"] == ["scale", "tree"]
    assert [r["source_hash"] for r in result["schedule"]] == [
        digest(i) for i in (3, 1, 2)
    ]
    first, second = result["trace"]
    assert first["retrieved_evidence_ids"] == []
    assert second["retrieved_evidence_ids"] == [first["evidence_id"]]
    assert [row["remaining"] for row in result["trace"]] == [1, 0]
    assert all(
        row["action"] == "explore" and row["cost"] == 1 for row in result["trace"]
    )
    assert result["campaign_hash"] == digest(
        {k: v for k, v in result.items() if k != "campaign_hash"}
    )
    assert not result["scientific_promotion_allowed"]


def test_campaign_waits_for_review_after_repeated_harm(tmp_path):
    repo = _repo(tmp_path)
    result = _run(repo.path, budget=4, evaluate=lambda s, m: _measure(s, m, False))
    assert result["status"] == "waiting" and result["needs_review"]
    assert result["spent"] == 2 and result["remaining"] == 2
    assert [row["action"] for row in result["trace"]] == ["explore", "replicate"]
    assert result["blocked"]["source_hash"] == digest(3)
    assert result["blocked"]["reason"] == "all_demoted"
    assert len(repo.objects(kind="observation")) == 2


def test_failure_does_not_advance_or_conceal_committed_trial(tmp_path):
    repo = _repo(tmp_path)

    def fail_second(source, method):
        if source == digest(2):
            raise ValueError("failed evaluator")
        return _measure(source, method)

    with pytest.raises(ValueError, match="failed evaluator"):
        _run(repo.path, budget=3, evaluate=fail_second)
    assert len(repo.objects(kind="observation")) == 1
    plan = propose_research_method(
        repo.path,
        methods=["scale"],
        domain="image-v1",
        source_hash=digest(3),
        profile=_profile(3),
    )
    assert [r["source_hash"] for r in plan["retrieved"]] == [digest(1)]


@pytest.mark.parametrize(
    "options",
    [
        {"profiles": [_profile(1), _profile(1)]},
        {"profiles": [_profile(1), dict(_profile(2), baseline="changed")]},
        {"profiles": [_profile(1), _profile(2, baseline="scale")]},
        {"profiles": [_profile(1), None]},
        {"profiles": []},
        {"quality": False},
        {"evaluate": None},
        {"memory": None},
        {"budget": True},
        {"budget": -1},
        {"methods": ["scale", "scale"]},
    ],
)
def test_preflight_rejects_bad_inputs_even_beyond_budget(
    tmp_path, monkeypatch, options
):
    monkeypatch.setattr(
        "xscientist.research_campaign.propose_research_method",
        lambda *args, **kwargs: pytest.fail("planned before validation"),
    )
    with pytest.raises(ResearchGitError):
        _run(tmp_path, **{"budget": 1, **options})


def test_zero_budget_has_no_side_effects(tmp_path):
    repo = _repo(tmp_path)
    before = repo.status()["head"]
    result = _run(repo.path, budget=0, evaluate=lambda *_: pytest.fail("no budget"))
    assert result["status"] == "budget_exhausted"
    assert not result["trace"] and result["spent"] == result["remaining"] == 0
    assert repo.status()["head"] == before


def test_stale_pinned_decision_cannot_invoke_evaluator(tmp_path, monkeypatch):
    repo = _repo(tmp_path)

    def stale(*args, **kwargs):
        return dict(
            propose_research_method(*args, **kwargs), decision_hash=digest("stale")
        )

    monkeypatch.setattr("xscientist.research_campaign.propose_research_method", stale)
    with pytest.raises(ResearchGitError, match="stale"):
        _run(repo.path, evaluate=lambda *_: pytest.fail("stale"))
    assert not repo.objects(kind="observation")
