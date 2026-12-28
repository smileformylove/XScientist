"""Apply bounded research signals after relevance and outside worker prompts."""

import json
import shutil

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from tests.test_research_workflow import _delegate, _repo
from tests.test_skill_retrieval import _skill
from tests.test_skill_retirement import _review, _select
from xscientist.research_cli import main
from xscientist.research_git import ResearchGitError
from xscientist.research_run import ResearchRunLedger
from xscientist.research_workflow import _composition_controls, run_research_workflow
from xscientist.skill_library import SkillLibrary
from xscientist.skill_retrieval import _compose, compose_skills


def test_outcomes_break_ties_only_for_matching_skills():
    a, b = _skill("calibration-a"), _skill("calibration-b", "execute")
    unrelated = _skill("draw-charts", "video.inspect")
    candidates = [a, b, unrelated]
    options = {"domain": "measurement", "task": "calibration", "limit": 1}
    old = compose_skills(candidates, **options)
    assert old["skills"][0]["skill_id"] == "calibration-a"
    versions = {
        row["version_ref"]: {
            "ranking_health": row["health"],
            "signal_hash": digest(row["version_ref"]),
            "evolution": {"score_delta": adjustment, "action": "monitor"},
        }
        for row, adjustment in zip(candidates, (-2, 2, 6))
    }
    selected = _compose(
        candidates,
        **options,
        role="inspector",
        budget_tokens=1536,
        requires=None,
        skill_vectors=None,
        query_vector=None,
        reports=versions,
    )
    assert selected["skills"][0]["skill_id"] == "calibration-b"
    assert selected["matches"][0]["outcome_delta"] == 2
    assert "signal_hash" not in selected["skills"][0]
    assert (
        _compose(
            [unrelated],
            **options,
            role="inspector",
            budget_tokens=1536,
            requires=None,
            skill_vectors=None,
            query_vector=None,
            reports=versions,
        )["skills"]
        == []
    )
    assert compose_skills([{**a, "outcome_delta": 1000}, b], **options) == old


def test_omission_preserves_ranking_controls_and_rejects_mixed_inputs():
    def member(ref):
        return {"version_ref": ref}

    pair = {
        "skills": [member("a"), member("b")],
        "matches": [member("a"), member("b")],
        "outcome_hash": digest("rank"),
        "dependency_hash": digest("deps"),
    }
    roles = {"inspector": pair, "repair_planner": dict(pair)}
    binding, active = _composition_controls(roles, {}, "fixed", "a")
    assert binding["outcome_hash"] == digest("rank")
    for role in roles:
        assert active[role]["outcome_hash"] == digest("rank")
        assert active[role]["matches"] == [member("b")]
    roles["inspector"]["outcome_hash"] = digest("another")
    with pytest.raises(ResearchGitError, match="same outcome"):
        _composition_controls(roles, {}, "fixed", "a")


@pytest.mark.skipif(shutil.which("git") is None, reason="Git is required")
def test_real_deficits_reweight_future_use_without_disclosing_private_targets(
    tmp_path, capsys
):
    repo = _repo(tmp_path)
    old_targets = [
        repo.record("claim", {"statement": f"Private pending result {i}."}).object_id
        for i in range(2)
    ]
    new = repo.record("evidence", {"summary": "Fresh calibration evidence."}).object_id
    repo.commit(stage="review", subject="Save the three targets")
    library = SkillLibrary(repo)
    ref = _select(library)
    for i, target in enumerate(old_targets):
        _review(repo, ref, f"prior-{i}", target, f"Review case {i}", invalid=False)
    case = dict(task="calibrate", domain="measurement")
    initial = library.retrieve(**case)
    ranked = library.retrieve(**case, rank_by_outcomes=True)
    match = ranked["matches"][0]
    assert match["score"] == initial["matches"][0]["score"] - 2
    assert match["outcome_action"] == "review_revision"
    assert match["outcome_delta"] == -2 and "research_outcomes" in match["reasons"]
    assert ranked["skills"] == initial["skills"]
    capsys.readouterr()
    assert (
        main(
            [
                "skill",
                "retrieve",
                "--domain",
                "measurement",
                "--task",
                "calibrate",
                "--rank-by-outcomes",
                "--repo",
                str(repo.path),
                "--json",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out) == ranked

    def run(run_id, target):
        routes = iter(
            [
                _delegate("inspector", target),
                _delegate("judge", target),
                {"action": "stop", "reason": "Reviewed."},
            ]
        )

        def respond(role, prompt, request):
            if role == "coordinator":
                return next(routes)
            if role == "inspector":
                assert request["skills"] == ranked["skills"]
                assert "outcome_delta" not in json.dumps(request)
                assert "signal_hash" not in json.dumps(request)
                return {
                    "summary": "Checked.",
                    "observations": [{"statement": "Checked.", "source_ids": [target]}],
                    "gaps": [],
                }
            return {
                "summary": "Reviewed.",
                "verdict": "sufficient",
                "source_ids": [target],
            }

        result = run_research_workflow(
            repo.path,
            run_id=run_id,
            task="calibrate",
            target_ids=[target],
            responder=respond,
            auto_skills="measurement",
            rank_by_outcomes=True,
            learn_dependencies=True,
            max_dispatches=2,
        )
        assert result["status"] == "completed"
        retrieval = result["skill_retrieval"]["inspector"]
        controls = ResearchRunLedger(repo).history(run_id)[0]["payload"][
            "skill_controls"
        ]
        assert controls["outcome_hash"] == retrieval["outcome_hash"]
        assert "dependency_hash" in controls
        return retrieval

    # A target cannot supply its own history. This leaves only one older signal.
    repeated = run("repeat", old_targets[0])["matches"][0]
    assert repeated["outcome_delta"] == 0
    assert repeated["samples"] == 1
    fresh = run("deploy", new)
    assert fresh["matches"][0]["outcome_delta"] == -2
    assert library.show(ref)["health"]["failures"] == 0
    with pytest.raises(ResearchGitError, match="automatic skills"):
        run_research_workflow(
            repo.path,
            run_id="bad",
            task="calibrate",
            target_ids=[new],
            responder=lambda *_: {},
            rank_by_outcomes=True,
        )
    with pytest.raises(ResearchGitError):
        library.retrieve(**case, rank_by_outcomes="yes")
