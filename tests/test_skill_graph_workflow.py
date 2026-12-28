"""Exercise version-pinned prerequisites through the CLI and native run receipts."""

import json
from unittest.mock import Mock

import pytest

from ai_scientist.utils.semantic_memory import estimate_text_tokens
from tests.test_research_workflow import _delegate, _repo
from tests.test_skill_auto_workflow import _DOMAIN, _TASK, _select_pair, requires_git
from tests.test_skill_workflow import _activation
from xscientist import research_cli
from xscientist.research_git import ResearchGitError
from xscientist.research_run import ResearchRunLedger
from xscientist.research_workflow import run_research_workflow
from xscientist.skill_library import SkillLibrary


@requires_git
def test_workflow_orders_prerequisites_and_only_allows_leaf_omission(
    tmp_path, capsys, monkeypatch
):
    repo = _repo(tmp_path)
    library = SkillLibrary(repo)
    selected = _select_pair(library)
    ledger = ResearchRunLedger(repo)
    target = repo.record(
        "evidence", {"summary": "Both samples measure 1.00."}
    ).object_id
    # Make the higher-ranked procedure depend on the lower-ranked one.
    default = library.retrieve(task=_TASK, domain=_DOMAIN)
    child, parent = [item["version_ref"] for item in default["skills"]]
    assert {child, parent} == {item["version_ref"] for item in selected.values()}
    graph = {child: [parent]}

    def cli(*args):
        flags = [
            "--task",
            _TASK,
            "--requires",
            f"{child}={parent}",
            "--repo",
            str(repo.path),
            "--json",
        ]
        capsys.readouterr()
        assert research_cli.main([*args, *flags]) == 0
        return json.loads(capsys.readouterr().out)

    result = cli("skill", "retrieve", "--domain", _DOMAIN)
    assert result["requires"] == graph
    assert result["estimated_tokens"] == estimate_text_tokens(
        {"skills": result["skills"], "skill_requires": graph}
    )
    assert result["estimated_tokens"] > default["estimated_tokens"]
    assert result["skills"] == default["skills"][::-1]
    assert "prerequisite" in result["matches"][0]["reasons"]

    requests = []

    def respond(role, _prompt, request):
        if role != "inspector":
            assert "skill_requires" not in request
        if role == "coordinator":
            if not request["recent"]:
                return _delegate("inspector", target)
            if request["recent"][-1]["role"] == "inspector":
                return _delegate("judge", target)
            return {"action": "stop", "reason": "Reviewed the calibration."}
        if role == "inspector":
            assert "skill_requires" in _prompt
            if request["run_id"] == "ordered":
                assert request["skill_requires"] == graph
            else:
                assert "skill_requires" not in request
            requests.append(request["skills"])
            return {
                "summary": "The values match.",
                "observations": [
                    {"statement": "Both samples measure 1.00.", "source_ids": [target]}
                ],
                "gaps": [],
            }
        assert role == "judge"
        return {
            "summary": "Confirmed.",
            "verdict": "sufficient",
            "source_ids": [target],
        }

    monkeypatch.setattr(research_cli, "_workflow_model_responder", lambda _: respond)
    flags = [
        "--target",
        target,
        "--model",
        "offline",
        "--auto-skills",
        _DOMAIN,
        "--max-dispatches",
        "2",
    ]
    report = cli("workflow", "run", "ordered", *flags)
    assert report["status"] == "completed"
    assert requests == [result["skills"]]
    inspector = report["skill_retrieval"]["inspector"]
    assert inspector["requires"] == graph
    assert [item["version_ref"] for item in inspector["matches"]] == [parent, child]
    steps = ledger.history("ordered")
    controls = steps[0]["payload"]["skill_controls"]
    assert controls["requires"] == graph
    assert controls["versions"]["inspector"] == [parent, child]
    assert steps[2]["payload"]["skill_trials"] == [
        _activation(item) for item in result["skills"]
    ]

    blocked = Mock()
    with pytest.raises(ResearchGitError, match="leaf"):
        run_research_workflow(
            repo.path,
            run_id="no-parent",
            task=_TASK,
            target_ids=[target],
            responder=blocked,
            auto_skills=_DOMAIN,
            skill_requires=graph,
            omit_skill=parent,
            max_dispatches=2,
        )
    blocked.assert_not_called()
    assert not ledger.history("no-parent")

    ablated = cli("workflow", "run", "no-child", *flags, "--omit-skill", child)
    assert ablated["status"] == "completed"
    assert ablated["skill_omission"] == child
    assert ablated["skill_retrieval"]["inspector"]["requires"] == {}
    assert requests == [result["skills"], result["skills"][:1]]
    steps = ledger.history("no-child")
    assert steps[0]["payload"]["skill_controls"] == controls
    assert steps[0]["payload"]["skill_omission"] == child
    assert steps[2]["payload"]["skill_trial"] == _activation(result["skills"][0])
