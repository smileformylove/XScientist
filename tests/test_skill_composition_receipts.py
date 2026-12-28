"""A composed action stays attributable without masquerading as an isolated trial."""

import shutil

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash
from ai_scientist.protocol.research_vcs import research_payload_issues
from tests.test_research_workflow import _repo
from xscientist import research_cli
from xscientist.research_run import ResearchRunLedger, build_research_run_goal_view


def activation(name):
    return {
        "use": "activated",
        "skill_id": name,
        "skill_artifact_hash": canonical_content_hash(name),
    }


@pytest.mark.skipif(shutil.which("git") is None, reason="Git is required")
def test_composed_usage_is_visible_and_hash_bound(tmp_path, capsys):
    repo = _repo(tmp_path)
    ledger = ResearchRunLedger(repo)
    ledger.append(
        "sample",
        "start",
        "plan",
        "completed",
        {},
        output_value={},
        skill_mode="automatic",
    )
    repo.actions().begin("inspect-1", "inspect", {})
    action = repo.actions().finish("inspect-1", "completed", {})
    trials = [activation("inspect-samples"), activation("check-units")]
    step = ledger.append(
        "sample",
        "check",
        "inspect",
        "completed",
        {},
        output_value={},
        action_ref=action["object_id"],
        skill_trials=trials,
    )
    view = build_research_run_goal_view(repo, "sample")["unassigned_steps"]
    assert view[0]["skill_mode"] == "automatic"
    assert view[1]["skill_trial"] is None
    assert view[1]["skill_trials"] == trials
    assert (
        research_cli.main(
            ["run", "show", "sample", "--goals", "--repo", str(repo.path)]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "skill=inspect-samples" in out and "skill=check-units" in out
    for change in (
        {"action_ref": None},
        {"step_type": "judge"},
        {"skill_mode": "trial"},
        {"skill_trial": trials[0]},
        {"skill_trials": trials[:1]},
        {"skill_trials": [*trials, activation("more"), activation("another")]},
        {"skill_trials": [trials[0], dict(trials[1], use="selected")]},
        {"skill_trials": [trials[0], dict(trials[1], skill_id="inspect-samples")]},
    ):
        row = {**step["payload"], **change}
        row.pop("step_hash")
        row["step_hash"] = canonical_content_hash(row)
        assert research_payload_issues("research_run", row), change
    assert research_payload_issues(
        "research_run", dict(step["payload"], skill_trials=trials[::-1])
    )


def test_omission_keeps_a_hash_bound_topological_plan(tmp_path):
    from copy import deepcopy

    ledger = ResearchRunLedger(_repo(tmp_path))
    first, second = ["rso-" + char * 16 for char in "ab"]
    controls = {
        "versions": {"inspector": [first, second], "repair_planner": []},
        "requires": {second: [first]},
        "responder_bound": True,
        "base_hash": canonical_content_hash("model and budget"),
    }
    output = {
        "protocol_kind": "xscientist.research-agent-workflow.v1",
        "controls": controls,
    }
    row = ledger.append(
        "compare",
        "workflow-start",
        "plan",
        "completed",
        {},
        output_value=output,
        skill_controls=controls,
        skill_mode="automatic",
        skill_omission=second,
    )["payload"]
    assert row["output_hash"] == canonical_content_hash(output)
    assert row["skill_omission"] == second
    assert not research_payload_issues("research_run", row)

    learned = {
        **controls,
        "requires": {},
        "dependency_hash": canonical_content_hash("observed studies"),
        "role_requires": {"inspector": {second: [first]}, "repair_planner": {}},
    }
    for graph, omission, valid in (
        (learned, second, True),
        (learned, first, False),
        (dict(learned, requires=controls["requires"]), second, False),
        (
            dict(
                learned,
                role_requires={"inspector": {first: [second]}, "repair_planner": {}},
            ),
            second,
            False,
        ),
        (
            dict(
                learned,
                role_requires={"inspector": {}, "repair_planner": {second: [first]}},
            ),
            second,
            False,
        ),
        ({k: v for k, v in learned.items() if k != "dependency_hash"}, second, False),
        ({k: v for k, v in learned.items() if k != "role_requires"}, second, False),
    ):
        candidate = dict(row, skill_controls=graph, skill_omission=omission)
        candidate["output_hash"] = canonical_content_hash({**output, "controls": graph})
        candidate.pop("step_hash")
        candidate["step_hash"] = canonical_content_hash(candidate)
        assert (not research_payload_issues("research_run", candidate)) == valid

    for change in (
        {"skill_omission": first},
        {"skill_omission": "rso-" + "f" * 16},
        {"skill_mode": "trial"},
        {"output_hash": canonical_content_hash({})},
        {"skill_controls": None},
        {"skill_controls": {**controls, "requires": {first: [second]}}},
        {"skill_controls": {**controls, "requires": {second: [second]}}},
        {"skill_controls": {**controls, "requires": {first: []}}},
    ):
        bad = deepcopy({**row, **change})
        if "skill_controls" in change:
            if bad["skill_controls"] is None:
                del bad["skill_controls"]
            else:
                bad["output_hash"] = canonical_content_hash(
                    {**output, "controls": bad["skill_controls"]}
                )
        bad.pop("step_hash")
        bad["step_hash"] = canonical_content_hash(bad)
        assert research_payload_issues("research_run", bad), change
