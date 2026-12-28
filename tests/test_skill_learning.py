"""Induce role-specific edges from balanced, case-matched omissions."""

from types import SimpleNamespace
import json

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from tests.test_research_workflow import _delegate, _repo
from tests.test_skill_auto_workflow import _DOMAIN, _TASK, _select_pair, requires_git
from xscientist import research_cli
from xscientist.research_git import ResearchGitError
from xscientist.research_run import ResearchRunLedger
from xscientist.research_workflow import _composition_controls, run_research_workflow
from xscientist.skill_learning import _infer, _discover, learn_skill_dependencies
from xscientist.skill_library import SkillLibrary


def _pair(parent="a", child="b", *, role="inspector", prefix="case"):
    return [
        {
            "active_roles": {role: [child, parent]},
            "requires": {},
            "omitted_version_ref": omitted,
            "cases": [
                {
                    "case_hash": digest([prefix, index]),
                    "full_runs": [f"{prefix}-{index}"],
                    "conflict": False,
                    "included": True,
                    "full_completed": True,
                    "ablated_completed": omitted == child,
                }
                for index in range(2)
            ],
        }
        for omitted in (parent, child)
    ]


def test_roles_are_independent_and_cycles_or_oversized_chains_do_not_apply():
    rows = _pair() + _pair("b", "a", role="repair_planner")
    graphs, _ = _infer({"strata": rows}, set("ab"))
    assert graphs == {"inspector": {"b": ["a"]}, "repair_planner": {"a": ["b"]}}
    for extra in (
        _pair("b", "c") + _pair("c", "a"),
        _pair("b", "c") + _pair("c", "d"),
        _pair("c", "b") + _pair("d", "b"),
    ):
        graphs, decisions = _infer({"strata": _pair() + extra}, set("abcd"))
        assert "cycle_or_context_limit" in {d["reason"] for d in decisions}
        assert "d" not in graphs["inspector"]
    graph, decisions = _infer({"strata": _pair()}, {"a"})
    assert not graph["inspector"] and decisions[0]["reason"] == "version_unavailable"


@pytest.mark.parametrize(
    "change",
    [
        "repeated",
        "one-sided",
        "mismatch",
        "opposing",
        "conflict",
        "excluded",
        "constrained",
        "learned",
        "both",
        "ambiguous",
    ],
)
def test_no_learning_from_weak_or_self_reinforcing_evidence(change):
    rows = _pair()
    if change == "repeated":
        for row in rows:
            row["cases"][1]["case_hash"] = row["cases"][0]["case_hash"]
    elif change == "one-sided":
        rows.pop()
    elif change == "mismatch":
        rows[0]["cases"][1]["full_runs"] = ["wrong"]
    elif change == "opposing":
        rows += _pair("b", "a", prefix="opposite")
    elif change == "conflict":
        rows[0]["cases"][0]["conflict"] = True
    elif change == "excluded":
        rows[1]["cases"][0]["included"] = False
    elif change == "constrained":
        rows[0]["requires"] = {"b": ["a"]}
    elif change == "learned":
        rows[0]["dependency_hash"] = digest("previous")
    elif change == "both":
        rows[0]["cases"][1]["ablated_completed"] = True
    elif change == "ambiguous":
        rows += _pair("b", "a")
    assert not _infer({"strata": rows}, set("ab"))[0]["inspector"]


def test_discovery_quarantines_repeated_counterexamples_without_hiding_other_pairs():
    rows = []

    def study(case, *, repeated=False, workers=True, **controls):
        for suffix, omission in [("", None), ("1", "a"), ("2", "b")] + (
            [("3", "b")] if repeated else []
        ):
            run = case + suffix
            rows.append(
                dict(
                    run_id=run,
                    sequence=0,
                    step_id="workflow-start",
                    skill_controls={
                        "versions": {"inspector": ["a", "b"]},
                        "requires": {},
                        **controls,
                    },
                    input_hash=case,
                    output_hash="fixed",
                    context_refs=[],
                    skill_omission=omission,
                )
            )
            if workers:
                rows.append(
                    dict(
                        run_id=run,
                        sequence=1,
                        step_id="inspect",
                        agent_call={"role": "inspector"},
                    )
                )
            rows.append(
                dict(run_id=run, sequence=2, step_id="workflow-stop", step_type="stop")
            )

    study("ok")
    study("opposing", repeated=True)
    study("deployment", dependency_hash="pinned")
    study("unused", workers=False)
    snapshot = SimpleNamespace(
        versions={"a", "b"},
        version=lambda ref: {"payload": {"domain": "test"}},
        objects=lambda **kwargs: [{"payload": row} for row in rows],
    )
    runs, skipped, ambiguous = _discover(snapshot, "test")
    assert runs == {"ok": ["ok1", "ok2"]}
    assert skipped == {"ambiguous_group": 1, "unmatched_roles": 1}
    graphs, decisions = _infer(
        {"strata": _pair() + _pair("c", "d")}, set("abcd"), ambiguous
    )
    assert graphs["inspector"] == {"d": ["c"]}
    assert decisions[0]["reason"] == "ambiguous_repeats"
    with pytest.raises(ResearchGitError):
        _discover(snapshot, "")


def test_omission_preserves_one_report_and_respects_prerequisites_in_either_role():
    def role(parent):
        entries = [{"version_ref": ref} for ref in (parent, "child")]
        return {
            "skills": entries,
            "matches": entries,
            "dependency_hash": digest("study"),
            "requires": {"child": [parent]},
        }

    roles = {"inspector": role("a"), "repair_planner": role("b")}
    binding, active = _composition_controls(roles, {}, "fixed", "child")
    full, _ = _composition_controls(roles, {}, "fixed", None)
    assert full == binding
    assert not binding["requires"] and binding["dependency_hash"] == digest("study")
    for name, ref in (("inspector", "a"), ("repair_planner", "b")):
        assert binding["role_requires"][name] == {"child": [ref]}
        assert active[name]["dependency_hash"] == digest("study")
        assert active[name]["skills"] == [{"version_ref": ref}]
        assert not active[name]["requires"]
        with pytest.raises(ResearchGitError, match="leaf"):
            _composition_controls(roles, {}, "fixed", ref)

    roles["inspector"]["dependency_hash"] = digest("other")
    with pytest.raises(ResearchGitError, match="same dependency report"):
        _composition_controls(roles, {}, "fixed", None)
    del roles["inspector"]["dependency_hash"]
    with pytest.raises(ResearchGitError, match="same dependency report"):
        _composition_controls(roles, {}, "fixed", None)


@requires_git
def test_two_real_cases_retrieve_the_prerequisite_in_the_supported_role_only(
    tmp_path, capsys
):
    repo = _repo(tmp_path)
    library = SkillLibrary(repo)
    versions = _select_pair(library)
    parent, child = [
        versions[f"{method}-calibration"]["version_ref"]
        for method in ("inspect", "execute")
    ]
    evidence = repo.record(
        "evidence", {"summary": "private calibration reference"}
    ).object_id
    calls = []

    def respond(role, prompt, request):
        if role == "coordinator":
            if not request["recent"]:
                return _delegate("inspector", evidence)
            last = request["recent"][-1]
            if last["role"] == "inspector" and last["status"] == "completed":
                return _delegate("judge", evidence)
            return {"action": "stop", "reason": "End review."}
        if role == "inspector":
            calls.append(request)
            if parent not in [item["version_ref"] for item in request["skills"]]:
                return {"summary": "private bad response"}
            return {
                "summary": "Review complete.",
                "observations": [{"statement": "Checked.", "source_ids": [evidence]}],
                "gaps": [],
            }
        return {
            "summary": "Sufficient.",
            "verdict": "sufficient",
            "source_ids": [evidence],
        }

    def run(task, run_id, omit=None, **opts):
        return run_research_workflow(
            repo.path,
            run_id=run_id,
            task=task,
            target_ids=[evidence],
            responder=respond,
            responder_id="mock:fixed",
            record_clock=True,
            auto_skills=_DOMAIN,
            max_dispatches=2,
            omit_skill=omit,
            **opts,
        )

    for key in ["one", "two"]:
        task = f"{_TASK} private case {key}"
        assert run(task, key)["status"] == "completed"
        assert run(task, key + "-a", parent)["status"] == "blocked"
        assert run(task, key + "-b", child)["status"] == "completed"
    before = repo.objects()
    report = learn_skill_dependencies(repo, domain=_DOMAIN)
    edge = {child: [parent]}
    assert report["role_requires"] == {"inspector": edge, "repair_planner": {}}
    assert report["decisions"][0]["support"] == 2
    assert report["report_hash"] == digest(
        {k: v for k, v in report.items() if k != "report_hash"}
    )
    assert "private" not in json.dumps(report)
    capsys.readouterr()
    assert (
        research_cli.main(
            [
                "skill",
                "dependencies",
                "--domain",
                _DOMAIN,
                "--json",
                "--repo",
                str(repo.path),
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out) == report
    assert repo.objects() == before
    task = "execute-calibration"
    assert (
        library.retrieve(task=task, domain=_DOMAIN)["skills"][0]["version_ref"] == child
    )
    preview = library.retrieve(task=task, domain=_DOMAIN, learn_dependencies=True)
    assert (
        preview["requires"] == edge
        and preview["dependency_hash"] == report["report_hash"]
    )
    assert [row["version_ref"] for row in preview["skills"]] == [parent, child]
    result = run(task, "deployment", learn_dependencies=True)
    assert result["status"] == "completed"
    assert calls[-1]["skill_requires"] == edge
    controls = ResearchRunLedger(repo).history("deployment")[0]["payload"][
        "skill_controls"
    ]
    assert controls["role_requires"] == report["role_requires"]
    assert controls["dependency_hash"] == report["report_hash"]
    assert "requires" not in result["skill_retrieval"]["repair_planner"]
    assert (
        library.dependencies(domain=_DOMAIN)["role_requires"] == report["role_requires"]
    )
    assert library.dependencies(domain=_DOMAIN)["report_hash"] == report["report_hash"]
