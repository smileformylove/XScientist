"""Exercise the Skill CLI against real run, action and version receipts."""

from __future__ import annotations

import json
import shutil

import pytest

from tests.test_research_workflow import _repo
from tests.test_skill_distill import reviewed_run
from tests.test_skill_evaluation import record_run
from xscientist import research_cli


@pytest.mark.skipif(shutil.which("git") is None, reason="Git is required")
def test_skill_cli_selection_regression_rollback_and_retirement(tmp_path, capsys):
    repo = _repo(tmp_path)
    original_head = repo.status()["head"]
    skill = "check-samples"
    domain = "measurement"
    reviewed_run(repo, "inspect-training")
    record_run(repo, "execute-training", "private training task")
    capsys.readouterr()

    def invoke(command, *arguments, denied=False):
        argv = ["skill", command, *arguments, "--repo", str(repo.path), "--json"]
        if command in {"distill", "evaluate", "select", "rollback", "retire"}:
            argv.append("--no-commit")
        status = research_cli.main(argv)
        captured = capsys.readouterr()
        assert "private-canary" not in captured.out + captured.err
        assert "private task" not in captured.out + captured.err
        assert "private training task" not in captured.out + captured.err
        result = json.loads(captured.out)
        if denied:
            assert status != 0 and result["ok"] is False
            assert "markdown" not in result
        else:
            assert status == 0, result
        return result

    def distill(run, parent=None):
        version = invoke(
            "distill",
            "--run",
            run,
            "--skill",
            skill,
            "--domain",
            domain,
            "--producer",
            "agent:trainer",
            *(["--parent", parent] if parent else []),
        )
        assert version["status"] == "candidate"
        assert version["skill_id"] == skill
        assert version["version_ref"] == version["event_ref"]
        assert version["current_ref"] == parent
        return version

    baselines = set()

    def evaluate(version, split, *, regression=False):
        # Reuse the original baseline for both versions of the same split.
        case = "regression" if regression else split
        task = f"private task {case}"
        baseline = f"baseline-{case}"
        if baseline not in baselines:
            record_run(repo, baseline, task, seconds=4.0)
            baselines.add(baseline)
        trial = f"trial-{case}-{version['version_ref']}"
        activation = {
            "skill_id": skill,
            "skill_artifact_hash": version["skill_artifact_hash"],
            "use": "activated",
        }
        record_run(
            repo, trial, task, skill=activation, seconds=6.0 if regression else 2.0
        )
        return invoke(
            "evaluate",
            "--version",
            version["version_ref"],
            "--baseline-run",
            baseline,
            "--trial-run",
            trial,
            "--split",
            split,
            "--evaluator",
            "human:reviewer",
        )

    def validate_and_select(version):
        assert evaluate(version, "historical")["status"] == "candidate"
        ready = evaluate(version, "holdout")
        assert ready["status"] == "reusable"
        assert ready["current_ref"] == version["current_ref"]
        selected = invoke(
            "select", "--version", version["version_ref"], "--actor", "human:owner"
        )
        assert selected["current_ref"] == version["version_ref"]

    first = distill("inspect-training")
    v1 = first["version_ref"]
    inspection = invoke("show", "--version", v1)
    assert inspection["status"] == "candidate" and inspection["version_ref"] == v1
    assert 'name: "check-samples"' in inspection["markdown"]
    invoke("export", "--skill", skill, "--version", v1, denied=True)
    validate_and_select(first)
    assert invoke("export", "--skill", skill)["markdown"] == inspection["markdown"]

    second = distill("execute-training", parent=v1)
    v2 = second["version_ref"]
    assert second["skill_artifact_hash"] != first["skill_artifact_hash"]
    validate_and_select(second)
    listing = invoke("list", "--domain", domain)["skills"]
    assert [(s["skill_id"], s["domain"], s["current_ref"]) for s in listing] == [
        (skill, domain, v2)
    ]
    invoke("export", "--skill", skill, "--version", v1, denied=True)
    selected = invoke("export", "--skill", skill, "--version", v2)
    assert selected["version_ref"] == v2 and selected["status"] == "reusable"
    previous = set(inspection["markdown"].splitlines())
    replacement = set(selected["markdown"].splitlines())
    delta = invoke("diff", "--left", v1, "--right", v2)["diff"].splitlines()
    assert any("-" + line in delta for line in previous - replacement)
    assert any("+" + line in delta for line in replacement - previous)

    regression = evaluate(second, "holdout", regression=True)
    assert regression["status"] == "quarantined" and regression["current_ref"] is None
    receipt = repo.get(regression["event_ref"])["payload"]["evaluation"]
    assert receipt["metrics"]["decision"] == "regression"
    assert receipt["backtest"]["passed"] is False
    invoke("export", "--skill", skill, denied=True)
    invoke("select", "--version", v2, "--actor", "human:owner", denied=True)

    rollback = invoke(
        "rollback", "--version", v1, "--actor", "human:owner", "--reason", "regression"
    )
    assert rollback["current_ref"] == v1
    restored = invoke("export", "--skill", skill, "--version", v1)
    assert restored["markdown"] == inspection["markdown"]
    invoke("export", "--skill", skill, "--version", v2, denied=True)
    retired = invoke(
        "retire", "--version", v1, "--actor", "human:owner", "--reason", "obsolete"
    )
    assert retired["status"] == "retired" and retired["current_ref"] is None
    invoke("export", "--skill", skill, "--version", v1, denied=True)

    history = invoke("history", "--skill", skill)
    assert history["head_ref"] == retired["event_ref"]
    assert history["event_count"] == 11 and history["current_ref"] is None
    assert [d["event"] for d in history["decisions"]] == [
        "select",
        "select",
        "rollback",
        "retire",
    ]
    one, two = history["versions"]
    assert one["status"] == "retired" and one["retired_by"] == retired["event_ref"]
    assert two["status"] == "quarantined" and two["parent_ref"] == v1
    assert [len(v["evaluations"]) for v in (one, two)] == [2, 3]
    assert two["evaluations"][-1]["evaluation_ref"] == regression["event_ref"]
    assert not history["automatic_application_allowed"]
    assert not history["production_promotion_allowed"]
    assert history["requires_fresh_evolution_gate"]
    assert repo.status()["head"] == original_head
