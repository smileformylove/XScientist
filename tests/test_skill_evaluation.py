"""Paired skill checks against append-only run and action receipts."""

from __future__ import annotations

import json
import shutil

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash
from ai_scientist.utils.evolution_harness import bind_skill_backtest
from xscientist.research_actions import ResearchActionLedger
from xscientist.research_cli import main
from xscientist.research_git import ResearchGitError
from xscientist.research_run import ResearchRunLedger
from xscientist.research_vcs import ResearchRepository
from xscientist.skill_evaluation import _decision, evaluate_skill_pair

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="Git is required")

_ACTIVATED = {
    "skill_id": "calibrate",
    "skill_artifact_hash": canonical_content_hash({"steps": "private calibration"}),
    "use": "activated",
}


def record_run(
    repo,
    run_id,
    case,
    *,
    skill=None,
    status="completed",
    seconds=2.0,
    judge=True,
    judge_actor="agent:review",
    worker="agent:worker",
    extra=False,
):
    """Make a task with independent, action-backed review and optional activation."""
    runs = ResearchRunLedger(repo)
    actions = ResearchActionLedger(repo)
    runs.append(run_id, "plan", "plan", "completed", case, output_value={"plan": 1})

    def act(kind, actor, outcome, duration, activation=None):
        name = f"{run_id}-{kind}"
        previous = runs.history(run_id)[-1]["object_id"]
        inputs = {"private input": case, "previous": previous}
        output = {"private output": outcome}
        actions.begin(name, kind, inputs, consumes=[previous], actor_id=actor)
        action = actions.finish(
            name, outcome, output, consumed_seconds=duration, actor_id=actor
        )
        runs.append(
            run_id,
            kind,
            kind,
            outcome,
            inputs,
            output_value=output,
            action_ref=action["object_id"],
            context_refs=[previous],
            skill_trial=activation,
            actor_id=actor,
        )

    if extra:
        act("inspect", worker, "completed", 0.5)
    act("execute", worker, status, seconds, skill)
    if judge and status == "completed":
        act("judge", judge_actor, "completed", 1.0)
    runs.append(run_id, "stop", "stop", status, {}, output_value={"status": status})
    return runs.history(run_id)


@pytest.fixture(scope="module")
def examples(tmp_path_factory):
    repo = ResearchRepository.init(
        tmp_path_factory.mktemp("examples") / "study",
        question="Does targeted calibration improve results?",
        git_user_name="Skill Test",
        git_user_email="skill@example.invalid",
    )
    steps = record_run(repo, "training", "private training", worker="agent:origin")
    step_refs = [step["object_id"] for step in steps]
    action_refs = [
        step["payload"]["action_ref"] for step in steps if step["payload"]["action_ref"]
    ]
    payload = {
        "title": "private version",
        "protocol_kind": "xscientist.skill-event.v1",
        "event": "version",
        "version": 1,
        "sequence": 0,
        "parent_ref": None,
        "previous_ref": None,
        "skill_id": _ACTIVATED["skill_id"],
        "skill_artifact_hash": _ACTIVATED["skill_artifact_hash"],
        "content_hash": _ACTIVATED["skill_artifact_hash"],
        "artifact_hashes": [_ACTIVATED["skill_artifact_hash"]],
        "domain": "calibration",
        "skill_type": "procedure_template",
        "producer_id": "agent:producer",
        "source_run_id": "training",
        "step_refs": step_refs,
        "action_refs": action_refs,
        "run_snapshot_hash": canonical_content_hash(step_refs),
        "input_hashes": sorted({step["payload"]["input_hash"] for step in steps}),
    }
    source = repo.record(
        "source_snapshot",
        {**payload, "source_hash": canonical_content_hash(payload)},
        state="completed",
        actor={"actor_id": "agent:producer", "authority": "research_agent"},
        relations=[
            {"type": "derived_from", "target": ref} for ref in step_refs + action_refs
        ],
    )
    record_run(repo, "base", "private task", seconds=4)
    record_run(repo, "trial", "private task", skill=_ACTIVATED)
    return repo, repo.get(source.object_id)


@pytest.fixture
def study(tmp_path, examples):
    repo, version = examples
    copy = shutil.copytree(repo.path, tmp_path / "study")
    return ResearchRepository(copy), version


def _evaluate(repo, version, **options):
    args = {
        "baseline_run": "base",
        "trial_run": "trial",
        "split": "holdout",
        "evaluator_id": "human:verifier",
        **options,
    }
    return evaluate_skill_pair(repo, version, **args)


def test_reviewed_pair_is_reproducible_read_only_and_bound(study):
    repo, version = study
    base = ResearchRunLedger(repo).history("base")
    trial = ResearchRunLedger(repo).history("trial")
    before = repo.objects()
    result = _evaluate(repo, version)
    assert _evaluate(repo, version) == result
    assert repo.objects() == before
    assert "private" not in json.dumps(result)
    assert result["case_hash"] == canonical_content_hash("private task")
    assert result["baseline_steps"] == [row["object_id"] for row in base]
    assert result["trial_steps"] == [row["object_id"] for row in trial]
    assert result["metrics"] == {
        "decision": "pass",
        "baseline": {
            "completed": True,
            "action_count": 2,
            "terminal_status": "completed",
            "consumed_seconds": 5.0,
        },
        "trial": {
            "completed": True,
            "action_count": 2,
            "terminal_status": "completed",
            "consumed_seconds": 3.0,
        },
    }
    row = result["backtest"]
    assert row["passed"] is True
    assert row["split"] == "holdout"
    assert row["evaluator_authority"] == "independent_evaluator"
    assert row == bind_skill_backtest(
        {k: v for k, v in row.items() if k != "backtest_hash"}
    )
    assert (
        _evaluate(repo, version, split="historical")["backtest"]["backtest_hash"]
        != row["backtest_hash"]
    )


@pytest.mark.parametrize(
    "baseline,trial,decision",
    [
        ((True, 2, 3), (True, 2, 3), "hold"),
        ((True, 2, 3), (True, 3, 2), "regression"),
        ((True, 3, 3), (True, 2, 4), "regression"),
        ((True, 3, 3), (True, 2, 3), "pass"),
        ((True, 3, None), (True, 2, None), "pass"),
        ((True, 3, 3), (True, 2, None), "hold"),
        ((True, 2, 3), (False, 1, 1), "regression"),
        ((False, 2, 3), (False, 1, 1), "hold"),
    ],
)
def test_cost_and_outcome_tradeoffs(baseline, trial, decision):
    keys = ("completed", "action_count", "consumed_seconds")
    assert _decision(dict(zip(keys, baseline)), dict(zip(keys, trial))) == decision


def test_version_and_evaluator_are_bound_to_provenance(study):
    repo, version = study
    for who in ("reviewer:producer", "human:agent:ORIGIN"):
        with pytest.raises(ResearchGitError, match="independent"):
            _evaluate(repo, version, evaluator_id=who)
    forged = {
        **version,
        "payload": {**version["payload"], "producer_id": "agent:private"},
    }
    with pytest.raises(ResearchGitError, match="stored skill version"):
        _evaluate(repo, forged)
    for invalid in (
        {"split": "test"},
        {"trial_run": "base"},
        {"baseline_run": "training"},
    ):
        with pytest.raises(ResearchGitError):
            _evaluate(repo, version, **invalid)


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"use": "selected"}, "activation"),
        ({"use": "retrieved"}, "activation"),
        ({"skill_id": "another"}, "activation"),
        ({"skill_artifact_hash": canonical_content_hash("other")}, "activation"),
        ({"input_hash": canonical_content_hash("invented")}, "hashes"),
        ({"output_hash": canonical_content_hash("invented")}, "hashes"),
        ({"judge": False}, "independent judge"),
        ({"judge": "other-case"}, "independent judge"),
        ({"case": "another"}, "same plan input"),
        ({"reuse": "base"}, "reuse actions"),
    ],
)
def test_reindexed_receipts_cannot_bypass_trial_checks(study, change, reason):
    repo, version = study
    ledger = ResearchRunLedger(repo)
    for row in ledger.history(change.get("reuse", "trial")):
        step = row["payload"]
        kind = step["step_type"]
        if kind == "judge" and not change.get("judge", True):
            continue
        skill = None
        if kind == "execute":
            skill = {key: change.get(key, val) for key, val in _ACTIVATED.items()}
            step.update(
                {k: v for k, v in change.items() if k in {"input_hash", "output_hash"}}
            )
        ledger.append(
            "forged",
            kind,
            kind,
            step["status"],
            (
                change.get("case", step["input_hash"])
                if kind == "plan"
                else step["input_hash"]
            ),
            output_value=step["output_hash"],
            action_ref=step["action_ref"],
            actor_id=row["actor"]["actor_id"],
            skill_trial=skill,
        )
    with pytest.raises(ResearchGitError, match=reason) as error:
        _evaluate(repo, version, trial_run="forged")
    assert "private" not in str(error.value)


def test_reject_training_case_baseline_activation_and_self_review(study):
    repo, version = study
    for run in ("seen1", "seen2"):
        ResearchRunLedger(repo).append(
            run, "plan", "plan", "completed", "private training"
        )
    with pytest.raises(ResearchGitError, match="training inputs"):
        _evaluate(repo, version, baseline_run="seen1", trial_run="seen2")
    with pytest.raises(ResearchGitError, match="activation"):
        _evaluate(repo, version, baseline_run="trial", trial_run="base")
    record_run(
        repo, "self", "private task", judge_actor="reviewer:WORKER", skill=_ACTIVATED
    )
    with pytest.raises(ResearchGitError, match="independent judge"):
        _evaluate(repo, version, trial_run="self")


def test_cli_records_failed_baseline_and_reviewed_trial_with_unmeasured_time(
    study, capsys
):
    repo, version = study

    def cli(*args):
        assert main([*args, "--repo", str(repo.path), "--json"]) == 0
        return json.loads(capsys.readouterr().out)

    case = canonical_content_hash("private fresh case")
    for run, status in (("old", "failed"), ("new", "completed")):
        cli(
            "run",
            "step",
            run,
            "plan",
            "--type",
            "plan",
            "--status",
            "completed",
            "--input-hash",
            case,
            "--output-hash",
            canonical_content_hash("private plan"),
        )
        kinds = ["execute", "judge"] if run == "new" else ["execute"]
        for kind in kinds:
            actor = f"agent:{kind}"
            name = f"{run}-{kind}"
            inputs = (
                canonical_content_hash([case, kind]) if kind == "execute" else output
            )
            output = canonical_content_hash([run, kind])
            cli("action", "begin", name, kind, "--actor", actor, "--input-hash", inputs)
            result = cli(
                "action",
                "finish",
                name,
                "--status",
                status,
                "--actor",
                actor,
                "--output-hash",
                output,
            )
            flags = []
            if run == "new" and kind == "execute":
                flags = [
                    "--skill-id",
                    _ACTIVATED["skill_id"],
                    "--skill-artifact-hash",
                    _ACTIVATED["skill_artifact_hash"],
                    "--skill-use",
                    "activated",
                ]
            cli(
                "run",
                "step",
                run,
                kind,
                "--type",
                kind,
                "--status",
                status,
                "--actor",
                actor,
                "--action-ref",
                result["object_id"],
                "--input-hash",
                inputs,
                "--output-hash",
                output,
                *flags,
            )
        cli(
            "run",
            "step",
            run,
            "stop",
            "--type",
            "stop",
            "--status",
            status,
            "--input-hash",
            output,
            "--output-hash",
            canonical_content_hash(status),
        )

    result = _evaluate(repo, version, baseline_run="old", trial_run="new")
    assert result["backtest"]["passed"] is True
    assert result["metrics"]["baseline"]["terminal_status"] == "failed"
    assert result["metrics"]["trial"]["consumed_seconds"] is None
    assert result["metrics"]["trial"]["action_count"] == 2
