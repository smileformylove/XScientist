"""A valid content address alone cannot establish the truth of an evaluation."""

import shutil
from copy import deepcopy

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from ai_scientist.protocol.research_vcs import research_payload_issues
from ai_scientist.utils.evolution_harness import bind_skill_backtest
from tests.test_research_workflow import _repo
from tests.test_skill_evaluation import record_run
from xscientist.research_actions import ResearchActionLedger
from xscientist.research_authority import require_independent_evaluator
from xscientist.research_git import ResearchGitError
from xscientist.research_run import ResearchRunLedger
from xscientist.research_vcs import ResearchRepository
from xscientist.skill_evaluation import evaluate_skill_pair
from xscientist.skill_library import SkillLibrary, _relations
from xscientist.skill_lifecycle import reduce_skill_history

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="Git is required")


@pytest.fixture(scope="module")
def evaluation(tmp_path_factory):
    root = tmp_path_factory.mktemp("skill-integrity")
    repo = _repo(root)
    library = SkillLibrary(repo)
    record_run(repo, "train", "training task")
    version = library.distill(
        "train",
        skill_id="check",
        domain="calibration",
        producer_id="agent:trainer",
        commit=False,
    )
    activation = {
        "skill_id": version["skill_id"],
        "skill_artifact_hash": version["skill_artifact_hash"],
        "use": "activated",
    }
    record_run(repo, "baseline", "fresh task", seconds=2)
    record_run(repo, "trial", "fresh task", seconds=6, skill=activation)
    # Each attack appends the sole evaluation to an identical, unmodified prefix.
    prefix = shutil.copytree(repo.path, root / "prefix")
    result = library.evaluate(
        version["version_ref"],
        baseline_run="baseline",
        trial_run="trial",
        split="holdout",
        evaluator_id="human:auditor",
        commit=False,
    )
    assert library.history("check")["versions"][0]["status"] == "quarantined"
    return prefix, repo.get(result["event_ref"])


def _forge_improvement(repo, payload):
    pair = payload["evaluation"]
    assert pair["metrics"]["decision"] == "regression"
    pair["metrics"]["trial"]["consumed_seconds"] = 1.5
    pair["metrics"]["decision"] = "pass"
    row = pair.pop("backtest")
    row.pop("backtest_hash")
    row["passed"] = True
    independent = require_independent_evaluator(
        repo,
        evaluator_id=row["evaluator_id"],
        target_ids=[payload["version_ref"]],
        label="skill backtest",
    )
    row["evaluator_protocol_hash"] = digest(
        {
            "policy": "xscientist.paired-skill-evaluation.v1",
            "version_ref": payload["version_ref"],
            "independence_hash": independent["receipt_hash"],
            "pair": pair,
        }
    )
    pair["backtest"] = bind_skill_backtest(row)
    payload.pop("source_hash")
    payload.pop("content_hash")
    payload["content_hash"] = digest(payload)
    payload["source_hash"] = digest(payload)


@pytest.mark.parametrize(
    "attack,reason",
    [
        ("rehash-regression-as-pass", "does not match its run receipts"),
        ("omit-trial-edge", "inconsistent skill provenance"),
        ("change-evaluator", "does not match its run receipts"),
    ],
)
def test_history_rechecks_authenticity_after_raw_record(
    tmp_path, evaluation, attack, reason
):
    prefix, original = evaluation
    repo = ResearchRepository(shutil.copytree(prefix, tmp_path / "study"))
    event = deepcopy(original)
    payload = event["payload"]
    if attack == "rehash-regression-as-pass":
        _forge_improvement(repo, payload)
    elif attack == "omit-trial-edge":
        edges = event["relations"]
        edges.remove(next(edge for edge in edges if edge["role"] == "trial"))
    else:
        event["actor"]["actor_id"] = "human:substitute"
    assert research_payload_issues("source_snapshot", payload) == []
    added = repo.record(
        "source_snapshot",
        payload,
        state="completed",
        actor=event["actor"],
        relations=event["relations"],
    )
    # The schema and the pure event reducer accept this self-consistent chain.
    # Only checking the actual DAG and replaying the runs can reject the forgery.
    state = reduce_skill_history(
        [repo.get(payload["version_ref"]), repo.get(added.object_id)]
    )
    assert state["head_ref"] == added.object_id
    if attack == "rehash-regression-as-pass":
        assert state["versions"][0]["holdout_verified"] is True
    with pytest.raises(ResearchGitError, match=reason):
        SkillLibrary(repo).history("check")


def _reindex_work(repo, run, *sources):
    """Use old work receipts under a new plan, then obtain a fresh review."""
    steps = ResearchRunLedger(repo)
    steps.append(
        run, "plan", "plan", "completed", "another task", output_value={"plan": 1}
    )
    for source in sources:
        work = steps.history(source)[1]
        row = work["payload"]
        steps.append(
            run,
            source,
            "execute",
            "completed",
            row["input_hash"],
            output_value=row["output_hash"],
            action_ref=row["action_ref"],
            skill_trial=row.get("skill_trial"),
            actor_id=work["actor"]["actor_id"],
        )
    actions = ResearchActionLedger(repo)
    actor = "agent:review"
    name = f"{run}-judge"
    actions.begin(name, "judge", row["output_hash"], actor_id=actor)
    receipt = actions.finish(
        name, "completed", "reviewed", consumed_seconds=1, actor_id=actor
    )
    steps.append(
        run,
        "judge",
        "judge",
        "completed",
        row["output_hash"],
        output_value="reviewed",
        actor_id=actor,
        action_ref=receipt["object_id"],
    )
    steps.append(
        run, "stop", "stop", "completed", {}, output_value={"status": "completed"}
    )


def test_reused_trial_actions_rejected_before_append_and_on_raw_replay(
    tmp_path, evaluation
):
    prefix, original = evaluation
    repo = ResearchRepository(shutil.copytree(prefix, tmp_path / "study"))
    library = SkillLibrary(repo)
    prior = repo.record(
        "source_snapshot",
        original["payload"],
        state="completed",
        actor=original["actor"],
        relations=original["relations"],
    )
    version = original["payload"]["version_ref"]
    record_run(repo, "other-base", "another task", seconds=12)
    _reindex_work(repo, "other-trial", "trial")
    options = dict(
        baseline_run="other-base",
        trial_run="other-trial",
        split="historical",
        evaluator_id="human:auditor",
    )
    # In isolation this looks like a successful, disjoint case.
    pair = evaluate_skill_pair(repo, repo.get(version), **options)
    assert pair["backtest"]["passed"]
    with pytest.raises(ResearchGitError, match="reuse actions"):
        library.evaluate(version, **options, commit=False)
    assert library.history("check")["head_ref"] == prior.object_id

    # A raw writer can bypass append but verification must enforce the same rule.
    row = {
        k: v
        for k, v in original["payload"].items()
        if k not in {"content_hash", "source_hash"}
    }
    row.update(sequence=2, previous_ref=prior.object_id, evaluation=pair)
    row["content_hash"] = digest(row)
    row["source_hash"] = digest(row)
    repo.record(
        "source_snapshot",
        row,
        state="completed",
        actor=original["actor"],
        relations=_relations(row),
    )
    with pytest.raises(ResearchGitError, match="reuse actions"):
        library.history("check")


def test_training_action_cannot_enter_a_different_source_run(tmp_path, evaluation):
    prefix, original = evaluation
    repo = ResearchRepository(shutil.copytree(prefix, tmp_path / "study"))
    library = SkillLibrary(repo)
    # An extra operation makes the new template different from the original.
    _reindex_work(repo, "train-again", "train", "baseline")
    with pytest.raises(ResearchGitError, match="reuse actions"):
        library.distill(
            "train-again",
            skill_id="check",
            domain="calibration",
            producer_id="agent:trainer",
            parent_ref=original["payload"]["version_ref"],
            commit=False,
        )
    assert library.history("check")["event_count"] == 1
