"""A valid content address alone cannot establish the truth of an evaluation."""

import shutil
from copy import deepcopy

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from ai_scientist.protocol.research_vcs import research_payload_issues
from ai_scientist.utils.evolution_harness import bind_skill_backtest
from tests.test_research_workflow import _repo
from tests.test_skill_evaluation import record_run
from xscientist.research_authority import require_independent_evaluator
from xscientist.research_git import ResearchGitError
from xscientist.research_vcs import ResearchRepository
from xscientist.skill_library import SkillLibrary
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
