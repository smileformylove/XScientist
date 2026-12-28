"""A guarded fallback is bound to one selected child's actual retired window."""

from copy import deepcopy
import json
import shutil

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from tests.test_research_workflow import _repo
from tests.test_skill_evaluation import record_run
from tests.test_skill_lifecycle import _append, _choose, _evaluate, _validated
from tests.test_skill_retirement import _review, _select
from tests.test_skill_workflow import _activation
from xscientist.research_cli import main
from xscientist.research_git import ResearchGitError
from xscientist.skill_library import SkillLibrary
from xscientist.skill_lifecycle import reduce_skill_history
from xscientist.skill_rollback import ACTOR, REASON, proof


def _retired(*, parent_selected=True, regress_parent=False, duplicate=False):
    events = []
    parent = _validated(events, select=parent_selected)
    child = _validated(events)
    selected = events[-1]["object_id"]
    if regress_parent:
        _evaluate(events, parent, case="decline", passed=False)
    for i in range(5):
        failed = i in (0, 2, 4)
        _append(
            events,
            "observation",
            version_ref=child,
            selection_ref=selected,
            policy="xscientist.skill-health.v1",
            observation={
                "case_hash": digest(0 if duplicate else i),
                "run_id": f"workflow-{i}",
                "activation_refs": ["step"],
                "outcome": "failure" if failed else "success",
                "reason_code": (
                    "invalid_worker_response" if failed else "reviewed_completion"
                ),
            },
        )
    return events, parent, child


def _proof(events, child):
    state = reduce_skill_history(events)
    return proof({v["version_ref"]: v for v in state["versions"]}, events, child)


@pytest.mark.parametrize(
    "changes",
    [dict(parent_selected=False), dict(regress_parent=True), dict(duplicate=True)],
)
def test_reject_ineligible_parent_and_incomplete_windows(changes):
    events, _, child = _retired(**changes)
    with pytest.raises(ResearchGitError):
        _proof(events, child)


def test_reject_manual_retirement_and_stale_trigger():
    events, parent, child = _retired()
    _choose(events, parent, "retire")
    with pytest.raises(ResearchGitError):
        _proof(events, child)
    events, _, child = _retired()
    events.pop()
    _choose(events, child, "retire")
    with pytest.raises(ResearchGitError):
        _proof(events, child)


def test_rollback_proof_is_recomputed_and_reserved_for_guard():
    events, parent, child = _retired()
    guard = _proof(events, child)
    assert guard["observation_refs"] == [row["object_id"] for row in events[-5:]]
    _append(
        events, "rollback", version_ref=parent, reason_code=REASON, health_guard=guard
    )
    events[-1]["actor"] = {"actor_id": ACTOR}
    state = reduce_skill_history(events)
    assert state["current_ref"] == parent
    assert state["decisions"][-1]["health_guard"] == guard
    for field in guard:
        bad = deepcopy(events)
        bad[-1]["payload"]["health_guard"][field] = "forged"
        with pytest.raises(ResearchGitError):
            reduce_skill_history(bad)
    events[-1]["actor"]["actor_id"] = "human:owner"
    with pytest.raises(ResearchGitError):
        reduce_skill_history(events)


@pytest.mark.skipif(not shutil.which("git"), reason="requires Git")
def test_real_selected_worker_failures_preview_apply_and_replay(tmp_path, capsys):
    repo = _repo(tmp_path)
    library = SkillLibrary(repo)
    parent = _select(library)
    record_run(repo, "second", "execute training")
    version = library.distill(
        "second",
        skill_id="calibrate",
        domain="measurement",
        producer_id="agent:trainer",
        parent_ref=parent,
        commit=False,
    )
    child = version["version_ref"]
    for split in ("historical", "holdout"):
        trial = "child-" + split
        record_run(repo, trial, split, skill=_activation(version), seconds=2)
        library.evaluate(
            child,
            baseline_run="base-" + split,
            trial_run=trial,
            split=split,
            evaluator_id="human:reviewer",
            commit=False,
        )
    library.decide(
        "select", child, actor_id="human:owner", reason_code="validated", commit=False
    )
    repo.commit(stage="evolve", subject="Commit both validated versions")
    receipts = []
    for n in range(1, 6):
        target = repo.record(
            "evidence", {"summary": f"Meter {n} reads 1.00."}
        ).object_id
        result = _review(
            repo,
            child,
            f"check-{n}",
            target,
            f"Review meter {n}.",
            invalid=n in (1, 3, 5),
        )
        (usage,) = result["skill_usage"]
        receipts.append(usage["event_ref"])
    assert usage["status"] == "retired"
    with pytest.raises(ResearchGitError, match="clean research"):
        library.auto_rollback(child, apply=True)
    repo.commit(stage="evolve", subject="Commit the health window")
    initial = repo.status()["head"]
    preview = library.auto_rollback(child)
    assert preview["status"] == "eligible" and preview["current_ref"] is None
    assert preview["health_guard"]["observation_refs"] == receipts
    assert repo.status()["head"] == initial
    flags = [
        "skill",
        "auto-rollback",
        "--version",
        child,
        "--apply",
        "--repo",
        str(repo.path),
        "--json",
    ]
    capsys.readouterr()
    assert main(flags) == 0
    applied = json.loads(capsys.readouterr().out)
    assert applied["current_ref"] == parent and applied["status"] == "applied"
    assert repo.get(applied["event_ref"])["payload"]["previous_ref"] == receipts[-1]
    assert applied["health_guard"] == preview["health_guard"]
    replay = SkillLibrary(repo).auto_rollback(child, apply=True)
    assert replay["status"] == "already_applied" and replay["commit"] is None
    assert replay["event_ref"] == applied["event_ref"]
    assert repo.status()["head"] == applied["commit"] != initial
    with pytest.raises(ResearchGitError):
        library.decide("rollback", parent, actor_id=ACTOR, reason_code=REASON)
