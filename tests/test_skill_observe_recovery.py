"""An optional fallback must belong to the exact committed observation."""

from __future__ import annotations

import json
import shutil
from unittest.mock import Mock

import pytest

from tests.test_research_workflow import _repo
from tests.test_skill_lifecycle import _append
from tests.test_skill_rollback import _retired
from xscientist import skill_library, skill_rollback
from xscientist.research_cli import main
from xscientist.research_git import ResearchGitError
from xscientist.skill_library import SkillLibrary, _summary
from xscientist.skill_lifecycle import reduce_skill_history


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    """Use a verified event prefix and simulate only persistence and the run reader."""
    if not shutil.which("git"):
        pytest.skip("requires Git")
    repo = _repo(tmp_path)
    events, parent, child = _retired()
    pending = events.pop()
    snapshot = Mock()
    snapshot.groups = {"check-samples": events}
    snapshot.version.side_effect = lambda ref: next(
        row for row in events if row["object_id"] == ref
    )
    snapshot.measure.return_value = pending["payload"]["observation"]

    def verify(skill):
        state = reduce_skill_history(events)
        state.update(pending_runs=[], reserved_events=0, pending_order_known=True)
        return state

    def append(self, view, skill_id, domain, event, fields, *, actor_id, commit):
        assert commit
        ref = _append(events, event, **fields)
        events[-1]["actor"] = {"actor_id": actor_id}
        summary = _summary(verify(skill_id), fields["version_ref"])
        if event == "observation":
            summary.update(
                {k: fields["observation"][k] for k in ("outcome", "reason_code")}
            )
        return {
            **summary,
            "event_ref": ref,
            "event": event,
            "commit": event + "-checkpoint",
        }

    snapshot.verify.side_effect = verify
    monkeypatch.setattr(skill_library, "_Snapshot", lambda repo: snapshot)
    monkeypatch.setattr(SkillLibrary, "_append", append)
    gate = Mock()
    monkeypatch.setattr(skill_rollback, "_verify_committed", gate)
    return SkillLibrary(repo), events, parent, child, gate


def test_triggering_observation_and_retry_are_idempotent(fixture):
    library, events, parent, child, gate = fixture
    initial = len(events)
    before = library.observe(child, run_id="workflow-3", auto_rollback=True)
    assert before["auto_rollback"]["status"] == "skipped"
    assert before["current_ref"] == child and len(events) == initial
    gate.assert_not_called()
    result = library.observe(child, run_id="workflow-4", auto_rollback=True)
    assert result["current_ref"] == parent and result["status"] == "retired"
    assert result["event_ref"] == events[-2]["object_id"]
    assert result["commit"] == "observation-checkpoint"
    assert result["auto_rollback"]["status"] == "applied"
    assert result["auto_rollback"]["trigger_ref"] == result["event_ref"]
    assert result["auto_rollback"]["event_ref"] == events[-1]["object_id"]
    assert result["auto_rollback"]["commit"] == "rollback-checkpoint"
    again = library.observe(child, run_id="workflow-4", auto_rollback=True)
    assert again["event_ref"] == result["event_ref"] and again["commit"] is None
    assert again["auto_rollback"]["status"] == "already_applied"
    assert again["remaining_events"] == result["remaining_events"]
    assert len(events) == initial + 2


def test_recovery_failure_does_not_hide_receipt_or_authorize_an_older_run(fixture):
    library, events, parent, child, gate = fixture
    gate.side_effect = ResearchGitError("private-broken-cas")
    result = library.observe(child, run_id="workflow-4", auto_rollback=True)
    assert result["outcome"] == "failure" and result["current_ref"] is None
    assert result["event_ref"] == events[-1]["object_id"]
    assert result["auto_rollback"]["status"] == "blocked"
    assert "private-" not in json.dumps(result)
    gate.side_effect = None
    stale = library.observe(child, run_id="workflow-3", auto_rollback=True)
    assert stale["auto_rollback"]["reason_code"] == "not_retirement_trigger"
    assert stale["current_ref"] is None and gate.call_count == 1
    restored = library.observe(child, run_id="workflow-4", auto_rollback=True)
    assert restored["current_ref"] == parent and restored["commit"] is None
    assert restored["auto_rollback"]["trigger_ref"] == result["event_ref"]
    assert restored["auto_rollback"]["status"] == "applied"


def test_cli_cannot_mix_no_commit_and_auto_recovery(fixture, capsys):
    library, events, parent, child, gate = fixture
    initial = len(events)
    flags = [
        "skill",
        "observe",
        "--version",
        child,
        "--run",
        "workflow-4",
        "--repo",
        str(library.repo.path),
        "--json",
        "--auto-rollback",
    ]
    capsys.readouterr()
    assert main([*flags, "--no-commit"]) != 0
    assert not json.loads(capsys.readouterr().out)["ok"]
    with pytest.raises(ResearchGitError):
        library.observe(child, run_id="workflow-4", auto_rollback=1)
    gate.assert_not_called()
    assert len(events) == initial
    retired = library.observe(child, run_id="workflow-4")
    assert retired["current_ref"] is None and "auto_rollback" not in retired
    assert main(flags) == 0
    restored = json.loads(capsys.readouterr().out)
    assert restored["current_ref"] == parent and restored["commit"] is None
    assert restored["event_ref"] == retired["event_ref"]
    assert restored["auto_rollback"]["status"] == "applied"
    assert len(events) == initial + 2
