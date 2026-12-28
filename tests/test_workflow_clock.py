"""Host-only run timing is optional, immutable and safe to retry."""

from copy import deepcopy
import json
import shutil

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash
from ai_scientist.protocol.research_vcs import research_payload_issues
from tests.test_research_workflow import _repo
from xscientist import research_cli, research_run
from xscientist.research_git import ResearchGitError
from xscientist.research_run import ResearchRunLedger

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="Git is required")


def test_steps_capture_only_the_host_receipt_clock_and_keep_retries_idempotent(
    tmp_path, monkeypatch
):
    repo = _repo(tmp_path)
    plain = ResearchRunLedger(repo).append("legacy", "plan", "plan", "completed", {})
    assert "clock" not in plain["payload"]
    with pytest.raises(ResearchGitError):
        ResearchRunLedger(repo, record_clock=1)
    ticks = iter([10**16, 10**16 + 1, 10**16 - 1])
    monkeypatch.setattr(research_run, "monotonic_ns", lambda: next(ticks))
    ledger = ResearchRunLedger(repo, record_clock=True)
    one = ledger.append("clocked", "plan", "plan", "completed", {})
    repeated = ledger.append("clocked", "plan", "plan", "completed", {}, sequence=0)
    assert repeated["object_id"] == one["object_id"]
    plain_ledger = ResearchRunLedger(repo)
    assert (
        plain_ledger.append("clocked", "plan", "plan", "completed", {}, sequence=0)[
            "object_id"
        ]
        == one["object_id"]
    )
    with pytest.raises(ResearchGitError, match="untimed"):
        plain_ledger.append("clocked", "unclocked", "inspect", "completed", {})
    two = ledger.append("clocked", "read", "inspect", "completed", {})
    assert one["payload"]["clock"] == {
        "clock_id": ledger.clock_id,
        "monotonic_ns": str(10**16),
    }
    assert two["payload"]["clock"]["monotonic_ns"] == str(10**16 + 1)
    with pytest.raises(ResearchGitError, match="clock"):
        ledger.append("clocked", "stop", "stop", "completed", {})
    changed = deepcopy(two["payload"])
    changed["clock"]["monotonic_ns"] = str(10**16 + 2)
    assert "research run step_hash mismatch" in research_payload_issues(
        "research_run", changed, two["semantic_profile"]
    )
    changed["clock"]["monotonic_ns"] = True
    changed.pop("step_hash")
    changed["step_hash"] = canonical_content_hash(changed)
    assert research_payload_issues("research_run", changed, two["semantic_profile"])


@pytest.mark.parametrize("enabled", [True, False])
def test_workflow_clock_is_not_disclosed_to_agent(
    tmp_path, monkeypatch, capsys, enabled
):
    repo = _repo(tmp_path)
    target = repo.record("evidence", {"summary": "A reference for review."})
    requests = []

    def respond(role, prompt, request):
        requests.append(request)
        return {"action": "wait", "reason": "Needs further observation."}

    monkeypatch.setattr(
        research_cli, "_workflow_model_responder", lambda model: respond
    )
    args = [
        "workflow",
        "run",
        "clocked",
        "--target",
        target.object_id,
        "--repo",
        str(repo.path),
        "--model",
        "mock",
        "--task",
        "Review the reference.",
        "--json",
    ]
    assert research_cli.main(args + (["--record-clock"] if enabled else [])) == 3
    report = json.loads(capsys.readouterr().out)
    assert len(requests) == 1 and "monotonic_ns" not in json.dumps(requests)
    rows = ResearchRunLedger(repo).history("clocked")
    assert len(rows) == 3
    assert all(("clock" in row["payload"]) == enabled for row in rows)
    assert ("clock" in report) == enabled
    if enabled:
        clock = report["clock"]
        assert clock["clock_id"] == rows[0]["payload"]["clock"]["clock_id"]
        assert clock["events"] == [
            {
                "step_ref": row["object_id"],
                "monotonic_ns": row["payload"]["clock"]["monotonic_ns"],
            }
            for row in rows
        ]
        assert "raw" not in json.dumps(clock)
        assert "monotonic_ns" not in json.dumps(repo.objects(kind="research_action"))
