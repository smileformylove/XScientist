"""Derive a common reviewed procedure and count variations per independent task."""

from __future__ import annotations

import shutil
from dataclasses import replace

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash
from tests.test_research_workflow import _repo
from tests.test_skill_distill import _action, _stop, reviewed_run
from tests.test_skill_evaluation import record_run
from xscientist import skill_distill
from xscientist.research_actions import ResearchActionLedger
from xscientist.research_git import ResearchGitError
from xscientist.research_run import ResearchRunLedger
from xscientist.skill_distill import distill_skill, distill_skills

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="Git is required")
_LABELS = {"skill_id": "review-samples", "domain": "measurement"}


def _plan(repo, name, *, refs=()):
    return ResearchRunLedger(repo).append(
        name,
        "plan",
        "plan",
        "completed",
        {"case": name},
        context_refs=refs,
    )


def test_reconstructs_nonuniform_branches_and_keeps_only_shared_order(tmp_path):
    repo = _repo(tmp_path)
    # The first two paths have both actions in opposite order. A pairwise
    # alignment can discard inspect before it sees the third path.
    record_run(repo, "a", "private alpha", extra=True)
    _plan(repo, "b")
    _action(repo, "b", "execute")
    inspect = _action(repo, "b", "inspect")
    _action(repo, "b", "judge", refs=[inspect["object_id"]])
    _stop(repo, "b")
    reviewed_run(repo, "c", input_value={"path": "/tmp/private-canary"})
    record_run(repo, "d", "private delta", extra=True)
    ids = ["a", "b", "c", "d"]
    before = repo.status()
    result = distill_skills(repo, ["b", "d", "c", "a"], **_LABELS)
    assert distill_skills(repo, ids, **_LABELS) == result
    assert repo.status() == before
    assert result["source_run_ids"] == ids
    steps = [row for name in ids for row in ResearchRunLedger(repo).history(name)]
    assert result["step_refs"] == [row["object_id"] for row in steps]
    assert result["run_snapshot_hash"] == canonical_content_hash(result["step_refs"])
    assert result["action_refs"] == [
        row["payload"]["action_ref"] for row in steps if row["payload"]["action_ref"]
    ]
    assert result["input_hashes"] == sorted(
        {row["payload"]["input_hash"] for row in steps}
    )
    assert result["induction"] == {
        "method": "ordered_common_steps.v1",
        "run_count": 4,
        "shared_steps": ["plan", "inspect", "judge"],
        "branches": [
            {"after_step": 1, "steps": ["execute"], "support": 1, "run_indices": [1]},
            {
                "after_step": 2,
                "steps": ["execute"],
                "support": 2,
                "run_indices": [0, 3],
            },
        ],
        "repairs": [],
    }
    assert result["skill_type"] == "procedure_template"
    text = result["markdown"]
    assert text.count("Compare each observation") == 1 and "action inputs" not in text
    assert all(secret not in text for secret in ("private", "/tmp/", "rso-", "sha256:"))


def test_failure_support_only_includes_proven_recoveries(tmp_path):
    repo = _repo(tmp_path)
    reviewed_run(repo, "clean")
    _plan(repo, "timeout")
    failed = _action(repo, "timeout", "inspect", status="timed_out")
    ledger = ResearchActionLedger(repo)
    original = repo.get(failed["payload"]["action_ref"])["payload"]
    ledger.begin("timeout-inspect", "inspect", original["input_hash"], retry=True)
    done = ledger.finish("timeout-inspect", "completed", {"result": "private-canary"})
    retry = ResearchRunLedger(repo).append(
        "timeout",
        "rechecked",
        "inspect",
        "completed",
        original["input_hash"],
        action_ref=done["object_id"],
        output_value=done["payload"]["output_hash"],
    )
    _action(repo, "timeout", "judge", refs=[retry["object_id"]])
    _stop(repo, "timeout")
    normalized = distill_skills(repo, ["timeout", "clean"], **_LABELS)
    assert normalized["skill_type"] == "repair_strategy"
    assert normalized["induction"]["repairs"] == [
        {"step": "inspect", "condition": "timed_out", "support": 1, "run_indices": [1]}
    ]
    assert normalized["induction"]["branches"] == []
    text = normalized["markdown"]
    assert "If a source inspection timed out" in text and "remaining budget" in text
    assert "If an inspection fails" not in text and "interrupted" not in text
    assert "private-canary" not in text and "Pause if" in text
    _plan(repo, "failed")
    _action(repo, "failed", "inspect", status="failed")
    _action(repo, "failed", "judge")
    _stop(repo, "failed")
    with pytest.raises(ResearchGitError, match="unresolved"):
        distill_skills(repo, ["failed", "clean", "timeout"], **_LABELS)


def test_rejects_shared_control_steps_duplicate_tasks_or_unreviewed_work(tmp_path):
    repo = _repo(tmp_path)
    reviewed_run(repo, "primary")
    reviewed_run(repo, "same-case")
    record_run(repo, "different", "other case")
    record_run(repo, "missing-review", "another case", extra=True, judge=False)
    for name, error in (
        ("same-case", "distinct completed plan inputs"),
        ("different", "substantive"),
        ("missing-review", "judge"),
    ):
        with pytest.raises(ResearchGitError, match=error):
            distill_skills(repo, ["primary", name], **_LABELS)


def test_individually_valid_runs_cannot_reuse_a_receipt_or_depend_on_each_other(
    tmp_path,
):
    repo = _repo(tmp_path)
    _, inspected, _, _ = reviewed_run(repo, "original")
    original = inspected["payload"]
    _plan(repo, "duplicate")
    reused = ResearchRunLedger(repo).append(
        "duplicate",
        "duplicate",
        "inspect",
        "completed",
        original["input_hash"],
        action_ref=original["action_ref"],
        output_value=original["output_hash"],
    )
    _action(repo, "duplicate", "judge", refs=[reused["object_id"]])
    _stop(repo, "duplicate")
    _plan(repo, "linked", refs=[inspected["object_id"]])
    linked = _action(repo, "linked", "inspect")
    _action(repo, "linked", "judge", refs=[linked["object_id"]])
    _stop(repo, "linked")
    for name in ("duplicate", "linked"):
        assert (
            distill_skill(repo, name, **_LABELS)["skill_type"] == "procedure_template"
        )
        with pytest.raises(ResearchGitError, match="independent"):
            distill_skills(repo, ["original", name], **_LABELS)


@pytest.mark.parametrize(
    "ids",
    [
        ["one"],
        ["again", "again"],
        "ab",
        ["one", "two "],
        ["one", None],
        [str(i) for i in range(9)],
    ],
)
def test_validates_run_list_before_opening_the_store(ids):
    with pytest.raises(ResearchGitError, match="distinct run IDs"):
        distill_skills(None, ids, **_LABELS)


def test_aggregate_step_bound_uses_all_runs(tmp_path, monkeypatch):
    repo = _repo(tmp_path)
    reviewed_run(repo, "training")
    trace = skill_distill._validated_trace(repo, "training", **_LABELS)

    def expanded(_repo, name, **_):
        steps = [f"{name}-{n}" for n in range(65)]
        return replace(
            trace, case_hash=name, manifest={**trace.manifest, "step_refs": steps}
        )

    monkeypatch.setattr(skill_distill, "_validated_trace", expanded)
    with pytest.raises(ResearchGitError, match="128"):
        distill_skills(repo, ["one", "two"], **_LABELS)
