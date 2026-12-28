"""Audit-driven revisions never train on or automatically select a holdout."""

import json
import shutil
from unittest.mock import Mock, patch
import pytest
from tests import test_skill_metrics as fixtures
from tests.test_skill_metric_audit import independent_answer
from tests.test_research_workflow import _repo
from tests.test_skill_retirement import _select
from xscientist.research_git import ResearchGitError
from xscientist.research_cli import main
from xscientist.skill_library import SkillLibrary
from xscientist.skill_improvement import audit_change
from xscientist.skill_metric_audit import PROTOCOL, HOLDOUT_PROTOCOL, ERRORS


def test_revision_only_targets_errors_in_complete_treatment():
    values = dict.fromkeys(ERRORS, 0)
    report = dict(
        protocol_kind=PROTOCOL,
        status="completed",
        audit={"skill": values, "control": dict.fromkeys(ERRORS, 3)},
        checkpoint_commit="old",
        attempt_ref="a",
        selection_ref="s",
        receipt_hash="r",
        comparison_hash="c",
    )
    with pytest.raises(ResearchGitError, match="no review errors"):
        audit_change(report)
    for key in ERRORS:
        values[key] = 1
        assert audit_change(report)["fixes"] == [key]
        values[key] = 0
    for change in (dict(status="incomplete"), dict(protocol_kind=HOLDOUT_PROTOCOL)):
        with pytest.raises(ResearchGitError, match="complete metric audit"):
            audit_change({**report, **change})


@pytest.mark.skipif(not shutil.which("git"), reason="requires Git")
def test_automatic_revision_gates(tmp_path):
    repo = _repo(tmp_path)
    library = SkillLibrary(repo)
    options = dict(
        attempt_ref="a",
        out=tmp_path / "audit.jsonl",
        responder=Mock(),
        responder_id="m",
        auto_revise_audit=True,
    )
    with pytest.raises(ResearchGitError, match="metric-audit"):
        library.causal("parent", **options)
    options["task"] = "metric-audit"
    values = dict.fromkeys(ERRORS, 0)
    score = dict(status="completed", receipt_hash="pin", audit={"skill": values})
    with (
        patch("xscientist.skill_causal.evaluate_skill_causal", return_value=score),
        patch.object(
            library, "revise_from_audit", return_value={"status": "candidate"}
        ) as append,
    ):
        assert (
            library.causal("parent", **options)["revision"]["reason"]
            == "no_treatment_errors"
        )
        values["missed_defects"] = 1
        score["status"] = "incomplete"
        assert (
            library.causal("parent", **options)["revision"]["reason"]
            == "incomplete_audit"
        )
        append.assert_not_called()
        score["status"] = "completed"
        assert library.causal("parent", **options)["revision"]["status"] == "candidate"
        append.assert_called_once_with(
            "parent", receipt=options["out"], receipt_hash="pin"
        )
        append.side_effect = ResearchGitError("source changed")
        assert library.causal("parent", **options)["revision"]["status"] == "blocked"


def study_at(tmp_path, monkeypatch, ids):
    repo = _repo(tmp_path)
    monkeypatch.setattr(fixtures, "_IDS", ids)
    monkeypatch.setattr(fixtures, "_TRUE", [0, 1] * 32)
    attempt, _ = fixtures.paired_study(repo, candidate=[0, 1] * 32, baseline=[0] * 64)
    return repo, attempt


@pytest.mark.skipif(not shutil.which("git"), reason="requires Git")
def test_revision_and_disjoint_holdout_with_offline_replay(
    tmp_path, monkeypatch, capsys
):
    ids = [f"private-case-{i}" for i in range(64)]
    repo, attempt = study_at(tmp_path / "training", monkeypatch, ids)
    lib = SkillLibrary(repo)
    ref = _select(lib)
    repo.commit(stage="evolve", subject="Commit parent selection")
    training = tmp_path / "audit.jsonl"

    def train(role, prompt, request):
        correct = independent_answer(request)
        if "skill" not in request:
            return {"issue": correct}
        return {"issue": "candidate" if correct == "none" else "none"}

    result = lib.causal(
        ref,
        attempt_ref=attempt,
        responder=train,
        responder_id="train",
        blocks=8,
        out=training,
        task="metric-audit",
    )
    pin = result["receipt_hash"]
    with pytest.raises(ResearchGitError, match="hash mismatch"):
        lib.revise_from_audit(ref, receipt=training, receipt_hash="bad")
    capsys.readouterr()
    flags = ["--repo", str(repo.path), "--json"]
    assert (
        main(
            [
                "skill",
                "revise-audit",
                "--version",
                ref,
                "--receipt",
                str(training),
                "--receipt-hash",
                pin,
                *flags,
            ]
        )
        == 0
    )
    revision = json.loads(capsys.readouterr().out)
    child = revision["version_ref"]
    assert (
        revision["status"] == "candidate"
        and revision["current_ref"] == ref
        and revision["commit"]
    )
    assert revision["improvement"]["fixes"] == ["false_alarms", "missed_defects"]
    assert "private-case" not in json.dumps(revision)
    text = lib.show(child)["markdown"]
    assert (
        "Avoid false alarms" in text
        and "Before accepting" in text
        and "Locate the first" not in text
    )
    assert (
        lib.revise_from_audit(ref, receipt=training, receipt_hash=pin)["commit"] is None
    )
    blocked = Mock(side_effect=AssertionError)
    out = tmp_path / "holdout.jsonl"
    args = dict(training_receipt=training, responder_id="evaluate", out=out)
    overlap, overlap_ref = study_at(
        tmp_path / "overlap", monkeypatch, ids[:-1] + ["unique"]
    )
    with pytest.raises(ResearchGitError, match="disjoint"):
        lib.audit_holdout(
            child, study=overlap, attempt_ref=overlap_ref, responder=blocked, **args
        )
    blocked.assert_not_called()
    assert not out.exists()
    held, held_ref = study_at(
        tmp_path / "independent", monkeypatch, [f"new-{i}" for i in range(64)]
    )
    received = []

    def judge(role, prompt, request):
        received.append(request)
        return {
            "issue": independent_answer(request) if request["skill"] == text else "none"
        }

    options = ["--study", str(held.path), "--training-receipt", str(training), *flags]
    capsys.readouterr()
    with patch("xscientist.research_cli._workflow_model_responder", return_value=judge):
        assert (
            main(
                [
                    "skill",
                    "audit-holdout",
                    "--version",
                    child,
                    "--attempt",
                    held_ref,
                    "--model",
                    "evaluate",
                    "--out",
                    str(out),
                    *options,
                ]
            )
            == 0
        )
    scored = json.loads(capsys.readouterr().out)
    assert scored["protocol_kind"] == HOLDOUT_PROTOCOL and scored["disjoint_sample_ids"]
    assert scored["effect"]["mean_block_improvement"] == 0.5
    assert scored["error_delta"] == {
        "false_alarms": 0,
        "missed_defects": -4,
        "wrong_field": 0,
    }
    assert not scored["automatic_promotion_allowed"]
    assert len(received) == 16
    for i in range(0, 16, 2):
        a, b = received[i : i + 2]
        assert a.pop("skill") != b.pop("skill") and a == b
        assert "new-" not in json.dumps(a) and "issue" not in a
    assert "new-" not in out.read_text() and text not in out.read_text()
    assert (
        main(
            [
                "skill",
                "audit-holdout-replay",
                "--receipt",
                str(out),
                "--receipt-hash",
                scored["receipt_hash"],
                *options,
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out) == scored
    assert lib.show(ref)["selected"] and not lib.show(child)["selected"]
    with pytest.raises(ResearchGitError, match="hash mismatch"):
        lib.replay_audit_holdout(
            study=held,
            training_receipt=out,
            receipt=out,
            receipt_hash=scored["receipt_hash"],
        )
