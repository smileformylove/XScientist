"""Multiple independent parent comparisons require one verifiable training recipe."""

import json
import shutil
from unittest.mock import patch

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from tests.test_skill_audit_holdout import study_at
from tests.test_skill_metric_audit import independent_answer
from tests.test_skill_retirement import _select
from xscientist.research_cli import main
from xscientist.research_git import ResearchGitError
from xscientist.skill_audit_rounds import PROTOCOL, _summary
from xscientist.skill_library import SkillLibrary


@pytest.mark.skipif(not shutil.which("git"), reason="requires Git")
def test_three_real_studies_and_tamper_rejection(tmp_path, monkeypatch, capsys):
    def study(name, shared=None):
        ids = [f"private-{name}-{i}" for i in range(64)]
        if shared:
            ids[-1] = shared
        return study_at(tmp_path / name, monkeypatch, ids)

    repo, attempt = study("training")
    lib = SkillLibrary(repo)
    parent = _select(lib)
    repo.commit(stage="evolve", subject="Select parent before review")
    train = tmp_path / "private-training.jsonl"

    def train_responder(role, prompt, request):
        return {"issue": "none" if "skill" in request else independent_answer(request)}

    revision = lib.causal(
        parent,
        attempt_ref=attempt,
        responder=train_responder,
        responder_id="private-train",
        blocks=8,
        out=train,
        task="metric-audit",
        auto_revise_audit=True,
    )
    child = revision["revision"]["version_ref"]
    candidate = lib.show(child)["markdown"]
    head = repo.status()["head"]

    def judge(role, prompt, request):
        correct = independent_answer(request)
        return {"issue": correct if request["skill"] == candidate else "none"}

    def held(name, shared=None):
        source, ref = study(name, shared)
        receipt = tmp_path / f"private-{name}.jsonl"
        result = lib.audit_holdout(
            child,
            training_receipt=train,
            study=source,
            attempt_ref=ref,
            responder=judge,
            responder_id="private-reviewer",
            out=receipt,
            blocks=8,
        )
        return source, receipt, result["receipt_hash"]

    rounds = [held(name) for name in ("first", "second", "third")]
    options = dict(training_receipt=train, rounds=rounds)
    flags = [
        "skill",
        "audit-rounds",
        "--repo",
        str(repo.path),
        "--version",
        child,
        "--training-receipt",
        str(train),
        "--json",
    ]
    for source, receipt, pin in rounds:
        flags.extend(["--round", str(source.path), str(receipt), pin])
    capsys.readouterr()
    with patch(
        "xscientist.research_cli._workflow_model_responder", side_effect=AssertionError
    ):
        report = lib.audit_rounds(child, **options)
        assert main(flags) == 0
    assert json.loads(capsys.readouterr().out) == report
    assert report["protocol_kind"] == PROTOCOL and report["round_count"] == 3
    assert report["wins"] == 3 and report["losses"] == report["ties"] == 0
    assert report["decision"] == "review_candidate"
    assert not report["automatic_promotion_allowed"]
    assert report["version_ref"] == child and report["parent_ref"] == parent
    assert report["training_receipt_hash"] == revision["receipt_hash"]
    assert [r["receipt_hash"] for r in report["rounds"]] == [r[2] for r in rounds]
    assert report["macro"]["accuracy_delta"] == 0.5
    assert report["macro"]["error_rate_delta"]["missed_defects"] == -0.5
    assert report["report_hash"] == digest(
        {k: v for k, v in report.items() if k != "report_hash"}
    )
    assert "private-" not in json.dumps(report) and candidate not in json.dumps(report)
    assert lib.show(parent)["selected"] and not lib.show(child)["selected"]
    assert repo.status()["head"] == head
    for minimum in (True, 1, 4, 17):
        with pytest.raises(ResearchGitError, match="minimum"):
            lib.audit_rounds(child, min_rounds=minimum, **options)
    with pytest.raises(ResearchGitError, match="duplicate"):
        lib.audit_rounds(child, training_receipt=train, rounds=[*rounds, rounds[0]])
    with pytest.raises(ResearchGitError, match="separate"):
        lib.audit_rounds(
            child,
            training_receipt=train,
            rounds=[*rounds, (rounds[0][0], train, revision["receipt_hash"])],
        )
    with pytest.raises(ResearchGitError, match="separate"):
        lib.audit_rounds(
            child,
            training_receipt=train,
            rounds=[*rounds, (repo, train, revision["receipt_hash"])],
        )
    overlap = held("overlap", shared="private-first-0")
    with pytest.raises(ResearchGitError, match="disjoint"):
        lib.audit_rounds(
            child, training_receipt=train, rounds=[rounds[0], overlap], min_rounds=2
        )
    receipt = rounds[0][1]
    lines = receipt.read_text().splitlines()
    lines[1] = (
        '{"issue":"candidate"}'
        if json.loads(lines[1])["issue"] != "candidate"
        else '{"issue":"none"}'
    )
    receipt.write_text("\n".join(lines) + "\n")
    with pytest.raises(ResearchGitError, match="hash mismatch"):
        lib.audit_rounds(child, **options)


def _round(case, outcome="win", *, blocks=8, model="offline", missing=False):
    from xscientist.skill_causal import _Source, _design, _report

    source = _Source(
        {
            "version_ref": "rso-" + "a" * 16,
            "holdout_checkpoint": digest(case)[7:47],
            "attempt_ref": "rso-" + digest(case)[7:23],
            "sample_count": 128,
            "comparison_hash": digest(case),
            "metric": "accuracy",
            "direction": "higher_is_better",
        },
        "child",
        [0, 1] * 64,
        {"candidate": [0, 1] * 64, "baseline": [0] * 128},
        control_markdown="parent",
    )
    issues = (["baseline", "candidate", "improvement", "conclusion"] * 2)[: blocks // 2]
    issues += ["none"] * (blocks - len(issues))
    plan, calls = _design(
        source,
        digest(model),
        {
            "issues": issues,
            "rows": list(range(128)),
            "skill_first": [False] * blocks,
        },
    )
    responses = []
    for i, request in enumerate(calls):
        active = request["skill"] == "child"
        issue = independent_answer(request)
        if (active and outcome in ("loss", "tie")) or (
            not active and outcome != "loss"
        ):
            issue = "none"
        if outcome == "trade" and i == len(calls) - 1:
            issue = "candidate"
        responses.append({"issue": issue})
    if missing:
        responses[0] = {"missing": "provider_error"}
    result = _report(source, plan, responses)
    return source, [plan, *responses, {"report_hash": digest(result)}], result


def test_one_vote_per_study_and_no_promotion_despite_positive_macro():
    reports = [_round("gain")[-1], _round("draw", "tie", blocks=16)[-1]]
    review = _summary({}, reports, 2)
    assert review["macro"]["accuracy_delta"] == 0.25
    assert review["macro"]["candidate_accuracy"] == 0.75
    assert review["macro"]["error_rate_delta"]["missed_defects"] == -0.25
    assert review["wins"] == review["ties"] == 1
    assert review["decision"] == "keep_parent"
    assert review["reason_code"] == "no_consistent_improvement"
    for entry, expected in (
        (_round("gain3", "trade"), "error_regression"),
        (_round("gain4", blocks=4), "insufficient_field_coverage"),
        (_round("loss", "loss"), "round_regression"),
    ):
        review = _summary({}, [reports[0], _round("gain2")[-1], entry[-1]], 3)
        assert review["macro"]["accuracy_delta"] > 0
        assert review["decision"] == "keep_parent" and review["reason_code"] == expected
        assert not review["automatic_promotion_allowed"]


def test_replay_rejects_mixed_models_changed_sources_and_incomplete_data(
    tmp_path, monkeypatch
):
    """Isolate receipt verification from Git. Full studies are exercised above."""
    from xscientist import skill_audit_rounds as rounds

    def make(case, **kwargs):
        source, lines, report = _round(case, **kwargs)
        path = tmp_path / f"{case}.jsonl"
        path.write_text("".join(json.dumps(line) + "\n" for line in lines))
        return source, path, report["receipt_hash"]

    first = make("first")
    snapshot = (
        {
            "checkpoint_commit": "c",
            "version_ref": first[0].pins["version_ref"],
            "training_comparison_hash": digest("training"),
        },
        None,
        None,
        set(),
        {"checkpoint_commit": "t"},
    )
    monkeypatch.setattr(rounds, "_check_rounds", lambda *args: [])
    monkeypatch.setattr(rounds, "_revision_inputs", lambda *args: snapshot)
    monkeypatch.setattr(
        rounds, "_holdout_source", lambda revision, src, ref: (src, [ref])
    )

    def review(second):
        return rounds.review(None, snapshot[0]["version_ref"], None, [first, second], 2)

    with pytest.raises(ResearchGitError, match="same model"):
        review(make("second", model="another"))
    with pytest.raises(ResearchGitError, match="complete"):
        review(make("second", missing=True))
    other = make("second")
    other[0].pins["comparison_hash"] = digest("edited")
    with pytest.raises(ResearchGitError, match="pinned sources changed"):
        review(other)
    snapshot[0]["version_ref"] = "rso-" + "b" * 16
    with pytest.raises(ResearchGitError, match="same audit candidate"):
        review(make("second"))
