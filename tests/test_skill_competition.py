"""Sibling audit reviews must bind the same actual randomized challenges."""

import json
import shutil
from unittest.mock import patch

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from tests import test_skill_metrics as fixtures
from tests.test_skill_audit_holdout import study_at
from tests.test_skill_metric_audit import independent_answer
from tests.test_skill_retirement import _select
from xscientist.research_cli import main
from xscientist.research_git import ResearchGitError
from xscientist.skill_competition import _rank
from xscientist.skill_library import SkillLibrary


@pytest.mark.skipif(not shutil.which("git"), reason="requires Git")
def test_matched_sibling_review_with_real_studies(tmp_path, monkeypatch, capsys):
    def study(name):
        plan, draft = fixtures._multi_task_plan()
        dataset = "private-" + name
        for task in plan["tasks"][:2]:
            task["dataset"] = dataset
        record = fixtures.build_experiment_record
        with (
            patch.object(fixtures, "_multi_task_plan", return_value=(plan, draft)),
            patch.object(
                fixtures,
                "build_experiment_record",
                side_effect=lambda **kwargs: record(**{**kwargs, "dataset": dataset}),
            ),
        ):
            return study_at(
                tmp_path / name, monkeypatch, [f"{dataset}-{i}" for i in range(64)]
            )

    repo, attempt = study("training")
    lib = SkillLibrary(repo)
    parent = _select(lib)
    repo.commit(stage="evolve", subject="Select parent before review")
    train = tmp_path / "training.jsonl"

    def respond(role, prompt, request):
        correct = independent_answer(request)
        return {"issue": "candidate" if correct == "none" else "none"}

    audit = lib.causal(
        parent,
        attempt_ref=attempt,
        responder=respond,
        responder_id="train",
        blocks=8,
        out=train,
        task="metric-audit",
        auto_revise_audit=True,
    )
    child = audit["revision"]["version_ref"]
    option = dict(receipt=train, receipt_hash=audit["receipt_hash"])
    sibling = lib.revise_from_audit(parent, fixes=["false_alarms"], **option)[
        "version_ref"
    ]
    assert child != sibling
    assert lib.revise_from_audit(parent, **option)["commit"] is None
    with pytest.raises(ResearchGitError, match="distinct fixes"):
        lib.revise_from_audit(parent, fixes=["wrong_field"], **option)
    text = lib.show(child)["markdown"]
    head = repo.status()["head"]

    def judge(role, prompt, request):
        return {
            "issue": independent_answer(request) if request["skill"] == text else "none"
        }

    entries = []
    options = dict(training_receipt=train, responder_id="private-judge")
    flags = [
        "skill",
        "audit-competition",
        "--repo",
        str(repo.path),
        "--json",
        "--model",
        options["responder_id"],
        "--training-receipt",
        str(train),
        "--min-rounds",
        "2",
    ]
    for domain in ("first", "second"):
        holdout, ref = study(domain)
        match = {}
        for version in (child, sibling):
            out = tmp_path / f"{version}-{domain}.jsonl"
            report = lib.audit_holdout(
                version,
                study=holdout,
                attempt_ref=ref,
                responder=judge,
                out=out,
                **options,
                **match,
            )
            pin = report["receipt_hash"]
            entries.append((version, domain, holdout, out, pin))
            flags.extend(["--entry", version, domain, str(holdout.path), str(out), pin])
            match = dict(match_receipt=out, match_receipt_hash=pin)

    capsys.readouterr()
    with patch(
        "xscientist.research_cli._workflow_model_responder", side_effect=AssertionError
    ):
        assert main(flags) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["winner_ref"] == child
    assert result["ranking"] == [child, sibling]
    assert result["automatic_promotion_allowed"] is False
    assert result["report_hash"] == digest(
        {k: v for k, v in result.items() if k != "report_hash"}
    )
    assert "private-" not in json.dumps(result)
    assert (
        lib.audit_competition(entries=entries[::-1], min_rounds=2, **options) == result
    )
    with pytest.raises(ResearchGitError, match="duplicate"):
        lib.audit_competition(entries=entries + [entries[-1]], min_rounds=2, **options)
    assert repo.status()["head"] == head


def test_decline_unmatched_ties_and_inconsistent_winners():
    def row(ref, accuracy, design="A", decision="review_candidate"):
        return dict(
            version_ref=ref,
            domain_macro={"candidate_accuracy": accuracy},
            matched_design_hash=design,
            audit={"decision": decision},
        )

    assert _rank([row("B", 0.7), row("A", 0.7)]) == (["A", "B"], None, "tied_accuracy")
    assert _rank([row("A", 0.8), row("B", 0.7, "B")]) == ([], None, "unpaired_rounds")
    assert _rank([row("A", 0.8, decision="keep_parent"), row("B", 0.7)])[1] is None


def test_reject_role_alias_of_experiment_author_before_scoring():
    from unittest.mock import Mock
    from xscientist.skill_competition import _binding

    study = Mock()
    study.get.return_value = {"payload": {"producer_id": "human:agent:REVIEWER:Author"}}
    with pytest.raises(ResearchGitError, match="independent"):
        _binding(study, {"attempt_ref": "ref"}, "domain", "author", "model")


def test_match_requires_exact_verified_sibling_before_any_calls(tmp_path):
    from unittest.mock import Mock

    from xscientist.skill_audit_holdout import evaluate

    repo = Mock()
    study = Mock(path=tmp_path / "study")
    responder = Mock(side_effect=AssertionError)
    options = dict(
        repo=repo,
        child="child",
        training_receipt="train",
        study=study,
        attempt_ref="attempt",
        responder=responder,
        responder_id="m",
        out=tmp_path / "out",
        blocks=8,
        match_receipt=tmp_path / "missing",
    )
    with pytest.raises(ResearchGitError, match="both"):
        evaluate(**options)
    with pytest.raises(ResearchGitError):
        evaluate(**options, match_receipt_hash=digest("bad"))
    responder.assert_not_called()
    assert not options["out"].exists()
