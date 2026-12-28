"""Scientific candidate revisions replay an exact checkpoint and use prefix."""

import json
import shutil
from copy import deepcopy

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from ai_scientist.protocol.research_vcs import research_payload_issues
from tests.test_research_workflow import _repo
from tests.test_skill_evaluation import record_run
from tests.test_skill_evidence import verified_claim
from tests.test_skill_metrics import paired_study
from tests.test_skill_reflection import _negative
from tests.test_skill_retirement import _review, _select
from tests.test_skill_workflow import _activation
from xscientist.research_cli import main
from xscientist.research_git import ResearchGitError
from xscientist.skill_library import SkillLibrary

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="Git is required")


def _gaps(repo):
    claims = [
        repo.record("claim", {"statement": f"Private unanchored claim {i}."}).object_id
        for i in range(2)
    ]
    repo.commit(stage="review", subject="Register two unanchored claims")
    return claims


def _selected_reviews(repo, targets):
    library = SkillLibrary(repo)
    ref = _select(library)
    for i, target in enumerate(targets):
        report = _review(
            repo, ref, f"audit-{i}", target, f"Private case {i}", invalid=False
        )
        assert report["skill_usage"][0]["outcome"] == "success"
    return library, ref


def test_verified_claim_gaps_create_one_candidate_without_reselecting(tmp_path, capsys):
    repo = _repo(tmp_path)
    first, second = _gaps(repo)
    library, ref = _selected_reviews(repo, [first, second])
    before = library.outcomes(ref)
    assert before["evolution"]["review"] == ["evidence"]
    with pytest.raises(ResearchGitError, match="did not trigger"):
        library.revise_from_outcomes(ref, trigger_run_id="other", commit=False)
    child = library.revise_from_outcomes(ref, trigger_run_id="audit-1", commit=False)
    new = child["version_ref"]
    assert child["current_ref"] == ref and child["status"] == "candidate"
    assert not child["operating_available"]
    change = child["improvement"]
    assert change["method"] == "scientific_outcomes.v1"
    assert change["review"] == ["evidence"]
    assert change["next_checks"] == ["repair_evidence_chain"]
    assert change["signal_hash"] == before["signal_hash"]
    assert change["checkpoint_commit"] == before["checkpoint_commit"]
    assert change["observation_refs"] == sorted(
        c["observation_ref"] for c in before["cases"]
    )
    item = repo.get(new)
    assert (
        sorted(
            e["target"] for e in item["relations"] if e["role"] == "scientific_outcome"
        )
        == change["observation_refs"]
    )
    shown = library.show(new)
    assert "Trace each claim" in shown["markdown"]
    assert "paired baseline" not in shown["markdown"]
    assert "Private" not in json.dumps(shown)
    assert library.export("calibrate")["version_ref"] == ref
    with pytest.raises(ResearchGitError):
        library.decide(
            "select", new, actor_id="human:owner", reason_code="validated", commit=False
        )
    with pytest.raises(ResearchGitError):
        library.improve(ref, run_id="audit-1", commit=False)
    capsys.readouterr()
    assert (
        main(
            [
                "skill",
                "revise-outcomes",
                "--version",
                ref,
                "--repo",
                str(repo.path),
                "--json",
                "--no-commit",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out) == child
    # A syntactically valid, fully rehashed payload and unchanged Markdown
    # cannot replace the original snapshot signal.
    forged = deepcopy(item["payload"])
    forged["improvement"]["signal_hash"] = digest("substitution")
    forged.pop("source_hash")
    forged["source_hash"] = digest(forged)
    assert not research_payload_issues("source_snapshot", forged)
    path = repo.path / ".xscientist" / "objects" / "source_snapshot" / f"{new}.json"
    original = path.read_bytes()
    path.unlink()
    fake = repo.record(
        "source_snapshot",
        forged,
        state="completed",
        actor=item["actor"],
        relations=item["relations"],
    )
    with pytest.raises(ResearchGitError, match="scientific snapshot"):
        library.history("calibrate")
    fake.path.unlink()
    path.write_bytes(original)
    # Re-review on the original selection and retire the old claim. Neither
    # operation may change how the child was derived or require a new version.
    _review(repo, ref, "later-review", second, "New case", invalid=False)
    repo.record(
        "claim",
        {"statement": "Corrected result."},
        relations=[{"type": "supersedes", "target": first}],
    )
    repo.commit(stage="review", subject="Correct one previously reviewed claim")
    assert library.outcomes(ref)["signal_hash"] != change["signal_hash"]
    assert library.show(new)["markdown"] == shown["markdown"]
    assert library.revise_from_outcomes(ref, commit=False)["version_ref"] == new
    assert len(library.history("calibrate")["versions"]) == 2


def test_valid_terminal_negatives_do_not_trigger_revision(tmp_path):
    repo = _repo(tmp_path)
    _, evidence, attempt, _, _ = _negative(repo)
    library, ref = _selected_reviews(repo, [evidence, attempt])
    assert library.outcomes(ref)["evolution"]["review"] == []
    with pytest.raises(ResearchGitError, match="repeated adverse"):
        library.revise_from_outcomes(ref, commit=False)
    assert library.show(ref)["health"]["failures"] == 0


def test_paired_regressions_replay_after_live_data_and_checkpoint_change(tmp_path):
    repo = _repo(tmp_path)
    paired_study(repo, candidate=(0, 0, 0, 0), baseline=(0, 1, 1, 1), second_seed=11)
    targets = [item["object_id"] for item in repo.objects(kind="experiment_attempt")]
    assert len(targets) == 2
    library, ref = _selected_reviews(repo, targets)
    repo.commit(stage="review", subject="Record paired reviews")
    child = library.revise_from_outcomes(ref)
    new = child["version_ref"]
    assert child["commit"] and child["improvement"]["review"] == ["metrics"]
    assert child["improvement"]["next_checks"] == ["recheck_paired_baseline"]
    assert child["improvement"]["checkpoint_commit"] != child["commit"]
    assert "paired baseline" in library.show(new)["markdown"]
    # A changed live registry and manifest cannot replace the original measurement.
    for path in ("experiment_registry.jsonl", "00_config/data_manifest.json"):
        (repo.path / path).write_text("{}", encoding="utf-8")
    assert library.outcomes(ref)["metrics"]["lifetime"]["samples"] == 0
    assert library.show(new)["improvement"] == child["improvement"]
    # The source case cannot serve as the candidate's holdout after a rename.
    case = {"task": "Private case 0", "targets": [targets[0]]}
    record_run(repo, "leaked-baseline", case, seconds=4)
    record_run(repo, "leaked-trial", case, skill=_activation(child))
    with pytest.raises(ResearchGitError, match="contaminated"):
        library.evaluate(
            new,
            baseline_run="leaked-baseline",
            trial_run="leaked-trial",
            split="holdout",
            evaluator_id="human:auditor",
            commit=False,
        )


def test_workflow_revises_for_two_failed_independent_reruns_only(tmp_path, monkeypatch):
    from functools import partial
    from tests import test_skill_retirement

    # Supply the opt-in flag to the real workflow fixture.
    monkeypatch.setattr(
        test_skill_retirement,
        "run_research_workflow",
        partial(test_skill_retirement.run_research_workflow, auto_revise_outcomes=True),
    )
    repo = _repo(tmp_path)
    first = verified_claim(repo, tmp_path, fail=True)["claim_id"]
    second = verified_claim(repo, tmp_path, fail=True, samples=(4, 6, 8))["claim_id"]
    library = SkillLibrary(repo)
    ref = _select(library)
    skipped = {"status": "skipped", "reason_code": "revision_unavailable"}

    def review(target, run):
        report = _review(repo, ref, run, target, run, invalid=False)
        assert report["skill_usage"][0]["outcome"] == "success"
        return report["skill_improvement"]

    assert review(first, "rerun-1") == skipped
    child = review(second, "rerun-2")
    assert child["status"] == "candidate"
    assert child["improvement"]["review"] == ["reproductions"]
    assert child["improvement"]["next_checks"] == ["investigate_failed_reruns"]
    assert "failed independent rerun" in library.show(child["version_ref"])["markdown"]
    unrelated = repo.record("evidence", {"summary": "Another measurement."}).object_id
    assert review(unrelated, "other-review") == skipped
    history = library.history("calibrate")
    assert history["current_ref"] == ref and len(history["versions"]) == 2
    assert history["versions"][0]["health"]["failures"] == 0
