"""Exercise committed closure and independent host reproduction receipts."""

import json
import shutil
from copy import deepcopy
from statistics import mean

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from tests.test_research_workflow import _repo
from xscientist import ResearchLifecycle
from xscientist.research_authority import require_independent_evaluator
from xscientist.research_git import (
    ResearchGitError,
    create_checkpoint,
    reproduce_checkpoint,
)
from xscientist.skill_evidence import evaluate_skill_evidence

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="Git is required")


def verified_claim(
    repo, tmp_path, *, fail=False, verifier_id="human:replicator", samples=(2, 4, 6)
):
    """Commit a reviewed mean and run a portable verifier against its actual input."""
    data = list(samples)
    expected = mean(data) + int(fail)
    verifier = (
        "import json, statistics, sys\n"
        "from pathlib import Path\n"
        "sample = json.loads(Path('samples.json').read_text())\n"
        "observed = statistics.mean(sample)\n"
        "evidence = json.loads(Path(sys.argv[1]).read_text())\n"
        "print('private measurement', observed)\n"
        "sys.exit(0 if observed == evidence['payload']['mean'] else 1)\n"
    )
    (repo.path / "samples.json").write_text(json.dumps(data), encoding="utf-8")
    (repo.path / "verify.py").write_text(verifier, encoding="utf-8")
    plan = repo.record(
        "research_plan",
        {"summary": "Calculate the sample mean.", "sample_hash": digest(data)},
    )
    attempt = repo.record(
        "experiment_attempt",
        {"status": "completed", "study_phase": "exploratory"},
        state="completed",
        relations=[{"type": "depends_on", "target": plan.object_id, "role": "plan"}],
        provenance={
            "environment_hash": repo.show()["checkpoint"]["reproduce"]["environment"][
                "content_hash"
            ],
            "code_hash": digest(verifier),
            "dataset_hashes": [digest(data)],
            "dependency_lock_hashes": [digest([])],
            "seeds": [7],
        },
    )
    evidence = repo.record(
        "evidence",
        {
            "result": "private result",
            "mean": expected,
            "measurement_hash": digest({"mean": expected}),
        },
        state="completed",
        relations=[{"type": "derived_from", "target": attempt.object_id}],
    )
    independence = require_independent_evaluator(
        repo,
        evaluator_id="human:reviewer",
        target_ids=[evidence.object_id],
        label="independent review",
    )
    review = repo.record(
        "review",
        {
            "summary": "Reviewed the reported mean.",
            "status": "verified",
            "report_hash": digest("review"),
            "independence": independence,
        },
        state="verified",
        relations=[{"type": "evaluates", "target": evidence.object_id}],
        actor={"actor_id": "human:reviewer", "authority": "independent_evaluator"},
    )
    gate = repo.record(
        "gate_decision",
        {"decision": "promote", "claim_promotion_allowed": True},
        state="verified",
        relations=[{"type": "evaluates", "target": review.object_id}],
        actor={"actor_id": "tool:gate", "authority": "deterministic_gate"},
    )
    claim = repo.record(
        "claim",
        {"statement": f"Private sample mean is {expected}."},
        state="verified",
        relations=[
            {"type": "depends_on", "target": evidence.object_id},
            {"type": "depends_on", "target": gate.object_id, "role": "gate"},
        ],
        actor={"actor_id": "agent:author", "authority": "research_agent"},
    )
    source = create_checkpoint(
        repo.path,
        stage="review",
        subject="Record the measurement and verifier",
        reproduce_command=f"python verify.py .xscientist/objects/evidence/{evidence.object_id}.json",
        include=["verify.py", "samples.json"],
    )
    run = reproduce_checkpoint(
        repo.path,
        commit=source.commit,
        destination=tmp_path / f"replica-{claim.object_id}",
        execute=True,
        timeout_seconds=15,
    )
    assert run["returncode"] == int(fail) and "private measurement" in run["stdout"]
    saved = ResearchLifecycle(repo).reproduction(
        run["receipt"],
        reproduces=[attempt.object_id, claim.object_id],
        verifier_id=verifier_id,
        verified=not fail,
    )
    return {
        "claim_id": claim.object_id,
        "evidence_id": evidence.object_id,
        "attempt_id": attempt.object_id,
        "review_id": review.object_id,
        "gate_id": gate.object_id,
        "source_commit": source.commit,
        "reproduction_id": saved["reproduction"].object_id,
        "head": saved["checkpoint"].commit,
    }


@pytest.mark.parametrize(("fail", "status"), [(False, "verified"), (True, "failed")])
def test_verified_host_results_use_only_direct_committed_targets(
    tmp_path, fail, status
):
    repo = _repo(tmp_path)
    ids = verified_claim(repo, tmp_path, fail=fail)
    claim = ids["claim_id"]
    receipt = repo.get(ids["reproduction_id"])
    assert receipt["state"] == status
    assert receipt["actor"]["authority"] == "independent_evaluator"
    assert receipt["payload"]["receipt"]["returncode"] == int(fail)
    pending = repo.record("claim", {"statement": "Private uncommitted."}).object_id
    before = repo.objects()
    report = evaluate_skill_evidence(
        repo,
        head=ids["head"],
        target_refs=[ids["attempt_id"], claim, ids["evidence_id"], pending, claim],
    )
    [rerun] = report["reproductions"]
    [evidence] = report["evidence"]
    assert rerun["status"] == status
    assert rerun["source_refs"] == [ids["reproduction_id"]]
    assert rerun["subject_ref"] == evidence["subject_ref"] == claim
    assert evidence["status"] == "verified"
    assert evidence["trace_complete"] and evidence["replay_ready"]
    assert {
        ids["evidence_id"],
        ids["attempt_id"],
        ids["gate_id"],
        ids["review_id"],
    } <= set(evidence["source_refs"])
    assert "private" not in json.dumps(report).lower()
    assert str(repo.path) not in json.dumps(report)
    previous = evaluate_skill_evidence(
        repo, head=ids["source_commit"], target_refs=[claim]
    )
    [missing] = previous["reproductions"]
    assert missing["status"] == "unverified" and not missing["source_refs"]
    assert missing["unit_hash"] == rerun["unit_hash"]
    assert previous["evidence"] == report["evidence"]
    assert repo.objects() == before
    if fail:
        with pytest.raises(ResearchGitError, match="independent"):
            ResearchLifecycle(repo).reproduction(
                receipt["payload"]["receipt"],
                reproduces=[claim],
                verifier_id="human:author",
                verified=False,
            )


def test_unauthenticated_failure_and_self_review_are_not_independent(tmp_path):
    repo = _repo(tmp_path)
    ids = verified_claim(repo, tmp_path, fail=True, verifier_id=None)
    claim = ids["claim_id"]
    original = repo.get(ids["reproduction_id"])
    assert original["actor"]["authority"] == "recorder"
    initial = evaluate_skill_evidence(repo, head=ids["head"], target_refs=[claim])
    assert initial["reproductions"][0]["status"] == "unverified"

    # Copy the full failed receipt and recompute a superficially valid
    # independence stamp while switching the producer's role prefix.
    actor = "human:author"
    independence = require_independent_evaluator(
        repo,
        evaluator_id="human:replicator",
        target_ids=[claim, ids["attempt_id"]],
        label="test",
    )
    independence.update(evaluator_id=actor, evaluator_principal="author")
    independence["receipt_hash"] = digest(
        {k: v for k, v in independence.items() if k != "receipt_hash"}
    )
    fake = repo.record(
        "reproduction",
        {**original["payload"], "independence": independence},
        relations=original["relations"],
        state="failed",
        actor={"actor_id": actor, "authority": "independent_evaluator"},
    )
    head = repo.commit(stage="review", subject="Record forged independence").commit
    [checked] = evaluate_skill_evidence(repo, head=head, target_refs=[claim])[
        "reproductions"
    ]
    assert checked["status"] == "unverified"
    assert fake.object_id in checked["source_refs"]


def test_receipt_projections_cannot_override_execution_and_repeated_targets_do_not_vote(
    tmp_path,
):
    repo = _repo(tmp_path)
    ids = verified_claim(repo, tmp_path)
    claim = ids["claim_id"]
    original = repo.get(ids["reproduction_id"])
    payload = deepcopy(original["payload"])
    payload["returncode"] = 1
    forged = repo.record(
        "reproduction",
        payload,
        state="verified",
        relations=original["relations"],
        actor=original["actor"],
    )
    cloned = repo.record(
        "claim",
        {"statement": "Another proposition from the same measurement."},
        state="verified",
        relations=repo.get(claim)["relations"],
        actor=repo.get(claim)["actor"],
    )
    unrelated = repo.record("claim", {"statement": "No anchor."})
    head = repo.commit(
        stage="review", subject="Record a conflicting projection and other targets"
    ).commit
    report = evaluate_skill_evidence(
        repo, head=head, target_refs=[claim, cloned.object_id, unrelated.object_id]
    )
    results = {row["subject_ref"]: row for row in report["reproductions"]}
    assert results[claim]["status"] == "unverified"
    assert forged.object_id in results[claim]["source_refs"]
    assert results[cloned.object_id]["status"] == "unverified"
    assert not results[cloned.object_id]["source_refs"]
    rows = {row["subject_ref"]: row for row in report["evidence"]}
    assert rows[claim]["status"] == rows[cloned.object_id]["status"] == "verified"
    assert rows[claim]["unit_hash"] == rows[cloned.object_id]["unit_hash"]
    assert rows[unrelated.object_id]["status"] == "deficient"
    assert "claim_without_evidence" in rows[unrelated.object_id]["blocker_codes"]


@pytest.mark.parametrize(
    "refs", ["rso-1234567890abcdef", ["HEAD"], [None], ["rso-123"]]
)
def test_require_full_target_ids(refs):
    with pytest.raises(ResearchGitError, match="exact"):
        evaluate_skill_evidence(None, head="HEAD", target_refs=refs)
