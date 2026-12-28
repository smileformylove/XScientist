"""An independent failed rerun can be counted without satisfying a verification gate."""

import shutil

import pytest

from tests.test_research_workflow import _repo
from xscientist.research_closure import (
    _failed_computational_rerun,
    _receipt_integrity_issues,
)
from xscientist.research_git import (
    ResearchGitError,
    create_checkpoint,
    reproduce_checkpoint,
)
from xscientist.research_lifecycle import ResearchLifecycle


@pytest.mark.skipif(shutil.which("git") is None, reason="Git is required")
def test_record_an_independent_failed_execution_without_verifying_the_claim(tmp_path):
    repo = _repo(tmp_path)
    claim = repo.record(
        "claim",
        {"statement": "The result can be reproduced."},
        actor={"actor_id": "agent:author", "authority": "research_agent"},
    ).object_id
    (repo.path / ".xscientist" / "recheck.py").write_text("raise SystemExit(1)\n")
    source = create_checkpoint(
        repo.path,
        stage="review",
        subject="Run the failing check",
        reproduce_command="python .xscientist/recheck.py",
    )
    receipt = reproduce_checkpoint(
        repo.path,
        commit=source.commit,
        execute=True,
        destination=tmp_path / "isolated",
        timeout_seconds=10,
    )["receipt"]
    assert _failed_computational_rerun(receipt)
    for changes in (
        {"objects_complete": False},
        {"executed": False},
        {"timed_out": True},
        {"returncode": 0},
        {"returncode": True},
        {"returncode": None},
        {"verdict": "passed"},
        {"reproduction_level": "inspection"},
        {"schema_version": "xscientist.reproduction-receipt.v1"},
    ):
        assert not _failed_computational_rerun({**receipt, **changes})
    lifecycle = ResearchLifecycle(repo)
    with pytest.raises(ResearchGitError, match="independent"):
        lifecycle.reproduction(receipt, reproduces=[claim], verifier_id="agent:author")
    with pytest.raises(ResearchGitError, match="successful"):
        lifecycle.reproduction(
            receipt, reproduces=[claim], verifier_id="human:reader", verified=True
        )
    plain = lifecycle.reproduction(receipt, reproduces=[claim], commit=False)[
        "reproduction"
    ]
    assert repo.get(plain.object_id)["actor"]["authority"] == "recorder"
    result = lifecycle.reproduction(
        receipt, reproduces=[claim], verifier_id="human:reader"
    )
    record = repo.get(result["reproduction"].object_id)
    assert record["state"] == "failed"
    assert record["actor"]["authority"] == "independent_evaluator"
    assert not record["payload"]["independence"]["identity_verified"]
    options = dict(
        repo=repo.path,
        objects={claim: repo.get(claim)},
        reproduction_target_ids={claim},
        expected_claim_binding=result["receipt"]["target_binding"]["claim_closures"][0],
        producer_ids={"agent:author"},
    )
    assert not _receipt_integrity_issues(record, allow_failed=True, **options)
    assert _receipt_integrity_issues(record, **options)
    assert _receipt_integrity_issues(
        repo.get(plain.object_id), allow_failed=True, **options
    )
    audit = repo.audit(level="verify")
    assert not audit["complete"]
    assert "missing_verified_reproduction" in audit["claims"][0]["missing"]
