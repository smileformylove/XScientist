"""Induction provenance must survive review and a fresh read of Research Git."""

from copy import deepcopy
import json
import shutil

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash
from ai_scientist.protocol.research_vcs import research_payload_issues
from tests.test_research_workflow import _repo
from tests.test_skill_evaluation import record_run
from xscientist import SkillLibrary, research_cli
from xscientist.research_git import ResearchGitError

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="Git is required")


def test_cli_multiple_runs_all_bind_backtests_and_support(tmp_path, capsys):
    repo = _repo(tmp_path)
    a = record_run(repo, "first", "first example")
    b = record_run(repo, "second", "second example", extra=True)
    assert (
        research_cli.main(
            [
                "skill",
                "distill",
                "--skill",
                "measure",
                "--domain",
                "samples",
                "--run",
                "second",
                "--run",
                "first",
                "--producer",
                "agent:trainer",
                "--repo",
                str(repo.path),
                "--json",
                "--no-commit",
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert result["source_run_ids"] == ["first", "second"]
    assert result["induction"]["shared_steps"] == ["plan", "execute", "judge"]
    assert result["induction"]["branches"] == [
        {"after_step": 1, "steps": ["inspect"], "support": 1, "run_indices": [1]}
    ]
    library = SkillLibrary(repo)
    version = library.history("measure")["versions"][0]
    refs = [item["object_id"] for item in a + b]
    assert version["step_refs"] == refs
    assert version["induction"] == result["induction"]
    ref = version["version_ref"]
    assert library.show(ref)["induction"] == result["induction"]
    row = repo.get(ref)["payload"]
    for change in ({"support": 2}, {"after_step": 7}, {"run_indices": [2]}):
        invalid = deepcopy(row)
        invalid["induction"]["branches"][0].update(change)
        invalid.pop("source_hash")
        invalid["source_hash"] = canonical_content_hash(invalid)
        assert research_payload_issues("source_snapshot", invalid)
    activation = {
        "skill_id": "measure",
        "skill_artifact_hash": version["skill_artifact_hash"],
        "use": "activated",
    }
    for case, outcome in (("second example", "seen"), ("new example", "fresh")):
        record_run(repo, outcome + "-base", case, seconds=4)
        record_run(repo, outcome + "-trial", case, skill=activation)
        args = dict(
            baseline_run=outcome + "-base",
            trial_run=outcome + "-trial",
            split="historical",
            evaluator_id="agent:auditor",
            commit=False,
        )
        if outcome == "seen":
            with pytest.raises(ResearchGitError, match="disjoint"):
                library.evaluate(ref, **args)
        else:
            assert library.evaluate(ref, **args)["evaluation"]["backtest"]["passed"]
    assert library.history("measure")["versions"][0]["historical_verified"]


def test_an_invented_branch_is_rejected_even_with_a_fresh_source_hash(tmp_path):
    repo = _repo(tmp_path)
    record_run(repo, "a", "first")
    record_run(repo, "b", "second", extra=True)
    library = SkillLibrary(repo)
    result = library.distill(
        ["a", "b"],
        skill_id="measure",
        domain="samples",
        producer_id="agent:trainer",
        commit=False,
    )
    version = repo.get(result["version_ref"])
    row = version["payload"]
    # Replace only the uncommitted record in this disposable repository.
    source = repo.path / ".xscientist" / "objects" / "source_snapshot"
    (source / (version["object_id"] + ".json")).unlink()
    row["induction"]["branches"][0]["run_indices"] = [0]
    row.pop("source_hash")
    row["source_hash"] = canonical_content_hash(row)
    repo.record(
        "source_snapshot",
        row,
        state="completed",
        actor=version["actor"],
        relations=version["relations"],
    )
    with pytest.raises(ResearchGitError, match="source run"):
        library.history("measure")
