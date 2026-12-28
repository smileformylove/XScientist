"""Exercise the installed command paths without a model provider."""

import json

import pytest

from tests.test_research_trials import OPTIONS, _evaluate
from tests.test_research_workflow import _repo
from xscientist.research_cli import main
from xscientist.research_git import ResearchGitError
from xscientist.research_method_cli import _read_pairs


def test_rank_and_trial(tmp_path, capsys):
    repo = _repo(tmp_path)
    flags = [
        "--repo",
        str(repo.path),
        "--domain",
        OPTIONS["domain"],
        "--source-hash",
        OPTIONS["source_hash"],
        "--method",
        "scaled",
        "--method",
        "tree",
    ]
    capsys.readouterr()
    assert main(["methods", "rank", *flags]) == 0
    plan = json.loads(capsys.readouterr().out)
    path = tmp_path / "observations.json"
    path.write_text(json.dumps(_evaluate(plan["selected"])))
    assert (
        main(
            [
                "methods",
                "trial",
                *flags,
                "--quality",
                "1",
                "--decision-hash",
                plan["decision_hash"],
                "--observations",
                str(path),
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert result["review"]["status"] == "completed"
    assert result["decision"] == plan and result["gain"] == 0.5
    assert (
        repo.get(result["outcome_id"])["payload"]["metrics"]["replication_gain"]
        == -0.25
    )


def test_pair_file_cannot_have_duplicate_fields(tmp_path):
    path = tmp_path / "data.json"
    with pytest.raises(ResearchGitError):
        _read_pairs(path)
    path.write_text('{"method":"x","method":"y"}')
    with pytest.raises(ResearchGitError):
        _read_pairs(path)
