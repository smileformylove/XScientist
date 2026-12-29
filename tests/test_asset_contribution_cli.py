"""Actual ARA retrieval, counterfactual reselection and external replay."""

import json

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from tests.test_profiled_method_history import _profile
from tests.test_research_method_assets import _commit, _measurement, _repo, FRESH
from xscientist.research_cli import main
from xscientist.research_git import ResearchGitError
from xscientist.research_method_assets import record_method_outcome
from xscientist.research_transfer_study import snapshot_asset_contribution


def test_remove_and_reselect_from_same_ara_snapshot(tmp_path, capsys):
    repo = _repo(tmp_path)
    sources = [digest(i) for i in (1, 2)]
    receipts = [
        _measurement(repo, {"task_profile": _profile(s), "source_hash": s})
        for s in sources
    ]
    _commit(repo)
    for receipt in receipts:
        record_method_outcome(repo, **receipt)
    _commit(repo)
    head = repo.status()["head"]
    opts = dict(
        domain="digits",
        profiles=[_profile(FRESH)],
        metric="accuracy",
        direction="maximize",
    )
    single = snapshot_asset_contribution(repo.path, methods=["norm"], **opts)
    task = single["tasks"][0]
    assert task["selected"] == "norm"
    assert task["without"] == {"norm": "control"}
    assert set(single["learning_sources"]) == set(sources)
    with pytest.raises(ResearchGitError, match="used in an experiment"):
        snapshot_asset_contribution(
            repo.path, methods=["norm"], **{**opts, "profiles": [_profile(sources[0])]}
        )

    profiles = tmp_path / "profiles.json"
    profiles.write_text(json.dumps(opts["profiles"]))
    capsys.readouterr()
    assert (
        main(
            [
                "methods",
                "contribution-lock",
                "--repo",
                str(repo.path),
                "--domain",
                "digits",
                "--profiles",
                str(profiles),
                "--method",
                "norm",
                "--method",
                "raw",
                "--metric",
                "accuracy",
                "--direction",
                "maximize",
            ]
        )
        == 0
    )
    plan = json.loads(capsys.readouterr().out)
    assert plan["tasks"][0]["without"] == {"norm": "control", "raw": "norm"}
    assert plan["context_hash"] != single["context_hash"]
    assert repo.status()["head"] == head


def test_cli_external_protocol_rejects_overrides_and_unpinned_scores(tmp_path, capsys):
    from tests.test_research_asset_contribution import _trial

    spec, scores = _trial()
    route, values, frozen = [tmp_path / f for f in ("spec", "scores", "protocol")]
    route.write_text(json.dumps(spec))
    values.write_text(json.dumps(scores))
    lock = ["methods", "contribution-lock", "--spec", str(route)]
    assert main([*lock, "--metric", "other"]) == 2
    capsys.readouterr()
    assert main(lock) == 0
    raw = capsys.readouterr().out
    frozen.write_text(raw)
    args = [
        "methods",
        "contribution-evaluate",
        "--protocol",
        str(frozen),
        "--scores",
        str(values),
        "--protocol-hash",
    ]
    assert main([*args, json.loads(raw)["protocol_hash"]]) == 0
    assert (
        json.loads(capsys.readouterr().out)["assets"]["unused"]["selected_count"] == 0
    )
    assert main([*args, digest("other")]) == 2
