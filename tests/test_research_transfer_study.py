"""All controls at a checkpoint must share a clean, frozen study view."""

import json
import pytest
from ai_scientist.protocol.canonical_json import canonical_content_hash as digest

from tests.test_research_method_assets import (
    _measurement,
    _repo,
    _commit,
    SOURCE,
    FRESH,
    SELECT,
)
from tests.test_profiled_method_history import _profile
from xscientist.research_cli import main
from xscientist.research_git import ResearchGitError
from xscientist.research_method_assets import record_method_outcome
from xscientist.research_transfer_study import (
    snapshot_transfer,
    lock_transfer_snapshots,
)


def _snapshot(repo, profiles, step=0):
    return snapshot_transfer(
        repo.path,
        methods=SELECT["methods"],
        domain=SELECT["domain"],
        profiles=profiles,
        step=step,
    )


def test_cli_pins_controlled_history_and_profiles(tmp_path, capsys):
    repo = _repo(tmp_path)
    profiles = tmp_path / "profiles"
    profiles.write_text(json.dumps([_profile(FRESH)]))
    args = [
        "methods",
        "snapshot",
        "--repo",
        str(repo.path),
        "--domain",
        SELECT["domain"],
        "--profiles",
        str(profiles),
        "--method",
        "norm",
        "--method",
        "raw",
        "--step",
    ]
    files = []
    capsys.readouterr()
    for n in range(2):
        if n:
            receipt = _measurement(repo, {"task_profile": _profile(SOURCE)})
            _commit(repo)
            record_method_outcome(repo, **receipt)
            _commit(repo)
        assert main([*args, str(n)]) == 0
        file = tmp_path / f"snapshot-{n}"
        file.write_text(capsys.readouterr().out)
        files.append(file)
    assert (
        main(
            [
                "methods",
                "lock",
                "--snapshot",
                str(files[0]),
                "--snapshot",
                str(files[1]),
            ]
        )
        == 0
    )
    protocol = json.loads(capsys.readouterr().out)
    assert protocol["checkpoints"][1]["learning_sources"] == [SOURCE]
    first, second = [json.loads(p.read_text()) for p in files]
    assert (
        second["decisions"][FRESH]["conditional"]["retrieved"][0]["source_hash"]
        == SOURCE
    )
    assert not second["decisions"][FRESH]["none"]["retrieved"]
    changed = _snapshot(repo, [_profile(FRESH, "image")], 1)
    with pytest.raises(ResearchGitError, match="snapshot"):
        lock_transfer_snapshots([first, changed])
    second["head"] = "edited"
    with pytest.raises(ResearchGitError, match="snapshot"):
        lock_transfer_snapshots([first, second])
    second["checkpoint"]["tasks"][0]["choices"]["conditional"] = ["raw"]
    del second["snapshot_hash"]
    second["snapshot_hash"] = digest(second)
    with pytest.raises(ResearchGitError, match="snapshot"):
        lock_transfer_snapshots([first, second])
    with pytest.raises(ResearchGitError, match="checkpoint zero"):
        _snapshot(repo, [_profile(FRESH)])


def test_even_secondary_dataset_exposure_is_rejected(tmp_path):
    repo = _repo(tmp_path)
    _measurement(repo, datasets=[SOURCE, FRESH])
    _commit(repo)
    with pytest.raises(ResearchGitError, match="used in an experiment"):
        _snapshot(repo, [_profile(FRESH)])
    with pytest.raises(ResearchGitError, match="duplicate"):
        _snapshot(repo, [_profile(FRESH)] * 2)
