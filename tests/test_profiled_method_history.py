"""A training profile travels with the measured ARA evidence."""

import pytest

from tests.test_research_method_assets import (
    SOURCE,
    FRESH,
    SELECT,
    _commit,
    _measurement,
    _repo,
)
from xscientist.research_method_assets import method_history, record_method_outcome
from xscientist.research_task_profile import build_task_profile
from xscientist.research_git import ResearchGitError


def _profile(source=SOURCE, modality="video"):
    return build_task_profile(
        [[2, 1], [4, 3]],
        [0, 1],
        source_hash=source,
        modality=modality,
        baseline="control",
    )


def test_replayed_profile_only_for_committed_matching_measurements(tmp_path):
    repo = _repo(tmp_path)
    first, other, invalid = [
        _measurement(repo, {"task_profile": p})
        for p in (_profile(), _profile(modality="image"), _profile(FRESH))
    ]
    _commit(repo)
    with pytest.raises(ResearchGitError):
        record_method_outcome(repo, **invalid)
    record_method_outcome(repo, **first)
    assert not method_history(repo, include_profiles=True, **SELECT)
    _commit(repo)
    with pytest.raises(ResearchGitError, match="conflicting profiles"):
        record_method_outcome(repo, **other)
    history = method_history(repo, include_profiles=True, **SELECT)
    assert history == [{**method_history(repo, **SELECT)[0], "profile": _profile()}]
    assert not method_history(
        repo, include_profiles=True, **{**SELECT, "source_hash": SOURCE}
    )


def test_legacy_evidence_is_not_assigned_a_profile(tmp_path):
    repo = _repo(tmp_path)
    old = _measurement(repo)
    _commit(repo)
    record_method_outcome(repo, **old)
    _commit(repo)
    assert method_history(repo, include_profiles=True, **SELECT)[0]["profile"] is None
    with pytest.raises(ResearchGitError):
        method_history(repo, include_profiles=1, **SELECT)
