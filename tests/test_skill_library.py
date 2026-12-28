"""Research Git transactions, immutable skill pins and local CAS reads."""

import hashlib
import json
import shutil

import pytest

from tests.test_research_workflow import _repo
from tests.test_skill_distill import reviewed_run
from xscientist import ResearchRepository, SkillLibrary, research_cli, skill_library
from xscientist.research_git import ResearchGitError

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="Git is required")


@pytest.fixture()
def library(tmp_path):
    repo = _repo(tmp_path)
    reviewed_run(repo)
    return SkillLibrary(repo)


def _distill(library, **options):
    return library.distill(
        "review",
        skill_id="calibrate",
        domain="measurement",
        producer_id="agent:trainer",
        **options,
    )


def test_checkpoint_and_deleted_retirement_are_visible(library, capsys):
    repo = library.repo
    with pytest.raises(ResearchGitError, match="clean research worktree"):
        _distill(library)
    assert library.list_skills() == {"skills": []}
    repo.commit(stage="review", subject="review source")
    version = _distill(library)
    ref = version["version_ref"]
    subdir = repo.path / "notebooks"
    subdir.mkdir()
    nested = SkillLibrary(ResearchRepository(subdir))
    assert nested.show(ref)["version_ref"] == ref
    assert version["commit"] == repo.status()["head"]
    assert not repo.status()["eligible_changes"]
    capsys.readouterr()
    assert (
        research_cli.main(["skill", "show", "--repo", str(repo.path), "--version", ref])
        == 0
    )
    data = capsys.readouterr().out.encode("utf-8")
    assert (
        "sha256:" + hashlib.sha256(data).hexdigest() == version["skill_artifact_hash"]
    )
    retired = library.decide(
        "retire", ref, actor_id="human:owner", reason_code="obsolete"
    )
    assert retired["commit"] == repo.status()["head"] != version["commit"]
    assert library.history("calibrate")["versions"][0]["status"] == "retired"
    path = (
        repo.path
        / ".xscientist"
        / "objects"
        / "source_snapshot"
        / (retired["event_ref"] + ".json")
    )
    path.unlink()
    with pytest.raises(ResearchGitError, match="deleted"):
        library.history("calibrate")


def test_duplicate_templates_and_stale_parent_leave_history_intact(library):
    ref = _distill(library, commit=False)["version_ref"]
    for parent in (None, "rso-1111111111111111"):
        with pytest.raises(ResearchGitError, match="parent"):
            _distill(library, commit=False, parent_ref=parent)
    with pytest.raises(ResearchGitError, match="duplicate"):
        _distill(library, commit=False, parent_ref=ref)
    assert library.history("calibrate")["event_count"] == 1
    with pytest.raises(ResearchGitError, match="same skill"):
        other = library.distill(
            "review",
            skill_id="compare",
            domain="quality",
            producer_id="agent:trainer",
            commit=False,
        )
        library.diff(ref, other["version_ref"])


def test_cas_damage_blocks_read_but_cannot_prevent_retirement(library):
    ref = _distill(library, commit=False)["version_ref"]
    pointer = next((library.repo.path / "research-objects").glob("*.json"))
    path = library.repo.path / json.loads(pointer.read_text())["store_relpath"]
    original = path.read_bytes()
    path.write_bytes(b"!" * len(original))
    with pytest.raises(ResearchGitError, match="verified procedure"):
        library.show(ref)
    path.write_bytes(original)
    pointer.unlink()
    with pytest.raises(ResearchGitError, match="pointer"):
        library.show(ref)
    retired = library.decide(
        "retire", ref, actor_id="human:owner", reason_code="unsafe", commit=False
    )
    assert retired["status"] == "retired"


def test_failed_checkpoint_rolls_back_both_event_and_pointer(library, monkeypatch):
    repo = library.repo
    initial = repo.commit(stage="review", subject="review source")

    def fail(*args, **kwargs):
        raise ResearchGitError("simulated checkpoint failure")

    with monkeypatch.context() as patch:
        patch.setattr(skill_library, "_finish", fail)
        with pytest.raises(ResearchGitError, match="simulated"):
            _distill(library)
    assert repo.status()["head"] == initial.commit
    assert not repo.objects(kind="source_snapshot")
    assert not list((repo.path / "research-objects").glob("*.json"))
    assert _distill(library)["commit"] != initial.commit
