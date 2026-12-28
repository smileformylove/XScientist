"""A pinned index can reuse features, never a previous query's evidence checks."""

import json
import os
from unittest.mock import patch

import pytest
from jsonschema import Draft202012Validator

from tests.test_video_deep import SideEncoder
from tests.test_video_retrieval import study, video_file
from xscientist import research_git, video_deep, video_evidence
from xscientist.research_git import ResearchGitError


@pytest.fixture
def indexed(study, tmp_path):
    pytest.importorskip("PIL")
    repo, asset = study
    # Two overlapping sampling records, one registered source, eight unique PNGs.
    refs = []
    for n in (8, 4):
        refs.append(
            video_evidence.record_video_evidence(
                repo.path,
                asset,
                start_seconds=0,
                end_seconds=2,
                max_frames=n,
                result=f"Review {n} samples.",
                commit=False,
            )["object"].object_id
        )
    path = tmp_path / "visual-index.json"
    encoder = SideEncoder()
    saved = video_deep.index_video_deep(repo.path, [asset], out=path, encoder=encoder)
    assert saved["frame_count"] == 12 and saved["vector_count"] == 8
    options = dict(index=path, index_hash=saved["index_hash"], encoder=encoder)
    return repo, asset, refs, options


def _search(repo, opts):
    return video_deep.search_video_deep(repo.path, "left", **opts)


def test_pinned_query_reuses_one_validated_inventory_and_keeps_byte_checks(indexed):
    repo, asset, refs, opts = indexed
    expected = _search(repo, opts)
    with (
        patch.object(research_git, "_run_git", wraps=research_git._run_git) as git,
        patch.object(
            research_git,
            "load_repository_config",
            wraps=research_git.load_repository_config,
        ) as config,
        patch.object(
            video_evidence, "_pointer_records", wraps=video_evidence._pointer_records
        ) as pointers,
        patch.object(
            video_evidence,
            "_load_exact_research_object",
            wraps=video_evidence._load_exact_research_object,
        ) as source,
        patch.object(
            video_evidence,
            "_verify_pointer_object",
            wraps=video_evidence._verify_pointer_object,
        ) as verify,
        patch.object(
            Draft202012Validator,
            "check_schema",
            wraps=Draft202012Validator.check_schema,
        ) as check,
    ):
        actual = _search(repo, opts)
    assert actual == expected
    assert pointers.call_count == source.call_count == 1
    assert source.call_args.args[1] == asset
    assert opts["encoder"].frames == 8
    assert config.call_count <= 2  # repository status, then the locked artifact set
    assert git.call_count <= 30
    assert verify.call_count == 9
    assert all(
        call.kwargs["store_root"] == repo.path / ".ara-store"
        for call in verify.call_args_list
    )
    for call in check.call_args_list:
        schema = call.args[0].get("$id", "")
        assert not any(
            key in schema
            for key in ("research_object_pointer", "research_repository", "video_")
        )


def test_new_query_rejects_replaced_cas_config_pointer_and_source(indexed):
    repo, asset, refs, opts = indexed
    expected = _search(repo, opts)
    frame = repo.get(refs[0])["payload"]["frames"][0]["artifact_hash"]
    artifacts = video_evidence._VideoArtifacts(repo)
    blob = artifacts.path(frame)
    pointer = repo.path / artifacts.pointers[frame][0]["pointer_path"]
    policy = repo.path / "research.yaml"
    source = repo.path / ".xscientist" / "objects" / "source_snapshot" / f"{asset}.json"
    for file, damaged in (
        (blob, blob.read_bytes()[:-1] + bytes([blob.read_bytes()[-1] ^ 1])),
        (pointer, json.dumps({**json.loads(pointer.read_bytes()), "size": 0}).encode()),
        (policy, policy.read_bytes().replace(b"root: .ara-store", b"root: .new-store")),
        (source, b"{}"),
        (opts["index"], opts["index"].read_bytes() + b" "),
    ):
        original = file.read_bytes()
        times = file.stat()
        assert original != damaged
        try:
            file.write_bytes(damaged)
            os.utime(file, ns=(times.st_atime_ns, times.st_mtime_ns))
            with pytest.raises(ResearchGitError):
                _search(repo, opts)
        finally:
            file.write_bytes(original)
    assert _search(repo, opts) == expected
    video_evidence.record_video_evidence(
        repo.path,
        asset,
        start_seconds=0,
        end_seconds=1,
        max_frames=1,
        result="A later sample.",
        commit=False,
    )
    with pytest.raises(ResearchGitError, match="stale"):
        _search(repo, opts)


def test_different_selector_forms_keep_exact_id_and_kind_checks(indexed):
    repo, asset, refs, opts = indexed
    item = repo.get(asset)
    with research_git._repository_read_lock(repo.path):
        context = video_evidence._VideoArtifacts(repo)
        assert context.asset(asset[:11]) == context.asset(item["qualified_id"]) == item
        with pytest.raises(ResearchGitError):
            context.asset(refs[0])
    # A valid object from the wrong kind must not shadow a source snapshot.
    folder = repo.path / ".xscientist" / "objects"
    duplicate = folder / "evidence" / f"{asset}.json"
    duplicate.write_bytes((folder / "source_snapshot" / duplicate.name).read_bytes())
    with pytest.raises(ResearchGitError, match="duplicate"):
        _search(repo, opts)
