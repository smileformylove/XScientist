"""A trusted previous build contributes only validated, content-keyed embeddings."""

import hashlib
import json
from unittest.mock import patch

import pytest

from ai_scientist.protocol.canonical_json import canonical_json_bytes
from tests.test_video_deep import SideEncoder, mini_clip
from tests.test_video_retrieval import study, video_file
from tests.test_video_semantic import cue
from tests.test_video_vectors import paired
from xscientist import video_deep as deep
from xscientist.research_cli import main
from xscientist.research_git import ResearchGitError
from xscientist.video_crops import crop_video_evidence
from xscientist.video_evidence import _blob, record_video_evidence


def _pin(path):
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _sample(repo, asset, n):
    return record_video_evidence(
        repo.path,
        asset,
        start_seconds=0,
        end_seconds=2,
        max_frames=n,
        result="private observation",
    )["object"].object_id


def _refresh(repo, ids, source, destination):
    pin = _pin(source)
    encoder = SideEncoder()
    result = deep.index_video_deep(
        repo.path,
        ids,
        out=destination,
        encoder=encoder,
        previous_index=source,
        previous_index_hash=pin,
    )
    stats = result.pop("incremental")
    assert stats["previous_index_hash"] == pin == _pin(source)
    assert stats["encoded_vectors"] == encoder.frames
    assert stats["encoded_vectors"] + stats["reused_vectors"] == result["vector_count"]
    full = destination.with_suffix(".full")
    fresh = SideEncoder()
    assert result == deep.index_video_deep(repo.path, ids, out=full, encoder=fresh)
    assert destination.read_bytes() == full.read_bytes()
    assert fresh.frames == result["vector_count"]
    assert "private" not in json.dumps([result, stats])
    return stats


def test_cross_asset_reuse_new_crop_and_asset_removal(paired, tmp_path):
    pytest.importorskip("PIL")
    repo, ((first, _), (second, b)) = paired
    seed = tmp_path / "first"
    deep.index_video_deep(repo.path, [first], out=seed, encoder=SideEncoder())
    # The second clip shares both frame PNGs in reverse order.
    both = tmp_path / "both"
    stats = _refresh(repo, [second, first], seed, both)
    assert stats == {
        "previous_index_hash": _pin(seed),
        "added_assets": 1,
        "removed_assets": 0,
        "unchanged_assets": 1,
        "changed_assets": 0,
        "encoded_vectors": 0,
        "reused_vectors": 2,
        "dropped_vectors": 0,
    }
    roi = {"x": 0, "y": 0, "width": 0.5, "height": 1}
    crop = crop_video_evidence(repo.path, b, roi=roi)["object"].object_id
    head = repo.status()["head"]
    with pytest.raises(ResearchGitError, match="stale"):
        deep.search_video_deep(
            repo.path, "left", index=both, index_hash=_pin(both), encoder=SideEncoder()
        )
    expanded = tmp_path / "expanded"
    stats = _refresh(repo, [first, second], both, expanded)
    assert stats["changed_assets"] == stats["unchanged_assets"] == 1
    assert stats["encoded_vectors"] == stats["reused_vectors"] == 2
    report = deep.search_video_deep(
        repo.path,
        "left",
        index=expanded,
        index_hash=_pin(expanded),
        encoder=SideEncoder(),
        limit=8,
    )
    assert any(
        r["frame_ref"]["evidence_id"] == crop and r["region"]["roi"] == roi
        for r in report["results"]
    )
    reduced = tmp_path / "reduced"
    stats = _refresh(repo, [first], expanded, reduced)
    assert stats["removed_assets"] == stats["unchanged_assets"] == 1
    assert stats["encoded_vectors"] == 0
    assert stats["dropped_vectors"] == stats["reused_vectors"] == 2
    assert reduced.read_bytes() == seed.read_bytes()
    assert repo.status()["head"] == head
    # Even an entry being removed must satisfy the old index's numeric contract.
    prior = json.loads(expanded.read_bytes())
    dropped = (
        prior["vectors"].keys() - json.loads(reduced.read_bytes())["vectors"].keys()
    )
    prior["vectors"][next(iter(dropped))] = [0, 0, 0]
    malformed = tmp_path / "invalid"
    malformed.write_bytes(canonical_json_bytes(prior))
    with pytest.raises(ResearchGitError, match="previous"):
        _refresh(repo, [first], malformed, tmp_path / "rejected")


def test_stale_samples_and_text_rebuild_manifest_and_keep_byte_checks(study, tmp_path):
    pytest.importorskip("PIL")
    repo, asset = study
    _sample(repo, asset, 2)
    seed = tmp_path / "seed"
    deep.index_video_deep(repo.path, [asset], out=seed, encoder=SideEncoder())
    _sample(repo, asset, 4)
    plus = tmp_path / "more"
    stats = _refresh(repo, [asset], seed, plus)
    assert stats["changed_assets"] == 1
    assert stats["encoded_vectors"] == stats["reused_vectors"] == 2
    cue(tmp_path, repo, asset, text="private caption")
    text = tmp_path / "text"
    stats = _refresh(repo, [asset], plus, text)
    assert stats["changed_assets"] == 1 and stats["encoded_vectors"] == 0
    assert stats["reused_vectors"] == 4 and _pin(text) != _pin(plus)
    assert json.loads(text.read_bytes())["text_segment_count"] == 1
    assert b"private" not in text.read_bytes()
    old = json.loads(seed.read_bytes())
    out = tmp_path / "rejected"
    for digest in (
        next(iter(old["vectors"])),
        old["assets"][asset]["source_content_hash"],
    ):
        path = _blob(repo, digest)
        original = path.read_bytes()
        try:
            path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
            with pytest.raises(ResearchGitError, match="CAS"):
                _refresh(repo, [asset], seed, out)
            assert not out.exists()
        finally:
            path.write_bytes(original)


def test_reject_unpinned_malformed_or_wrong_space_before_reuse(study, tmp_path):
    pytest.importorskip("PIL")
    repo, asset = study
    _sample(repo, asset, 2)
    source, out = tmp_path / "private-seed", tmp_path / "new"
    encoder = SideEncoder()
    base = deep.index_video_deep(repo.path, [asset], out=source, encoder=encoder)
    pin = base["index_hash"]
    original = source.read_bytes()

    def reject(path=source, digest=pin):
        with pytest.raises(ResearchGitError) as err:
            deep.index_video_deep(
                repo.path,
                [asset],
                out=out,
                encoder=encoder,
                previous_index=path,
                previous_index_hash=digest,
            )
        assert "private" not in str(err.value)
        assert not out.exists()

    reject(path=None)
    reject(digest=None)
    reject(digest=True)
    reject(digest="sha256:" + "0" * 64)
    alias = tmp_path / "link"
    alias.symlink_to(source)
    reject(path=alias)
    for field, value in (
        ("preprocessing_hash", _pin(source)),
        ("model_hash", _pin(source)),
        ("dimensions", 4),
        ("vector_space", "private-other"),
    ):
        with patch.object(encoder, field, value):
            reject()
    key = next(iter(json.loads(original)["vectors"]))
    for field, value in (
        ("vector_count", True),
        ("time_origin", "private-clock"),
        ("private", 1),
        ("assets", {}),
        ("protocol_kind", "private-vector"),
        ("asset_ids", [asset, asset]),
        ("frame_count", 5),
        ("dimensions", True),
        ("observation_count", -1),
        ("space_hash", _pin(source)),
    ):
        source.write_bytes(canonical_json_bytes({**json.loads(original), field: value}))
        reject(digest=_pin(source))
    for bad in ([True, 0, 0], [0, 0, 0], [1, 1, 1], [1, 0], [1, 0, float("inf")]):
        record = json.loads(original)
        record["vectors"][key] = bad
        source.write_bytes(
            json.dumps(record).encode()
            if bad[-1] == float("inf")
            else canonical_json_bytes(record)
        )
        reject(digest=_pin(source))
    source.write_bytes(original + b" ")
    reject(digest=_pin(source))
    record = json.loads(original)
    record["assets"][asset]["stream_index"] += 1
    source.write_bytes(canonical_json_bytes(record))
    reject(digest=_pin(source))
    record = json.loads(original)
    record["vectors"][key] = [0.6, 0.8, 0]
    source.write_bytes(canonical_json_bytes(record))
    assert _pin(source) != pin
    reject()  # A well-formed replacement vector still violates the original pin.
    source.write_bytes(original)
    with pytest.raises(ResearchGitError, match="writable"):
        deep.index_video_deep(
            repo.path,
            [asset],
            out=source,
            encoder=encoder,
            previous_index=source,
            previous_index_hash=pin,
        )
    assert source.read_bytes() == original and encoder.frames == 2


def test_cli_unchanged_local_clip_uses_zero_inference(
    study, mini_clip, tmp_path, capsys
):
    repo, asset = study
    model_dir, _, _ = mini_clip
    _sample(repo, asset, 2)
    seed, fresh = tmp_path / "private-first", tmp_path / "private-new"
    common = [
        "video",
        "index-deep",
        "--repo",
        str(repo.path),
        "--asset",
        asset,
        "--model-dir",
        str(model_dir),
        "--json",
    ]
    capsys.readouterr()
    assert main([*common, "--out", str(seed)]) == 0
    base = json.loads(capsys.readouterr().out)
    assert "incremental" not in base
    with patch.object(
        deep.LocalCLIPEncoder, "encode_image", side_effect=AssertionError
    ) as encode:
        assert (
            main(
                [
                    *common,
                    "--previous-index",
                    str(seed),
                    "--previous-index-hash",
                    base["index_hash"],
                    "--out",
                    str(fresh),
                ]
            )
            == 0
        )
        encode.assert_not_called()
    result = json.loads(capsys.readouterr().out)
    stats = result.pop("incremental")
    assert stats["encoded_vectors"] == 0 and stats["reused_vectors"] == 2
    assert stats["unchanged_assets"] == 1
    assert result == base and fresh.read_bytes() == seed.read_bytes()
