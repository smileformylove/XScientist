"""Real sample pixels, untrusted files and offline replay of semantic hits."""

import json
import os
from unittest.mock import patch

import pytest

from ai_scientist.protocol.canonical_json import (
    canonical_content_hash,
    canonical_json_bytes,
)
from ai_scientist.utils.semantic_memory import estimate_text_tokens
from tests.test_video_inspection import provider
from tests.test_video_retrieval import import_text, study
from tests.test_video_workflow import pixel_reader, pillow_image, video_file
from xscientist import video_semantic as semantic
from xscientist.research_cli import main
from xscientist.research_git import ResearchGitError
from xscientist.video_crops import crop_video_evidence
from xscientist.video_evidence import TIME_ORIGIN, _blob, record_video_evidence
from xscientist.video_inspection import inspect_video_evidence
from xscientist.video_workflow import VideoReview


def sample(repo, asset):
    return record_video_evidence(
        repo.path,
        asset,
        start_seconds=0,
        end_seconds=2,
        result="private-annotation",
        max_frames=3,
        requested_seconds=[0, 1.35, 1.5],
    )["object"].object_id


def cue(
    tmp_path, repo, asset, kind="caption", text="Warning signal", start=1.35, end=1.5
):
    return import_text(
        tmp_path,
        repo,
        asset,
        kind=kind,
        body={
            "time_origin": TIME_ORIGIN,
            "segments": [{"start_seconds": start, "end_seconds": end, "text": text}],
        },
    )["object"].object_id


def observe(repo, evidence, reader):
    return inspect_video_evidence(
        repo.path,
        [evidence],
        message="private-question",
        client=reader,
        model="openai_compat/glm-5.3",
        max_frames=3,
        structured=True,
    )["observation_ref"]


def test_cli_aligns_pixels_cues_and_replayable_findings(
    study, tmp_path, pixel_reader, capsys
):
    repo, asset = study
    evidence = sample(repo, asset)
    caption = cue(tmp_path, repo, asset, text="Warning signal password=private-pass")
    ocr = cue(
        tmp_path, repo, asset, kind="ocr", text="警告 private-mail@example.invalid"
    )
    old = cue(tmp_path, repo, asset, kind="shot", text="Warning", start=0, end=1.35)
    observation = observe(repo, evidence, pixel_reader)
    create = pixel_reader.chat.completions.create
    create.reset_mock()
    head = repo.status()["head"]
    index = tmp_path / "local.json"
    flags = ["--asset", asset, "--repo", str(repo.path), "--json"]
    query = "白闪和警告在什么时候出现？ private-query"
    capsys.readouterr()
    with patch("xscientist.video_evidence._run_media_tool", side_effect=AssertionError):
        assert main(["video", "index-semantic", "--out", str(index), *flags]) == 0
        saved = json.loads(capsys.readouterr().out)
        raw = index.read_bytes()
        assert saved["frame_count"] == saved["text_segment_count"] == 3
        assert saved["observation_count"] == saved["finding_count"] == 1
        assert saved["index_hash"] == canonical_content_hash(json.loads(raw))
        if os.name == "posix":
            assert index.stat().st_mode & 0o777 == 0o600
        for value in ("private", "Warning", "white frame", "警告", "PNG"):
            assert value.encode() not in raw
        with patch.object(semantic, "_mean_rgb", side_effect=AssertionError):
            assert (
                main(
                    [
                        "video",
                        "search-semantic",
                        query,
                        "--index",
                        str(index),
                        "--index-hash",
                        saved["index_hash"],
                        "--limit",
                        "1",
                        *flags,
                    ]
                )
                == 0
            )
            encoded = capsys.readouterr().out
            report = json.loads(encoded)
        assert "private" not in encoded and str(tmp_path) not in encoded
        assert report == semantic.search_video_semantic(
            repo.path, asset, query, index=index, limit=1
        )
        assert report["observation_refs"] == [observation]
        assert report["event_index_refs"] == sorted([caption, ocr])
        assert old not in encoded
        assert report["query_hash"] == canonical_content_hash(query)
        assert (
            not report["continuous_coverage_established"]
            and not report["audio_inspected"]
        )
        assert report["estimated_tokens"] == estimate_text_tokens(
            {
                key: report[key]
                for key in (
                    "results",
                    "frame_refs",
                    "observation_refs",
                    "event_index_refs",
                )
            }
        )
        assert report["search_hash"] == canonical_content_hash(
            {k: v for k, v in report.items() if k != "search_hash"}
        )
        (hit,) = report["results"]
        assert hit["timestamp_seconds"] == 1.35
        assert (
            hit["frame_ref"]
            == report["frame_refs"][0]
            == hit["findings"][0]["frame_refs"][0]
        )
        assert hit["visual"]["luma"] > 240 and "flash" in hit["visual"]["tags"]
        assert hit["visual"]["previous_frame_ref"]["timestamp_seconds"] == 0
        assert all(score > 0 for score in hit["scores"].values())
        replay = VideoReview(
            repo,
            [asset],
            model=None,
            client=None,
            task=query,
            observation_refs=report["observation_refs"],
            index_refs=report["event_index_refs"],
            max_calls=1,
            max_frames=1,
            max_decodes=0,
        ).view([asset])
        assert estimate_text_tokens(replay) == report["estimated_replay_tokens"]
        assert replay["results"][0]["reused"]
        assert repo.status()["head"] == head
        create.assert_not_called()


def test_point_filters_budget_and_irrelevant_queries(study, tmp_path):
    repo, asset = study
    sample(repo, asset)
    path = tmp_path / "timeline"
    semantic.index_video_semantic(repo.path, asset, out=path)

    def search(query, **options):
        return semantic.search_video_semantic(
            repo.path, asset, query, index=path, **options
        )

    assert [r["timestamp_seconds"] for r in search("white")["results"]] == [1.35]
    assert [r["timestamp_seconds"] for r in search("黑屏")["results"]] == [0, 1.5]
    assert not search("white", end_seconds=1.35)["results"]
    assert not search("change", start_seconds=1.35, end_seconds=1.5)["results"]
    assert not search("this frame")["results"]
    assert not search("blackberry growth")["results"]
    limited = search("白屏", budget_tokens=1)
    assert limited["match_count"] == limited["skipped_for_budget"] == 1
    for field in ("results", "frame_refs", "event_index_refs", "observation_refs"):
        assert limited[field] == []
    for invalid in (
        {"limit": True},
        {"limit": 5},
        {"budget_tokens": 0},
        {"budget_tokens": 8193},
        {"start_seconds": float("nan")},
        {"end_seconds": True},
        {"end_seconds": 5},
        {"start_seconds": 1, "end_seconds": 1},
    ):
        with pytest.raises(ResearchGitError):
            search("white", **invalid)


def test_region_and_full_frame_are_distinct_and_ocr_does_not_spill(
    study, tmp_path, pixel_reader
):
    repo, asset = study
    source = sample(repo, asset)
    roi = {"x": 0.0, "y": 0.0, "width": 0.5, "height": 1.0}
    cropped = crop_video_evidence(repo.path, source, roi=roi)["object"].object_id
    obs = observe(repo, cropped, pixel_reader)
    cue(tmp_path, repo, asset, kind="ocr", text="ALARM")
    path = tmp_path / "index"
    semantic.index_video_semantic(repo.path, asset, out=path)
    result = semantic.search_video_semantic(repo.path, asset, "white", index=path)
    crop, full = result["results"]
    assert crop["observation_refs"] == [obs] and full["observation_refs"] == []
    assert crop["region"]["roi"] == roi
    assert crop["region"]["parent_evidence_id"] == source
    assert full["region"] is None
    assert crop["frame_ref"]["evidence_id"] == cropped
    (ocr,) = semantic.search_video_semantic(repo.path, asset, "alarm", index=path)[
        "results"
    ]
    assert ocr["frame_ref"]["evidence_id"] == source
    assert not ocr["observation_refs"]


def test_conflicting_frame_blocks_build_and_pinned_replay(study, tmp_path):
    repo, asset = study
    source = sample(repo, asset)
    path = tmp_path / "clean"
    pin = semantic.index_video_semantic(repo.path, asset, out=path)["index_hash"]
    # A valid, registered black PNG and fresh evidence commitment alone cannot
    # prove that it was the frame shown at the white flash's timestamp.
    record = repo.get(source)
    payload = record["payload"]
    black, flash, _ = payload["frames"]
    assert flash["timestamp_seconds"] == 1.35
    assert flash["artifact_hash"] != black["artifact_hash"]
    flash["artifact_hash"] = black["artifact_hash"]
    payload["artifact_hashes"] = sorted(
        {
            payload["source_content_hash"],
            *(f["artifact_hash"] for f in payload["frames"]),
        }
    )
    payload.pop("evidence_hash")
    payload["evidence_hash"] = canonical_content_hash(payload)
    repo.record("evidence", payload, state="completed", relations=record["relations"])
    invalid = tmp_path / "conflicted"
    with pytest.raises(ResearchGitError, match="conflicting"):
        semantic.index_video_semantic(repo.path, asset, out=invalid)
    assert not invalid.exists()
    for index_hash in (None, pin):
        with pytest.raises(ResearchGitError, match="conflicting"):
            semantic.search_video_semantic(
                repo.path, asset, "black", index=path, index_hash=index_hash
            )


def test_aliased_frame_deduplication_respects_region(study, tmp_path):
    repo, asset = study
    source = sample(repo, asset)
    second = record_video_evidence(
        repo.path,
        asset,
        start_seconds=1,
        end_seconds=2,
        result="Another window on the same frame.",
        max_frames=1,
        requested_seconds=[1.35],
    )["object"].object_id
    left = {"x": 0, "y": 0, "width": 0.5, "height": 1}
    right = {**left, "x": 0.5}
    narrow = {**left, "width": 0.25}
    for parent, roi in (
        (source, left),
        (second, left),
        (source, right),
        (source, narrow),
    ):
        crop_video_evidence(repo.path, parent, roi=roi)
    path = tmp_path / "regions"
    semantic.index_video_semantic(repo.path, asset, out=path)
    report = semantic.search_video_semantic(repo.path, asset, "white", index=path)
    hits = report["results"]
    assert report["match_count"] == len(hits) == 4
    assert all(row["timestamp_seconds"] == 1.35 for row in hits)
    assert sum(row["region"] is None for row in hits) == 1
    crops = [row for row in hits if row["region"]]
    regions = [row["region"]["roi"] for row in crops]
    assert all(roi in regions for roi in (left, right, narrow))
    # Left and right are byte-identical; the quarter-frame PNG is different.
    assert len({row["frame_ref"]["artifact_hash"] for row in crops}) == 2


def test_private_output_does_not_replace_files_or_enter_control_directories(
    study, tmp_path
):
    repo, asset = study
    path = tmp_path / "private-index"
    with pytest.raises(ResearchGitError, match="sample"):
        semantic.index_video_semantic(repo.path, asset, out=path)
    assert not path.exists()
    sample(repo, asset)
    path.write_bytes(b"prior")
    link = tmp_path / "alias"
    link.symlink_to(path)
    nested = tmp_path / "nested"
    nested.symlink_to(repo.path / ".xscientist")
    for target in [
        path,
        link,
        nested / "entry",
        *(
            repo.path / name / "entry"
            for name in (".git", ".xscientist", ".ara-store", "research-objects")
        ),
    ]:
        with pytest.raises(ResearchGitError, match="writable") as caught:
            semantic.index_video_semantic(repo.path, asset, out=target)
        assert str(tmp_path) not in str(caught.value)
    assert path.read_bytes() == b"prior" and link.is_symlink()
    assert not (nested / "entry").exists()
    local = repo.path / "cache.json"
    semantic.index_video_semantic(repo.path, asset, out=local)
    assert local.is_file()


def test_modified_index_inventory_and_underlying_bytes_fail_closed(study, tmp_path):
    repo, asset = study
    evidence = sample(repo, asset)
    path = tmp_path / "local"
    pin = semantic.index_video_semantic(repo.path, asset, out=path)["index_hash"]
    raw = path.read_bytes()
    forged = json.loads(raw)
    changed = next(iter(forged["mean_rgb"]))
    forged["mean_rgb"][changed] = [255, 0, 0]
    path.write_bytes(canonical_json_bytes(forged))
    for opts in ({}, {"index_hash": pin}):
        with pytest.raises(ResearchGitError, match="index"):
            semantic.search_video_semantic(repo.path, asset, "red", index=path, **opts)
    path.write_bytes(raw)
    alias = tmp_path / "symlink"
    alias.symlink_to(path)
    with pytest.raises(ResearchGitError, match="regular"):
        semantic.search_video_semantic(repo.path, asset, "red", index=alias)
    caption = cue(tmp_path, repo, asset)
    with pytest.raises(ResearchGitError, match="stale"):
        semantic.search_video_semantic(
            repo.path, asset, "red", index=path, index_hash=pin
        )
    fresh = tmp_path / "new"
    pin = semantic.index_video_semantic(repo.path, asset, out=fresh)["index_hash"]
    for digest in (
        repo.get(evidence)["payload"]["frames"][0]["artifact_hash"],
        repo.get(caption)["payload"]["content_hash"],
        repo.get(asset)["payload"]["content_hash"],
    ):
        blob = _blob(repo, digest)
        data = blob.read_bytes()
        blob.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
        with pytest.raises(ResearchGitError, match="CAS"):
            semantic.search_video_semantic(
                repo.path, asset, "unrelated", index=fresh, index_hash=pin
            )
        blob.write_bytes(data)


def test_embedding_only_hits_and_human_cli_output(study, tmp_path, capsys, monkeypatch):
    from functools import partial

    repo, asset = study
    evidence = sample(repo, asset)
    path = tmp_path / "semantic.json"
    args = ["--asset", asset, "--repo", str(repo.path)]
    capsys.readouterr()
    assert main(["video", "index-semantic", "--out", str(path), *args]) == 0
    shown = capsys.readouterr().out
    assert "Index hash  sha256:" in shown and "frames=3" in shown
    assert "text_segments=0" in shown and str(tmp_path) not in shown
    raw = path.read_bytes()
    frames = repo.get(evidence)["payload"]["frames"]
    black, white = [p["artifact_hash"] for p in frames[:2]]
    query = "private-lantern"
    argv = ["video", "search-semantic", query, "--index", str(path), *args]
    assert main(argv) == 0
    assert "Matches 0" in capsys.readouterr().out

    space = "private-encoder@revision"

    def embedding(values):
        return {"space": space, "vector": values}

    # The public CLI accepts no vector files. Feed its renderer a result from
    # the real SDK with caller-supplied vectors, without loading any model.
    search = partial(
        semantic.search_video_semantic,
        query_embedding=embedding([1.0, 0]),
        frame_embeddings={black: embedding([0.8, 0.6]), white: embedding([0.96, 0.28])},
    )
    report = search(repo.path, asset, query, index=path)
    (item,) = report["results"]
    assert item["frame_ref"]["artifact_hash"] == white
    assert item["scores"] == {
        "visual": 0.0,
        "text": 0.0,
        "observation": 0.0,
        "embedding": 0.96,
    }
    assert report["embedding"]["space_hash"] == canonical_content_hash(space)
    assert report["embedding"]["dimensions"] == 2
    assert not search(repo.path, asset, query, index=path, end_seconds=1.35)["results"]
    assert path.read_bytes() == raw
    monkeypatch.setattr(semantic, "search_video_semantic", search)
    assert main(argv) == 0
    shown = capsys.readouterr().out
    assert "1.350s" in shown and "embedding=0.960" in shown and evidence in shown
    for private in (space, query, "0.28", str(tmp_path)):
        assert private not in shown + json.dumps(report)


@pytest.mark.parametrize(
    "bad",
    [
        [1],
        [1] * 4097,
        [float("inf"), 1],
        [float("nan"), 0],
        [True, 2],
        [0, 0],
        [1, 2, 3],
        None,
        "12",
    ],
)
def test_embedding_dimensions_and_finiteness_fail_closed(bad):
    good = {"space": "joint", "vector": [1, 0]}
    with pytest.raises(ResearchGitError, match="embedding"):
        semantic._embedding_scores({"frame"}, good, {"frame": {**good, "vector": bad}})


def test_embedding_space_and_source_must_be_explicit():
    good = {"space": "joint", "vector": [1, 0]}
    for query, frames in (
        (None, {"frame": good}),
        (good, None),
        (good, {}),
        (good, {"other": good}),
        (good, {"frame": {**good, "space": "another"}}),
        (good, {"frame": {**good, "extra": "hidden"}}),
    ):
        with pytest.raises(ResearchGitError, match="embedding"):
            semantic._embedding_scores({"frame"}, query, frames)
