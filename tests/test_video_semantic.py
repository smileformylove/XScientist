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
