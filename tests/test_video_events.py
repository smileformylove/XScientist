"""Ordered video event retrieval from real FFV1 sample ledgers."""

import json
import os
import shutil
import subprocess
from unittest.mock import patch

import pytest

from ai_scientist.protocol.canonical_json import (
    canonical_content_hash as digest,
    canonical_json_bytes,
)
from ai_scientist.utils.semantic_memory import estimate_text_tokens
from tests.test_video_retrieval import import_text
from xscientist.research_cli import main
from xscientist.research_git import ResearchGitError
from xscientist.research_vcs import ResearchRepository
from xscientist.video_crops import crop_video_evidence
from xscientist.video_events import search_video_events as search
from xscientist.video_evidence import (
    TIME_ORIGIN,
    record_video_evidence,
    register_video_asset,
)
from xscientist.video_vectors import index_video_vectors

_LEFT = {"x": 0, "y": 0, "width": 0.5, "height": 1}


@pytest.fixture(scope="module")
def collection(tmp_path_factory):
    pytest.importorskip("PIL.Image")
    if not all(shutil.which(tool) for tool in ("git", "ffmpeg", "ffprobe")):
        pytest.skip("Git and FFmpeg are required")
    root = tmp_path_factory.mktemp("events")
    repo = ResearchRepository.init(
        root / "study",
        question="Order of signals",
        git_user_name="Video Test",
        git_user_email="video@example.invalid",
    )

    def video(name, filters, duration=1):
        clip = root / f"private-{name}.mkv"
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"color=c=red:s=64x64:r=10:d={duration}",
                "-vf",
                filters,
                "-c:v",
                "ffv1",
                str(clip),
            ],
            check=True,
            capture_output=True,
            timeout=20,
        )
        return register_video_asset(repo.path, clip, commit=False)["object"].object_id

    def sample(asset, start=0, note="private-report"):
        return record_video_evidence(
            repo.path,
            asset,
            start_seconds=start,
            end_seconds=start + 1,
            max_frames=10,
            result=note,
            commit=False,
        )["object"].object_id

    # The transition is beyond the top 16 frame hits. Aliased evidence has
    # identical pixels at the same PTS but another immutable evidence ID.
    forward = video("forward", "drawbox=c=blue:t=fill:enable='gte(n,18)'", 2)
    sample(forward)
    sample(forward, 1)
    sample(forward, 1, note="private-alias")
    reverse = video("reverse", "drawbox=c=blue:t=fill:enable='lt(n,5)'")
    sample(reverse)
    split = video(
        "split",
        "drawbox=c=blue:t=fill:enable='between(n,4,5)+eq(n,9)',"
        "drawbox=c=black:t=fill:enable='eq(n,2)+between(n,6,7)'",
    )
    sample(split)
    halves = video("halves", "drawbox=x=32:w=32:h=64:c=blue:t=fill")
    parent = sample(halves)
    for x in (0, 0.5):
        crop_video_evidence(repo.path, parent, roi={**_LEFT, "x": x}, commit=False)
    repo.commit(stage="evidence", subject="Verify sampled event inventory")
    assets = (forward, reverse, split, halves)
    stale = root / "old.json"
    index_video_vectors(repo.path, assets, out=stale)
    cue = import_text(
        root,
        repo,
        reverse,
        kind="caption",
        body={
            "time_origin": TIME_ORIGIN,
            "segments": [
                {
                    "start_seconds": 0,
                    "end_seconds": 0.5,
                    "text": "Rotate marker north south",
                },
                {
                    "start_seconds": 0.5,
                    "end_seconds": 1,
                    "text": "Freeze marker north south",
                },
            ],
        },
    )["object"].object_id
    index = root / "private-events.json"
    pin = index_video_vectors(repo.path, assets, out=index)["index_hash"]
    return repo, assets, {"index": index, "index_hash": pin}, stale, cue


def test_complete_scan_cross_asset_order_and_provenance(collection):
    repo, (forward, reverse, split, halves), options, _, _ = collection
    head = repo.status()["head"]
    steps = ["红色", "blue"]
    with patch("xscientist.video_evidence._run_media_tool", side_effect=AssertionError):
        report = search(repo.path, steps=steps, max_gap_seconds=0.1, **options)
        assert report == search(
            repo.path, steps=steps, max_gap_seconds=0.1, index=options["index"]
        )
    assert report["protocol_kind"] == "xscientist.video-event-search.v1"
    assert report["query_hash"] == digest(steps) and report["event_count"] == 3
    assert (
        not report["continuous_coverage_established"] and not report["audio_inspected"]
    )
    assert report["coverage_kind"] == "sparse_frames"
    assert report["search_hash"] == digest(
        {k: v for k, v in report.items() if k != "search_hash"}
    )
    assert report["estimated_tokens"] == estimate_text_tokens(
        {"results": report["results"]}
    )
    assert "private" not in json.dumps(report) and str(repo.path) not in json.dumps(
        report
    )
    long, short, last = report["results"]
    assert [e["asset_id"] for e in report["results"]] == [forward, split, split]
    assert (short["start_seconds"], short["end_seconds"]) == (0.3, 0.5)
    assert (last["start_seconds"], last["end_seconds"]) == (0.8, 0.9)
    assert long["step_sample_counts"] == [18, 2]
    assert long["max_observed_gap_seconds"] == 0.1
    assert long["sample_count"] == 20 and long["omitted_sample_count"] == 16
    assert [r["frame_ref"]["timestamp_seconds"] for r in long["samples"]] == [
        0,
        1.7,
        1.8,
        1.9,
    ]
    assert short["trace_hash"] == digest(short["samples"])
    for event in report["results"]:
        assert event["event_hash"] == digest(
            {k: v for k, v in event.items() if k != "event_hash"}
        )
        assert event["roi"] is None and event["stream_index"] == 0
        assert event["score"] == 1 and event["step_scores"] == [1, 1]
        for point in event["samples"]:
            frame = dict(point["frame_ref"])
            source = repo.get(frame.pop("evidence_id"))["payload"]
            assert (
                source["source_id"] == event["asset_id"] and frame in source["frames"]
            )
            assert ("red", "blue")[point["step_index"]] in point["sources"]["visual"][
                "tags"
            ]
    (reversed_match,) = search(repo.path, steps=steps[::-1], **options)["results"]
    assert reversed_match["asset_id"] == reverse
    assert not search(repo.path, steps=steps, asset_ids=[halves], **options)["results"]
    (crop,) = search(repo.path, "red", asset_ids=[halves], **options)["results"]
    assert crop["roi"] == _LEFT and crop["sample_count"] == 10
    assert repo.status()["head"] == head


@pytest.fixture(scope="module")
def verified_inventory(collection):
    """Reuse a fully validated immutable fixture only for scoring variations."""
    from xscientist.video_vectors import _load
    from xscientist.video_evidence import _VideoArtifacts
    from xscientist.research_git import _repository_read_lock

    repo, _, options, _, _ = collection
    with _repository_read_lock(repo.path):
        return _load(
            repo, _VideoArtifacts(repo), options["index"], options["index_hash"]
        )


@pytest.fixture
def replay(verified_inventory):
    with patch("xscientist.video_events._load", return_value=verified_inventory):
        yield search


def test_time_boundaries_gaps_and_complete_event_budget(collection, replay):
    repo, (forward, _, split, _), options, _, _ = collection
    for args in (
        {"asset_ids": ["rso-0000000000000000"]},
        {"asset_ids": [forward, forward]},
        {"end_seconds": 3},
        {"start_seconds": 2},
    ):
        with pytest.raises(ResearchGitError):
            replay(repo.path, "red", **options, **args)
    ordered = {**options, "steps": ["red", "blue"]}
    assert not replay(repo.path, max_gap_seconds=0.0999, **ordered)["results"]
    assert not replay(repo.path, min_samples=21, **ordered)["results"]
    assert not replay(repo.path, asset_ids=[forward], end_seconds=1.8, **ordered)[
        "results"
    ]
    only = replay(
        repo.path, start_seconds=0.3, end_seconds=0.5, asset_ids=[split], **ordered
    )
    (event,) = only["results"]
    assert [event["start_seconds"], event["end_seconds"]] == [0.3, 0.4]
    assert event["step_sample_counts"] == [1, 1]
    (red,) = replay(repo.path, "red", asset_ids=[split], max_gap_seconds=2, **options)[
        "results"
    ]
    assert red["sample_count"] == 2 and red["end_seconds"] == 0.1
    first = replay(repo.path, limit=1, **ordered)
    assert first["results"][0]["asset_id"] == forward and first["omitted_count"] == 2
    tiny = replay(repo.path, budget_tokens=1, **ordered)
    assert tiny["results"] == [] and tiny["estimated_tokens"] == 0
    assert tiny["skipped_for_budget"] == tiny["event_count"] == 3


def test_cues_are_locators_not_ordered_proof(collection, replay):
    repo, (_, reverse, _, _), options, _, cue = collection
    steps = ["rotate marker", "freeze marker"]
    (event,) = replay(repo.path, steps=steps, **options)["results"]
    assert event["asset_id"] == reverse
    for row in event["samples"]:
        source = row["sources"]["text"]
        assert (
            source["index_ref"] == cue and source["segment_index"] == row["step_index"]
        )
    assert "Rotate" not in json.dumps(event)
    for wrong in (steps[::-1], ["north", "south"]):
        assert not replay(repo.path, steps=wrong, **options)["results"]
    assert not replay(repo.path, "freeze warning", **options)["results"]
    (partial,) = replay(repo.path, "freeze warning", min_score=0.5, **options)[
        "results"
    ]
    assert partial["score"] == 0.5


def test_stale_and_tampered_indexes_rejected(collection, tmp_path):
    repo, _, options, stale, _ = collection
    tampered = tmp_path / "modified.json"
    payload = json.loads(options["index"].read_bytes())
    next(iter(payload["vectors"].values()))[0] ^= 1
    tampered.write_bytes(canonical_json_bytes(payload))
    for args in (
        {"index": stale, "index_hash": None},
        {"index": tampered},
        {"index": tampered, "index_hash": None},
    ):
        with pytest.raises(ResearchGitError):
            search(repo.path, "red", **{**options, **args})


@pytest.mark.parametrize(
    "kwargs",
    [
        {"query": None},
        {"query": None, "steps": ["red"]},
        {"steps": ["red", "blue"]},
        {"query": None, "steps": "blue"},
        {"query": None, "steps": ["red", "红色"]},
        {"query": None, "steps": ["red", "blue"] * 4},
        {"query": "x" * 513},
        {"query": " "},
        {"min_score": 0},
        {"min_score": 1.1},
        {"max_gap_seconds": float("nan")},
        {"max_gap_seconds": 0},
        {"min_samples": True},
        {"min_samples": 513},
        {"limit": 17},
        {"budget_tokens": 8193},
    ],
)
def test_invalid_input_before_opening_index(tmp_path, kwargs):
    with pytest.raises(ResearchGitError):
        search(tmp_path, index="missing", **{"query": "red", **kwargs})


def test_cli_json_and_summary(collection, capsys):
    repo, (forward, reverse, *_), opts, _, _ = collection
    base = [
        "video",
        "search-events",
        "--index",
        str(opts["index"]),
        "--index-hash",
        opts["index_hash"],
        "--repo",
        str(repo.path),
        "--limit",
        "1",
        "--max-gap",
        "0.1",
        "--min-samples",
        "10",
        "--min-score",
        "1",
    ]
    capsys.readouterr()
    assert main([*base, "--step", "red", "--step", "blue", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["results"][0]["asset_id"] == forward and report["event_count"] == 1
    assert main([*base, "red", "--asset", forward]) == 0
    summary = capsys.readouterr().out
    assert forward in summary and reverse not in summary and "samples=18" in summary
    assert "private" not in summary and "1.700s" in summary


class _Encoder:
    vector_space = "private-test-model"
    dimensions = 3
    model_hash = digest("weights")
    preprocessing_hash = digest("preprocessor")

    def encode_image(self, image):
        red, _, blue = image.getpixel((0, 0))
        return [red, blue, 1]

    def encode_text(self, text):
        return {"warm": [1, 0, 0], "cool": [0, 1, 0]}[text]


def test_model_bound_cosines_and_unseen_queries(collection, tmp_path):
    from xscientist.video_deep import index_video_deep

    repo, (forward, reverse, *_), _, _, _ = collection
    encoder = _Encoder()
    path = tmp_path / "private-deep"
    saved = index_video_deep(repo.path, [forward, reverse], out=path, encoder=encoder)
    opts = dict(
        steps=["warm", "cool"],
        index=path,
        index_hash=saved["index_hash"],
        encoder=encoder,
    )
    with patch.object(encoder, "encode_image", side_effect=AssertionError):
        report = search(repo.path, **opts)
    (event,) = report["results"]
    assert report["score_kind"] == "cosine" and report["mode"] == "deep"
    assert report["space_hash"] == saved["space_hash"]
    assert event["asset_id"] == forward and event["score"] > 0.99
    encoded = json.dumps(report)
    assert all(value not in encoded for value in ("warm", "cool", "private", "vectors"))
    encoder.model_hash = digest("changed")
    with pytest.raises(ResearchGitError, match="mismatch"):
        search(repo.path, **opts)


@pytest.mark.skipif(
    not os.environ.get("XSCIENTIST_TINYCLIP_DIR"),
    reason="optional local TinyCLIP snapshot",
)
def test_tinyclip_cli_orders_two_colors_across_videos(collection, tmp_path, capsys):
    """Use the same optional offline TinyCLIP snapshot as test_video_deep."""
    from xscientist.video_deep import index_video_deep

    repo, (forward, reverse, *_), _, _, _ = collection
    index = tmp_path / "private-model-index"
    model_dir = os.environ["XSCIENTIST_TINYCLIP_DIR"]
    saved = index_video_deep(
        repo.path, [forward, reverse], out=index, model_dir=model_dir
    )
    capsys.readouterr()
    assert (
        main(
            [
                "video",
                "search-events",
                "--repo",
                str(repo.path),
                "--index",
                str(index),
                "--model-dir",
                model_dir,
                "--index-hash",
                saved["index_hash"],
                "--step",
                "a red screen",
                "--step",
                "a blue screen",
                "--min-score",
                "0.35",
                "--json",
            ]
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    (event,) = report["results"]
    assert event["asset_id"] == forward and event["step_sample_counts"] == [18, 2]
    assert report["model_hash"] == saved["model_hash"] and model_dir not in json.dumps(
        report
    )


def test_global_text_does_not_hide_bound_crop_ocr():
    from xscientist.video_events import _localized_cues
    from xscientist.video_semantic import _Timeline

    state = _Timeline({})
    for i, kind in enumerate(("caption", "transcript", "ocr")):
        ref = f"index-{i}"
        state.documents[ref, 0] = "marker"
        state.segments.append(
            {
                "index_ref": ref,
                "segment_index": 0,
                "text_kind": kind,
                "start_seconds": 0,
                "end_seconds": 1,
                "ocr_evidence_id": "left" if kind == "ocr" else None,
                "features": ["marker"],
            }
        )
    frames = [
        {
            "region": {"roi": _LEFT},
            "frame_ref": {"evidence_id": name, "timestamp_seconds": 0},
        }
        for name in ("left", "other")
    ]
    (_, cues), (_, unbound) = _localized_cues(state, {"marker"}, frames)
    assert [c["index_ref"] for c in cues] == ["index-2"]
    assert not unbound
