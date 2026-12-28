"""Exercise image alignment and ordered-step confidence on verified samples."""

import json
import math
from collections import Counter
from unittest.mock import patch

import pytest

from ai_scientist.protocol.canonical_json import (
    canonical_content_hash as digest,
    canonical_json_bytes,
)
from ai_scientist.utils.semantic_memory import estimate_text_tokens
from tests.test_video_deep import SideEncoder
from tests.test_video_vectors import paired
from tests.test_video_workflow import pillow_image
from xscientist import video_deep as deep
from xscientist.research_cli import main
from xscientist.research_git import ResearchGitError
from xscientist.video_events import _sequences, _timelines, search_video_events
from xscientist.video_evidence import _blob
from xscientist.video_semantic import _Timeline
from xscientist.video_vectors import _vector


def test_cli_explains_filtered_empty_results(capsys, tmp_path):
    flags = ["--index", "idx", "--model-dir", "clip", "--repo", str(tmp_path)]
    empty = dict(results=[], omitted_count=0, limitations="Inspect samples.")
    frames = dict(
        **empty,
        match_count=0,
        min_score=0.95,
        filtered_below_min_score=3,
        score_kind="hybrid",
    )
    with patch("xscientist.video_cli.run_video_command", return_value=frames):
        assert main(["video", "search-deep", "--image", "ref", "--hybrid", *flags]) == 0
    assert "Frames below hybrid cutoff 0.95  3" in capsys.readouterr().out
    events = dict(
        **empty,
        event_count=0,
        min_margin=0.05,
        filtered_for_margin=4,
        filtered_below_min_score=2,
    )
    steps = ["--step", "left", "--step", "right"]
    with patch("xscientist.video_cli.run_video_command", return_value=events):
        assert main(["video", "search-events", *steps, *flags]) == 0
    assert "Samples below score 2  below margin 4" in capsys.readouterr().out


class _Collapsed(SideEncoder):
    """A semantic encoder that maps both layouts to the same category."""

    def encode_image(self, image):
        return [1, 0, 0]


def test_structure_preserves_detail_inside_a_tile(pillow_image):
    samples, coarse = [], []
    for offset in (0, 8):
        with pillow_image.new("RGB", (64, 64), "black") as image:
            image.paste("white", (offset, 0, offset + 4, 64))
            samples.append(deep._thumbnail(image))
            coarse.append(_vector(image))
    assert coarse[0] == coarse[1]
    same, components = deep._hybrid_scores(1, samples[0], samples[0])
    assert same == 1 and set(components.values()) == {1}
    shifted, components = deep._hybrid_scores(1, *samples)
    assert 0 < shifted < 1 and components["rgb"] < 1 and components["structure"] < 1
    assert (shifted, components) == deep._hybrid_scores(1, *reversed(samples))
    assert deep._hybrid_scores(-1, *samples)[0] == pytest.approx(shifted - 0.2)


def test_alignment_reranks_the_full_scope_and_preserves_legacy_results(
    paired, tmp_path, pillow_image, capsys
):
    repo, ((first, a), (second, b)) = paired
    index = tmp_path / "private-images"
    encoder = _Collapsed()
    saved = deep.index_video_deep(
        repo.path, [first, second], out=index, encoder=encoder
    )
    flags = dict(index=index, index_hash=saved["index_hash"], encoder=encoder)
    ref = dict(evidence_id=a, timestamp_seconds=0)
    original = index.read_bytes()
    with patch.object(deep, "_thumbnail", side_effect=AssertionError):
        legacy = deep.search_video_deep(repo.path, **ref, **flags)
    assert legacy["results"][0]["timestamp_seconds"] == 0
    assert legacy["results"][0]["scores"] == {"cosine": 1}
    assert "hybrid" not in legacy and "min_score" not in legacy

    with patch.object(encoder, "encode_image", side_effect=AssertionError):
        ranked = deep.search_video_deep(repo.path, hybrid=True, limit=1, **ref, **flags)
    assert ranked["score_kind"] == "hybrid" and ranked["omitted_count"] == 1
    assert ranked["asset_ids"] == [second] and first not in json.dumps(ranked)
    (hit,) = ranked["results"]
    assert hit["frame_ref"]["evidence_id"] == b and hit["timestamp_seconds"] == 1
    assert hit["score"] == 1 and set(hit["scores"].values()) == {1}
    assert hit["score"] == sum(
        weight * hit["scores"][name]
        for name, weight in ranked["hybrid"]["weights"].items()
    )
    assert ranked["search_hash"] == digest(
        {k: v for k, v in ranked.items() if k != "search_hash"}
    )
    assert ranked["estimated_tokens"] == estimate_text_tokens(
        {
            k: ranked[k]
            for k in ("results", "frame_refs", "observation_refs", "event_index_refs")
        }
    )
    assert ranked == deep.search_video_deep(
        repo.path, hybrid=True, limit=1, **ref, **{**flags, "index_hash": None}
    )
    assert index.read_bytes() == original
    tiny = deep.search_video_deep(
        repo.path, hybrid=True, min_score=1, budget_tokens=1, **ref, **flags
    )
    assert (
        tiny["filtered_below_min_score"] == tiny["skipped_for_budget"] == 1
        and not tiny["results"]
    )
    early = deep.search_video_deep(
        repo.path, hybrid=True, min_score=1, end_seconds=1, **ref, **flags
    )
    assert early["filtered_below_min_score"] == 1 and not early["results"]
    low = deep.search_video_deep(repo.path, "right", min_score=0.1, **flags)
    assert low["filtered_below_min_score"] == 4 and not low["results"]

    image = tmp_path / "private-reference.png"
    with pillow_image.new("RGB", (64, 64), "black") as photo:
        photo.paste("white", (0, 0, 32, 64))
        photo.save(image)
    capsys.readouterr()
    with patch.object(deep, "_encoder", return_value=encoder) as load:
        assert (
            main(
                [
                    "video",
                    "search-deep",
                    "--model-dir",
                    "private-dir",
                    "--index",
                    str(index),
                    "--image",
                    str(image),
                    "--asset",
                    second,
                    "--hybrid",
                    "--min-score",
                    "0.9",
                    "--repo",
                    str(repo.path),
                    "--json",
                ]
            )
            == 0
        )
        load.assert_called_once_with("private-dir", None)
    external = json.loads(capsys.readouterr().out)
    assert "private" not in json.dumps(external)
    assert external["mode"] == "image" and external["filtered_below_min_score"] == 1
    assert external["results"][0]["timestamp_seconds"] == 1


def test_hybrid_rejects_index_or_pixel_tampering(paired, tmp_path, pillow_image):
    repo, ((first, a), (second, _)) = paired
    index = tmp_path / "vectors"
    encoder = SideEncoder()
    saved = deep.index_video_deep(
        repo.path, [first, second], out=index, encoder=encoder
    )
    flags = dict(
        index=index, evidence_id=a, timestamp_seconds=0, encoder=encoder, hybrid=True
    )
    raw = index.read_bytes()
    changed = json.loads(raw)
    key = next(iter(changed["vectors"]))
    changed["vectors"][key] = [0, 0, 1]
    index.write_bytes(canonical_json_bytes(changed))
    for pin in (saved["index_hash"], None):
        with pytest.raises(ResearchGitError, match="index"):
            deep.search_video_deep(repo.path, index_hash=pin, **flags)
    index.write_bytes(raw)
    blob = _blob(repo, key)
    data = blob.read_bytes()
    try:
        blob.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
        with pytest.raises(ResearchGitError):
            deep.search_video_deep(repo.path, index_hash=saved["index_hash"], **flags)
    finally:
        blob.write_bytes(data)


class _Ambiguous(SideEncoder):
    def encode_text(self, text):
        pair = [0.26, 0.24]
        return (pair if text == "left" else pair[::-1]) + [
            math.sqrt(1 - sum(x * x for x in pair))
        ]


def test_ordered_margin_compares_even_below_score_cutoff(
    paired, tmp_path, pillow_image, capsys
):
    repo, ((first, _), (second, _)) = paired
    index = tmp_path / "deep"
    encoder = _Ambiguous()
    saved = deep.index_video_deep(
        repo.path, [first, second], out=index, encoder=encoder
    )
    flags = dict(
        index=index,
        encoder=encoder,
        index_hash=saved["index_hash"],
        steps=["left", "right"],
    )
    guarded = search_video_events(repo.path, **flags)
    assert guarded["min_margin"] == 0.05 and not guarded["results"]
    assert (
        guarded["filtered_for_margin"] == 4 and guarded["filtered_below_min_score"] == 0
    )
    legacy = search_video_events(repo.path, min_margin=0, **flags)
    assert legacy["event_count"] == 1 and legacy["results"][0]["asset_id"] == first
    assert "min_margin" not in legacy and "filtered_for_margin" not in legacy
    strict = search_video_events(repo.path, min_score=0.35, asset_ids=[second], **flags)
    assert (
        strict["filtered_for_margin"] == 0 and strict["filtered_below_min_score"] == 2
    )
    capsys.readouterr()
    with patch.object(deep, "_encoder", return_value=encoder):
        assert (
            main(
                [
                    "video",
                    "search-events",
                    "--step",
                    "left",
                    "--step",
                    "right",
                    "--index",
                    str(index),
                    "--model-dir",
                    "private",
                    "--min-margin",
                    "0.01",
                    "--repo",
                    str(repo.path),
                    "--json",
                ]
            )
            == 0
        )
    relaxed = json.loads(capsys.readouterr().out)
    (event,) = relaxed["results"]
    assert event["asset_id"] == first and relaxed["min_margin"] == 0.01
    for point in event["samples"]:
        assert point["sources"]["embedding"] == pytest.approx(
            {"score": 0.26, "runner_up_score": 0.24, "margin": 0.02}
        )


def test_ambiguous_step_breaks_the_run_instead_of_bridging_the_gap():
    state = _Timeline({})
    for stamp, key in enumerate("abc"):
        frame = dict(evidence_id="source", timestamp_seconds=stamp, artifact_hash=key)
        state.frames.append({"frame_ref": frame, "region": None})
    state.frames.insert(1, state.frames[1])
    scores = {
        "x": {"a": 0.3, "b": 0.28, "c": 0.1},
        "y": {"a": 0.25, "b": 0.27, "c": 0.9},
    }
    counts = Counter()
    timeline = _timelines(state, ["x", "y"], scores, 0, 3, 3, 0.25, 0.05, counts)[None]
    assert counts["margin"] == 1 and timeline[1] is None
    assert timeline[0][1]["sources"]["embedding"]["margin"] == 0.05
    assert not list(_sequences(timeline, ["x", "y"], 3, 2))


@pytest.mark.parametrize(
    "params",
    [
        {"query": "red", "hybrid": True},
        {"image": "x", "hybrid": 1},
        {"image": "x", "hybrid": True, "min_score": -0.1},
        {"query": "red", "min_score": True},
        {"query": "x", "min_score": float("nan")},
        {"query": "x", "min_score": 1.01},
    ],
)
def test_invalid_hybrid_options_are_rejected_before_loading(params, tmp_path):
    with pytest.raises(ResearchGitError, match="hybrid|score"):
        deep.search_video_deep(tmp_path, index="missing", **params)


@pytest.mark.parametrize(
    "margin", [True, -0.1, 2.1, "0", float("nan"), float("inf"), 0.1]
)
def test_margin_requires_valid_range_and_ordered_deep_steps(margin, tmp_path):
    with pytest.raises(ResearchGitError, match="margin"):
        search_video_events(
            tmp_path, index="missing", steps=["red", "green"], min_margin=margin
        )
