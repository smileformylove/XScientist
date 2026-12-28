"""Ordered deep event checks under scoped peaks and transition margins."""

import json
import math
from collections import Counter
from functools import partial
from unittest.mock import patch

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from ai_scientist.utils.semantic_memory import estimate_text_tokens
from tests.test_video_deep import SideEncoder
from tests.test_video_vectors import paired
from tests.test_video_workflow import pillow_image
from xscientist import video_deep
from xscientist.research_cli import main
from xscientist.research_git import ResearchGitError
from xscientist.video_events import (
    _accept_transitions,
    _event,
    _filter_peaks,
    _sequences,
    _timelines,
    search_video_events,
)
from xscientist.video_semantic import _Timeline


class SubtleEncoder(SideEncoder):
    """The first phase barely wins. The next one has a clear lead."""

    def encode_text(self, text):
        first, second = (0.38, 0.12) if text == "private-left" else (0.37, 0.32)
        return [first, second, math.sqrt(1 - first**2 - second**2)]


def test_real_temporal_cli_recovers_clear_transition_with_scoped_citations(
    paired, pillow_image, tmp_path, capsys
):
    repo, ((first, a), (second, b)) = paired
    index = tmp_path / "index"
    encoder = SubtleEncoder()
    saved = video_deep.index_video_deep(
        repo.path, [first, second], out=index, encoder=encoder
    )
    opts = dict(
        steps=["private-left", "private-right"],
        index=index,
        index_hash=saved["index_hash"],
        encoder=encoder,
    )
    plain = search_video_events(repo.path, **opts)
    assert not plain["results"] and plain["filtered_for_margin"] == 2
    assert "temporal" not in plain
    assert search_video_events(repo.path, temporal=False, **opts) == plain
    with patch.object(encoder, "encode_image", side_effect=AssertionError):
        report = search_video_events(repo.path, temporal=True, **opts)
    assert report["min_margin"] == report["temporal"]["max_peak_drop"] == 0.05
    assert report["filtered_below_min_score"] == 0 and report["event_count"] == 1
    (event,) = report["results"]
    assert event["asset_id"] == first and event["temporal"]["weak_sample_count"] == 1
    assert event["temporal"]["step_margins"] == pytest.approx([0.01, 0.2])
    assert event["temporal"]["transition_margins"] == pytest.approx([0.105])
    assert event["step_sample_counts"] == [1, 1]
    for sample in event["samples"]:
        source = sample["sources"]["embedding"]
        assert source["peak_frame_ref"] == sample["frame_ref"]
        assert source["peak_frame_ref"]["evidence_id"] == a and source["peak_drop"] == 0
    assert "private" not in json.dumps(report) and b not in json.dumps(event)
    assert report["search_hash"] == digest(
        {key: value for key, value in report.items() if key != "search_hash"}
    )
    assert event["event_hash"] == digest(
        {key: value for key, value in event.items() if key != "event_hash"}
    )
    assert digest(event["samples"]) == event["trace_hash"]
    assert report["estimated_tokens"] == estimate_text_tokens({"results": [event]})
    assert not report["continuous_coverage_established"]
    assert report == search_video_events(
        repo.path, temporal=True, **{**opts, "index_hash": None}
    )
    capsys.readouterr()
    with patch.object(video_deep, "_encoder", return_value=encoder):
        assert (
            main(
                [
                    "video",
                    "search-events",
                    "--step",
                    "private-left",
                    "--step",
                    "private-right",
                    "--index",
                    str(index),
                    "--index-hash",
                    saved["index_hash"],
                    "--model-dir",
                    "test",
                    "--temporal",
                    "--max-peak-drop",
                    "0.05",
                    "--repo",
                    str(repo.path),
                    "--json",
                ]
            )
            == 0
        )
    assert json.loads(capsys.readouterr().out) == report
    strict = search_video_events(repo.path, temporal=True, min_margin=0.11, **opts)
    assert strict["temporal"]["rejected_sequences"] == 1
    assert strict["temporal"]["rejected_transitions"] == 1 and not strict["results"]
    tiny = search_video_events(repo.path, temporal=True, budget_tokens=1, **opts)
    assert (
        tiny["skipped_for_budget"] == tiny["omitted_count"] == 1 and not tiny["results"]
    )
    assert not search_video_events(
        repo.path, temporal=True, asset_ids=[second], **opts
    )["results"]
    with pytest.raises(ResearchGitError, match="hash"):
        search_video_events(
            repo.path, temporal=True, **{**opts, "index_hash": digest("forged")}
        )


def _evaluate(
    rows, *, start=0, end=100, gap=1, drop=0.05, margin=0.05, labels=("a", "b")
):
    """Each row gives time, ROI, then cosine for A and B respectively."""
    state = _Timeline(
        {"asset_id": "video", "stream_index": 1, "source_content_hash": "original"}
    )
    embeddings = {"a": {}, "b": {}}
    for n, (at, crop, a, b) in enumerate(rows):
        key = str(n)
        embeddings["a"][key] = a
        embeddings["b"][key] = b
        ref = {"artifact_hash": key, "timestamp_seconds": at, "evidence_id": "e" + key}
        state.frames.append(
            {"frame_ref": ref, "region": {"roi": {"x": crop}} if crop else None}
        )
    counts = Counter()
    timelines = _timelines(
        state,
        list(labels),
        embeddings,
        start,
        end,
        gap,
        0.25,
        margin,
        counts,
        temporal=True,
    )
    accept = partial(_accept_transitions, margin=margin, rejected=counts)
    results = []
    for roi, timeline in timelines.items():
        _filter_peaks(timeline, gap, drop, counts)
        for groups in _sequences(timeline, list(labels), gap, 2, accept=accept):
            results.append(_event(state, roi, groups, "test", temporal_margin=margin))
    return results, counts


def test_peak_trims_weak_prefix_and_cannot_cross_scope_or_gap():
    rows = [
        (0, None, 0.91, 0.18),  # Out of selector.
        (1, None, 0.31, 0.21),  # A weaker win precedes a better match of the same step.
        (1, 0.2, 0.93, 0.25),  # Independent crop.
        (2, None, 0.40, 0.28),
        (3, None, 0.35, 0.18),  # Exactly at the allowed drop.
        (4, None, 0.15, 0.51),
        (7, None, 0.95, 0.29),  # A new sampling block.
        (8, None, 0.24, 0.45),
        (9, None, 0.13, 0.98),  # Out of selector.
    ]
    events, counts = _evaluate(rows, start=1, end=9)
    assert counts == {"peak": 1}
    assert [(e["start_seconds"], e["end_seconds"]) for e in events] == [(2, 4), (7, 8)]
    assert events[0]["samples"][1]["sources"]["embedding"]["peak_drop"] == 0.05
    assert (
        events[0]["samples"][1]["sources"]["embedding"]["peak_frame_ref"]
        == events[0]["samples"][0]["frame_ref"]
    )
    assert all(e["roi"] is None for e in events)
    assert _evaluate(rows, start=1, end=9, drop=1)[0][0]["start_seconds"] == 1


def test_no_filling_ties_misses_or_removed_points():
    first = (0, None, 0.55, 0.1)
    last = (2, None, 0.12, 0.56)
    for middle, reason in [
        ((1, None, 0.2, 0.23), "score"),
        ((1, None, 0.4, 0.4), "margin"),
        ((1, None, 0.4, 0.3), "peak"),
    ]:
        results, counts = _evaluate([first, middle, last], gap=2)
        assert not results and counts[reason] == 1


def test_rejected_occurrence_does_not_consume_a_valid_shared_endpoint():
    rows = [
        (0, None, 0.31, 0.30),
        (1, None, 0.30, 0.31),
        (2, None, 0.31, 0.16),
        (3, None, 0.1, 0.31),
        (4, None, 0.31, 0.1),
    ]
    events, counts = _evaluate(rows, labels=("a", "b", "a"))
    assert counts == {"transitions": 1, "sequences": 1}
    assert [(e["start_seconds"], e["end_seconds"]) for e in events] == [(2, 4)]


def test_equal_step_weights_prevent_dense_phase_from_outvoting_ambiguity():
    rows = [(i, None, 0.36, 0.28) for i in range(20)] + [(20, None, 0.3, 0.31)]
    events, counts = _evaluate(rows)
    assert not events and counts == {"transitions": 1, "sequences": 1}
    events, _ = _evaluate(rows, margin=0.045)
    (event,) = events
    assert event["temporal"]["transition_margins"] == [0.045]
    assert event["sample_count"] == 21 and event["omitted_sample_count"] == 18
    assert event["temporal"]["weak_sample_count"] == 1
    assert event["trace_hash"] != digest(event["samples"])


@pytest.mark.parametrize(
    "options",
    [
        {"temporal": 1},
        {"temporal": "false"},
        {"temporal": True, "encoder": None},
        {"temporal": True, "query": "light", "steps": []},
        {"max_peak_drop": 0.1},
        *[
            {"temporal": True, "max_peak_drop": x}
            for x in (-1, 1.1, True, ".1", float("nan"), float("inf"))
        ],
    ],
)
def test_temporal_options_fail_closed(options, tmp_path):
    with pytest.raises(ResearchGitError, match="temporal|peak drop"):
        search_video_events(
            tmp_path,
            index="missing",
            **{"steps": ["first", "second"], "encoder": object(), **options},
        )
