"""Opt-in visual boundaries and independent per-prompt temporal evidence."""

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
    _sequences,
    _step_contrasts,
    _visual_split,
    search_video_events,
)


class ContrastEncoder(SideEncoder):
    """A weak first lead can still have a distinct peak in the correct phase."""

    def encode_text(self, text):
        first, second = {
            "private-a": (0.36, 0.28),
            "private-b": (0.33, 0.45),
            "private-flat": (0.35, 0.38),
            "private-low": (0.28, 0.10),
            "private-high": (0.22, 0.49),
        }[text]
        return [first, second, math.sqrt(1 - first**2 - second**2)]


def test_real_precision_cli_citations_compatibility_and_budget(
    paired, pillow_image, tmp_path, capsys
):
    repo, ((first, a), (second, b)) = paired
    index = tmp_path / "index"
    encoder = ContrastEncoder()
    saved = video_deep.index_video_deep(
        repo.path, [first, second], out=index, encoder=encoder
    )
    opts = dict(
        steps=["private-a", "private-b"],
        index=index,
        index_hash=saved["index_hash"],
        encoder=encoder,
    )

    def search(**options):
        return search_video_events(repo.path, **{**opts, **options})

    default = search()
    assert not default["results"] and default == search(high_precision=False)
    temporal = search(temporal=True)
    assert "high_precision" not in temporal and len(temporal["results"]) == 1
    assert temporal == search(temporal=True, high_precision=False)
    with patch.object(encoder, "encode_image", side_effect=AssertionError):
        report = search(high_precision=True)
    assert report == search(temporal=True, high_precision=True, max_visual_drift=0.05)
    assert report["high_precision"]["max_visual_drift"] == 0.05
    assert report["high_precision"]["rejected_steps"] == 0
    assert report["high_precision"]["visual_splits"] == 0
    assert report["search_hash"] == digest(
        {k: v for k, v in report.items() if k != "search_hash"}
    )
    (event,) = report["results"]
    assert event["high_precision"]["step_baselines"] == pytest.approx([0.28, 0.33])
    assert event["high_precision"]["step_lifts"] == pytest.approx([0.08, 0.12])
    assert event["asset_id"] == first and event["temporal"]["weak_sample_count"] == 1
    assert all(s["frame_ref"]["evidence_id"] == a for s in event["samples"])
    assert b not in json.dumps(event) and "private" not in json.dumps(report)
    assert digest(event["samples"]) == event["trace_hash"]
    assert event["event_hash"] == digest(
        {k: v for k, v in event.items() if k != "event_hash"}
    )
    assert estimate_text_tokens({"results": [event]}) == report["estimated_tokens"]
    tiny = search(high_precision=True, budget_tokens=report["estimated_tokens"] - 1)
    assert tiny["skipped_for_budget"] == 1 and not tiny["results"]
    assert not search(high_precision=True, asset_ids=[second])["results"]
    assert not search(high_precision=True, end_seconds=1)["results"]
    with pytest.raises(ResearchGitError, match="hash"):
        search(high_precision=True, index_hash=digest("forged"))
    capsys.readouterr()
    with patch.object(video_deep, "_encoder", return_value=encoder):
        assert (
            main(
                [
                    "video",
                    "search-events",
                    "--step",
                    "private-a",
                    "--step",
                    "private-b",
                    "--index",
                    str(index),
                    "--index-hash",
                    saved["index_hash"],
                    "--model-dir",
                    "test",
                    "--high-precision",
                    "--max-visual-drift",
                    "0.05",
                    "--repo",
                    str(repo.path),
                    "--json",
                ]
            )
            == 0
        )
    assert json.loads(capsys.readouterr().out) == report

    # A confident second step cannot rescue a weak absolute first score, or
    # a prompt that fails to improve on its own score on its neighbor.
    for steps in (["private-low", "private-high"], ["private-a", "private-flat"]):
        assert search(steps=steps, temporal=True)["event_count"] == 1
        rejected = search(steps=steps, high_precision=True)
        assert rejected["temporal"]["rejected_sequences"] == 0
        assert rejected["high_precision"]["rejected_steps"] == 1
        assert rejected["high_precision"]["rejected_sequences"] == 1
        assert not rejected["results"]


def _runs(labels, scenes, wanted, *, drift=0.05, minimum=2, gap=1):
    # Unit vectors in two orthogonal directions, indexed by sample number.
    vectors = {i: ([1, 0] if s == "x" else [0, 1]) for i, s in enumerate(scenes)}
    timeline = {
        i: (label, {"frame_ref": {"artifact_hash": i}}) if label else None
        for i, label in enumerate(labels)
    }
    rejected = Counter()
    split = partial(_visual_split, vectors=vectors, drift=drift, rejected=rejected)
    groups = list(_sequences(timeline, list(wanted), gap, minimum, split=split))
    return [
        [s["frame_ref"]["artifact_hash"] for group in window for s in group]
        for window in groups
    ], rejected


def test_changes_shorten_both_outer_phases_and_break_internal_phases():
    assert _runs("aaabbb", "yxxxyy", "ab") == ([[1, 2, 3]], {"visual_splits": 2})
    assert _runs("aaabbb", "yxxxyy", "ab", minimum=4)[0] == []
    assert _runs("aaabbb", "yxxxyy", "ab", drift=1) == ([list(range(6))], {})
    assert _runs("abbc", "xxyy", "abc") == ([], {"visual_splits": 1})
    assert _runs("aba", "xyx", "aba", drift=0) == ([[0, 1, 2]], {})
    assert _runs(["a", None, "a", "b"], "xyyx", "ab") == ([[2, 3]], {})
    assert _runs("aab", "xyx", "ab", gap=0.9) == ([], {})


def test_middle_contrast_uses_both_neighbors_including_subthreshold_scores():
    def sample(i):
        return {
            "frame_ref": {"artifact_hash": i},
            "sources": {"embedding": {"margin": 0.15}},
        }

    groups = [[sample(0)], [sample(1), sample(2)], [sample(3)]]
    embeddings = {
        "a": [0.30, 0.1, 0.2, 0.1],
        "b": [0.1, 0.4, 0.5, 0.41],
        "c": [0.1, 0.3, 0.33, 0.6],
    }
    contrast = partial(
        _step_contrasts, labels=list("abc"), embeddings=embeddings, minimum=0.25
    )
    assert contrast(groups)["step_baselines"] == [0.25, 0.41, 0.315]
    assert contrast(groups)["step_lifts"] == [0.05, 0.04, 0.285]
    rejected = Counter()
    assert not _accept_transitions(
        groups, margin=0.05, rejected=rejected, contrasts=contrast
    )
    assert rejected == {"contrast_steps": 1, "contrast_sequences": 1}
    embeddings["b"][3] = 0.4
    assert _accept_transitions(
        groups, margin=0.05, rejected=rejected, contrasts=contrast
    )


@pytest.mark.parametrize(
    "options",
    [
        {"high_precision": 1},
        {"high_precision": "false"},
        {"high_precision": True, "encoder": None},
        {"high_precision": True, "query": "single", "steps": []},
        {"temporal": True, "max_visual_drift": 0.1},
        *[
            {"high_precision": True, "max_visual_drift": value}
            for value in (-0.01, 2.01, True, "0.1", float("nan"), float("inf"))
        ],
    ],
)
def test_precision_options_fail_closed(options, tmp_path):
    with pytest.raises(ResearchGitError, match="precision|visual drift"):
        search_video_events(
            tmp_path,
            index="missing",
            **{"steps": ["first", "second"], "encoder": object(), **options},
        )
