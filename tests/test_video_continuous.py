"""Sustained deep action retrieval, using only original frame locators."""

from collections import Counter
import json
import math
import shutil
import subprocess
from unittest.mock import patch

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from tests.test_video_deep import SideEncoder
from tests.test_video_workflow import pillow_image
from xscientist import video_deep
from xscientist.research_cli import main
from xscientist.research_git import ResearchGitError
from xscientist.research_vcs import ResearchRepository
from xscientist.video_continuous import continuous_sequences
from xscientist.video_events import search_video_events
from xscientist.video_evidence import register_video_asset, record_video_evidence


def _detect(
    values, *, labels="ab", margin=None, minimum=0.2, mutate=None, vectors=None
):
    scores = {k: {} for k in labels}
    frames = []
    for t, lead in enumerate(values):
        frames.append(
            {"frame_ref": {"timestamp_seconds": t, "artifact_hash": t}, "region": None}
        )
        for key in scores:
            scores[key][t] = (
                (0.42 if lead == key else 0.30)
                if isinstance(lead, str)
                else 0.4 + (lead if key == "a" else 0)
            )
    if mutate:
        mutate(frames)
    return list(
        continuous_sequences(
            frames,
            scores,
            list(labels),
            0,
            100,
            lambda a, b: b - a > 1,
            minimum,
            2,
            margin,
            Counter(),
            vectors=vectors,
        )
    )


def test_recover_persistent_bias_and_refine_ambiguous_frame():
    # A always beats B, but its lead collapses. The ambiguous sample at t=3
    # is assigned to the first phase by centering and moved to the second.
    values = [0.09, 0.09, 0.09, 0.054, 0.01, 0.02, 0.02]
    [(roi, groups, detail)] = _detect(values)
    assert roi is None
    assert all(s["sources"]["embedding"]["margin"] < 0 for s in groups[1])
    edge = detail["transitions"][0]
    assert edge["min_lead_change"] == 0.02
    assert edge["shift_samples"] == -1
    assert edge["last_before_seconds"] == 2 and edge["first_after_seconds"] == 3
    assert not _detect(values, labels="ba")
    assert not _detect(values, margin=0.08)
    assert not _detect(values, minimum=0.41)


def test_visual_cut_rescues_noisy_winners_but_cannot_override_direction_or_floor():
    values = [0.06, -0.023, 0.06, -0.06, 0.022, -0.06]
    vectors = {i: [1, 0] if i < 3 else [0, 1] for i in range(6)}
    assert not _detect(values)
    [(roi, groups, details)] = _detect(values, vectors=vectors)
    assert list(map(len, groups)) == [3, 3]
    assert details["boundary_source"] == "visual_cut"
    assert details["transitions"][0]["visual_distance"] == 1
    assert not _detect(values, vectors=vectors, labels="ba")
    assert not _detect(values, vectors=vectors, minimum=0.4)
    assert not _detect(values, vectors=vectors, margin=0.12)
    assert not _detect([0.04] * 6, vectors=vectors)


def test_abrupt_visual_change_localizes_a_gradual_transition():
    values = [0.06, 0.06, 0.05, 0.048, 0.03, 0.012, 0.008, 0.005, 0.005]
    vectors = {i: [1, 0] if i < 4 else [0, 1] for i in range(9)}
    [(roi, groups, details)] = _detect(values, vectors=vectors)
    assert len(groups[0]) == 4 and details["transitions"][0]["visual_distance"] == 1
    assert not _detect([0.035, 0.031, 0.01, 0.005, 0.005, 0.005])


def test_persistent_bias_requires_both_phases_and_honors_explicit_gates():
    values = [-0.07] * 4 + [-0.12] * 5
    [(roi, groups, details)] = _detect(values)
    assert details["boundary_source"] == "persistent_bias"
    assert list(map(len, groups)) == [4, 5]
    assert not _detect(values, labels="ba")
    assert not _detect(values, minimum=0.34)
    assert not _detect(values, margin=0.06)
    assert not _detect([-0.07] * 4 + [-0.12] + [-0.07] * 4)
    assert not _detect([-0.19] * 4 + [-0.24] * 4)


def test_motion_onset_needs_a_stationary_history_and_text_support():
    values = [0.06] * 5 + [0.02, 0.015] + [-0.06] * 4
    vectors = {
        i: [1, 0] if i < 5 else [math.cos((i - 4) * 0.3), math.sin((i - 4) * 0.3)]
        for i in range(len(values))
    }
    [(roi, groups, details)] = _detect(values, vectors=vectors)
    assert details["transitions"][0]["motion_onset"]
    assert len(groups[0]) == 5
    assert not _detect([0.06] * len(values), vectors=vectors)


def test_short_noisy_repeats_gaps_ties_and_three_steps():
    for values in (
        "aab",
        "aaa",
        [0.04] * 8,
        [0.01, 0.01, -0.005, -0.005],
        [0.04, 0.04, 0, -0.04, -0.04],
    ):
        assert not _detect(values)
    assert not _detect("aaacc", labels="abc")
    [(roi, groups, detail)] = _detect("aaabbbccc", labels="abc")
    assert len(detail["transitions"]) == 2 and list(map(len, groups)) == [3, 3, 3]
    assert len(_detect("aabbaabb")) == 2
    assert len(_detect("aabbaa", labels="aba")) == 1
    assert _detect([0.04, -0.001, 0.04, -0.04, -0.04])
    assert not _detect("aaabb", mutate=lambda frames: frames.pop(2))
    assert not _detect(
        "aabb", mutate=lambda frames: frames[2].update(region={"roi": {"x": 1}})
    )
    assert not _detect(
        "aabb", mutate=lambda frames: frames[1]["frame_ref"].update(timestamp_seconds=0)
    )
    assert not _detect("abb", mutate=lambda frames: frames.append(frames[0]))


@pytest.mark.parametrize(
    "options",
    [
        {"continuous": 1},
        {"temporal": True},
        {"high_precision": True},
        {"max_peak_drop": 0.1},
        {"max_visual_drift": 0.5},
        {"encoder": None},
        {"steps": ["a"]},
    ],
)
def test_reject_incompatible_options(tmp_path, options):
    kwargs = dict(
        steps=["a", "b"],
        encoder=SideEncoder(),
        index=tmp_path / "index",
        continuous=True,
    )
    with pytest.raises(ResearchGitError):
        search_video_events(tmp_path, **{**kwargs, **options})


class BiasedEncoder(SideEncoder):
    def encode_text(self, text):
        a, b = (0.47, 0.41) if text == "private-left" else (0.40, 0.40)
        return [a, b, math.sqrt(1 - a * a - b * b)]


def test_bound_cli_and_budget(tmp_path, pillow_image, capsys):
    if not all(shutil.which(x) for x in ("ffmpeg", "ffprobe", "git")):
        pytest.skip("Git and FFmpeg required")
    repo = ResearchRepository.init(
        tmp_path / "study",
        question="Which action?",
        git_user_name="Tester",
        git_user_email="t@example.invalid",
    )
    path = tmp_path / "clip.mkv"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=64x64:r=1:d=6",
            "-vf",
            "drawbox=x=0:w=32:h=64:c=white:t=fill:enable='lt(n,3)',drawbox=x=32:w=32:h=64:c=white:t=fill:enable='gte(n,3)'",
            "-c:v",
            "ffv1",
            str(path),
        ],
        check=True,
        timeout=20,
    )
    asset = register_video_asset(repo.path, path)["object"].object_id
    record_video_evidence(
        repo.path, asset, start_seconds=0, end_seconds=6, max_frames=6, result="sampled"
    )
    index = tmp_path / "index"
    encoder = BiasedEncoder()
    saved = video_deep.index_video_deep(repo.path, [asset], out=index, encoder=encoder)
    options = dict(
        steps=["private-left", "private-right"],
        encoder=encoder,
        index=index,
        index_hash=saved["index_hash"],
    )
    assert not search_video_events(repo.path, **options, temporal=True)["results"]
    result = search_video_events(repo.path, **options, continuous=True)
    (event,) = result["results"]
    assert event["step_sample_counts"] == [3, 3]
    assert event["event_hash"] == digest(
        {k: v for k, v in event.items() if k != "event_hash"}
    )
    assert "private-left" not in json.dumps(result)
    assert not result["continuous_coverage_established"]
    assert not search_video_events(
        repo.path, **options, continuous=True, end_seconds=4
    )["results"]
    assert (
        search_video_events(repo.path, **options, continuous=True, budget_tokens=1)[
            "skipped_for_budget"
        ]
        == 1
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
                    "--model-dir",
                    "test",
                    "--continuous",
                    "--repo",
                    str(repo.path),
                    "--json",
                ]
            )
            == 0
        )
    assert json.loads(capsys.readouterr().out) == result
