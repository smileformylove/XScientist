"""Paired sampling checks without a model, credentials or user research assets."""

from __future__ import annotations

import json
import shutil
from fractions import Fraction
from unittest.mock import patch

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash
from xscientist import video_policy_eval as evaluation
from xscientist.research_git import ResearchGitError


def test_sampling_report_is_reproducible_with_matched_budgets():
    if not all(shutil.which(tool) for tool in ("git", "ffmpeg", "ffprobe")):
        pytest.skip("Git and FFmpeg are required")
    pytest.importorskip("PIL.Image")
    with patch.object(
        evaluation, "event_sampling", wraps=evaluation.event_sampling
    ) as rank:
        report = evaluation.evaluate_video_policies()
    assert report == evaluation.evaluate_video_policies()
    assert report["report_hash"] == canonical_content_hash(
        {key: value for key, value in report.items() if key != "report_hash"}
    )
    assert report["completed"]
    assert report["provider_calls"] == 0
    assert report["provider_cost"] is report["model_accuracy"] is None
    assert report["case_count"] == len(report["cases"]) == 12
    assert report["fixture"]["time_base"] == "1/1000"
    assert rank.call_count == report["case_count"]
    for call, case in zip(rank.call_args_list, report["cases"], strict=True):
        start, end = case["trigger_window_seconds"]
        cue = {"segment_index": 0, "start_seconds": start, "end_seconds": end}
        assert call.args == ([cue],)
        assert call.kwargs == {"start": 0, "end": 4, "max_frames": 12, "relations": []}
        plan = evaluation.event_sampling(*call.args, **call.kwargs)
        ranked = case["samples"]["ranked_event"]
        assert ranked["requested_seconds"] == plan["target_seconds"]
        assert ranked["calls"] == ranked["decodes"] == 1
        # A binary interpolation error in the 2.2-2.6 s window must not skip
        # either of the two frames exactly on the interior sample boundaries.
        assert case["samples"]["triggered"]["sampled_seconds"][-4:] == [
            round(start + offset / 10, 1) for offset in range(4)
        ]
    assert report["probes"] == {
        "zero_overlap_counterevidence_recalled": True,
        "submitted_frame_accepted": True,
        "omitted_frame_rejected": True,
        "invalid_time_rejected": True,
        "invalid_hash_rejected": True,
    }
    limits = report["limits_per_case"]
    assert limits == {"frames": 12, "decodes": 2, "calls": 2}
    for policy in ("uniform", "triggered", "ranked_event"):
        schedules = {}
        for case in report["cases"]:
            sample = case["samples"][policy]
            assert all(sample[key] <= limit for key, limit in limits.items())
            times = sample["sampled_seconds"]
            assert len(times) == sample["frames"] == 12
            # Blanks, off-window events and on-window events must all be given
            # the same schedule at the same external trigger.
            trigger = tuple(case["trigger_window_seconds"])
            assert times == schedules.setdefault(trigger, times)
            event = case["flash_interval_seconds"]
            assert sample["bright_seconds"] == [
                point for point in times if event and event[0] <= point < event[1]
            ]
        assert len(schedules) == 2
        summary = report["policies"][policy]
        assert summary["event_hits"] == 6
        assert summary["positive_cases"] == 10
        assert summary["negative_cases"] == 2
        assert summary["event_recall"] == 0.6
        assert summary["false_positive_rate"] == 0
        assert summary["failures"] == 0
        assert summary["frames"] == 144
    uniform = report["policies"]["uniform"]
    triggered = report["policies"]["triggered"]
    ranked = report["policies"]["ranked_event"]
    assert uniform["decodes"] == uniform["calls"] == 12
    assert triggered["decodes"] == triggered["calls"] == 24
    assert ranked["decodes"] == ranked["calls"] == 12
    assert ranked["repeated_frames"] == 0
    assert uniform["repeated_frames"] == 0
    assert triggered["repeated_frames"] == 12
    assert uniform["mean_onset_error_seconds"] == pytest.approx(0.4 / 6)
    assert triggered["mean_onset_error_seconds"] == pytest.approx(0.1 / 6)
    assert ranked["mean_onset_error_seconds"] == pytest.approx(0.4 / 6)
    # Equal aggregate recall conceals different misses on one-frame events.
    assert any(
        case["samples"]["ranked_event"]["bright_seconds"]
        and not case["samples"]["uniform"]["bright_seconds"]
        for case in report["cases"]
    )


def test_all_policies_use_integer_pts_and_ranked_targets_can_collapse(
    tmp_path, monkeypatch
):
    def extract(source, directory, **options):
        assert options["stream_base"] == Fraction(1, 1000)
        targets = options["requested_seconds"] or [options["start"]]
        assert options["count"] <= 12
        return [(directory / "frame.png", targets[0])], targets

    monkeypatch.setattr(evaluation, "_extract_frames", extract)
    monkeypatch.setattr(evaluation, "_bright_points", lambda frames: [])
    for policy in ("uniform", "triggered", "ranked_event"):
        sample = evaluation._sample(tmp_path / "clip.mkv", policy, (1.2, 1.6))
        assert sample["error_code"] is None
        if policy == "ranked_event":
            assert len(sample["requested_seconds"]) == 12
            assert sample["frames"] == len(sample["sampled_seconds"]) == 1


def test_failed_second_decode_keeps_usage_and_no_scored_trial(tmp_path, monkeypatch):
    def extract(source, directory, **options):
        if options["start"] == 0:
            return [(directory / "frame.png", 0)], [0]
        raise ResearchGitError("private-failure-canary")

    monkeypatch.setattr(evaluation, "_extract_frames", extract)
    monkeypatch.setattr(evaluation, "_bright_points", lambda frames: [0])
    sample = evaluation._sample(tmp_path / "clip.mkv", "triggered", (1.2, 1.6))
    assert "private-failure-canary" not in json.dumps(sample)
    case = {"flash_interval_seconds": [0, 0.2], "samples": {"triggered": sample}}
    summary = evaluation._summary([case], "triggered")
    assert summary["failures"] == 1
    assert summary["decodes"] == 2
    assert summary["frames"] == summary["calls"] == 1
    assert summary["event_recall"] is None
    assert summary["mean_onset_error_seconds"] is None
    assert summary["false_positive_rate"] is None


def test_labels_cannot_turn_a_false_positive_or_boundary_miss_into_a_hit():
    sample = {
        "error_code": None,
        "frames": 1,
        "calls": 1,
        "decodes": 1,
        "repeated_frames": 0,
        "sampled_seconds": [1.5],
        "bright_seconds": [1.5],
    }
    cases = [
        {"flash_interval_seconds": event, "samples": {"uniform": sample}}
        for event in (None, [1.3, 1.5])
    ]
    summary = evaluation._summary(cases, "uniform")
    assert summary["false_positive_rate"] == 1
    assert summary["event_recall"] == 0
    assert summary["mean_onset_error_seconds"] is None


def test_evaluation_reports_missing_media_tool(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda tool: None)
    with pytest.raises(ResearchGitError, match="ffmpeg is required"):
        evaluation.evaluate_video_policies()
