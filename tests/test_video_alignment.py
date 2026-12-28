"""Exact event alignment and authorization tests without video bytes or wall time."""

from __future__ import annotations

import json
import math
from copy import deepcopy

import pytest

from xscientist.research_git import ResearchGitError
from xscientist.video_alignment import align_video_events

_SECOND = 1_000_000_000
_CLOCK = 2**63 - 1 - 10 * _SECOND
_PRIVATE = "private-event-canary"


def _window(start=0, end=_SECOND, left=0, right=1):
    return {
        "start_ns": _CLOCK + start,
        "end_ns": _CLOCK + end,
        "start_seconds": left,
        "end_seconds": right,
    }


def _event(offset=0):
    return {
        "monotonic_ns": _CLOCK + offset,
        "step_ref": "rso-0102030405060708",
        "untrusted": {"secret": _PRIVATE},
    }


def _frame(seconds=0, evidence="f", digest="a"):
    return {
        "timestamp_seconds": seconds,
        "evidence_id": "rso-" + evidence * 16,
        "artifact_hash": "sha256:" + digest * 64,
    }


def test_high_clock_origin_signed_offsets_ties_and_inclusive_tolerance():
    # Adjacent nanoseconds at this origin collapse in double precision.
    events = [_event(t) for t in (200_000_000, 200_000_001, 400_000_000, 400_000_001)]
    frames = [_frame(0.3), _frame(0.1)]
    rows = align_video_events([_window()], events, frames, duration_seconds=1)
    assert [row["frame_ref"] for row in rows] == [frames[1], frames[0], frames[0], None]
    assert [row["offset_ms"] for row in rows] == [-100, 99.999999, -100, None]
    assert rows[-1] == {
        "status": "missing_frame",
        "video_seconds": 0.400000001,
        "frame_ref": None,
        "offset_ms": None,
    }
    assert _PRIVATE not in json.dumps(rows)
    assert events[0]["step_ref"] not in json.dumps(rows)


def test_zero_tolerance_can_distinguish_one_nanosecond_and_simultaneous_events():
    events = [_event(13), _event(13), _event(14)]
    frames = [_frame(13e-9)]
    inputs = deepcopy((events, frames))
    rows = align_video_events(
        [_window()], events, frames, duration_seconds=1, tolerance_ms=0
    )
    assert (
        rows[0]
        == rows[1]
        == {
            "status": "matched",
            "video_seconds": 13e-9,
            "frame_ref": frames[0],
            "offset_ms": 0.0,
        }
    )
    assert rows[2]["status"] == "missing_frame"
    rows[1]["frame_ref"]["timestamp_seconds"] = -1
    assert rows[0]["frame_ref"] == frames[0]
    assert (events, frames) == inputs


def test_clock_pause_never_exposes_adjacent_frames_or_video_time():
    windows = [
        _window(left=0.25, right=1.25),
        _window(3 * _SECOND, 4 * _SECOND, 1.25, 2.25),
    ]
    events = [
        _event(t)
        for t in (
            -1,
            0,
            _SECOND - 1,
            _SECOND,
            3 * _SECOND - 1,
            3 * _SECOND,
            4 * _SECOND,
        )
    ]
    rows = align_video_events(
        windows, events, [_frame(0.24), _frame(0.25), _frame(1.25)], duration_seconds=3
    )
    hidden = {
        "status": "outside_window",
        "video_seconds": None,
        "frame_ref": None,
        "offset_ms": None,
    }
    assert rows[0] == rows[3] == rows[4] == rows[6] == hidden
    assert rows[1]["frame_ref"] == _frame(0.25)
    assert rows[2]["status"] == "missing_frame" and rows[2]["frame_ref"] is None
    assert rows[5]["frame_ref"] == _frame(1.25)


def test_contiguous_clock_maps_to_new_window_after_video_gap():
    windows = [_window(), _window(_SECOND, 2 * _SECOND, 2, 3)]
    [row] = align_video_events(
        windows, [_event(_SECOND)], [_frame(1.999), _frame(2.02)], duration_seconds=3
    )
    assert row["video_seconds"] == 2
    assert row["frame_ref"] == _frame(2.02)
    assert row["offset_ms"] == 20


def test_no_frame_and_rounding_never_project_to_excluded_end():
    window = _window(left=1e9, right=1e9 + 1)
    [row] = align_video_events(
        [window], [_event(_SECOND - 1)], [], duration_seconds=1e9 + 1
    )
    assert row["status"] == "missing_frame"
    assert 1e9 <= row["video_seconds"] < 1e9 + 1


@pytest.mark.parametrize("right", [1.003, 0.997])
def test_exact_drift_limit_affine_mapping_and_offset(right):
    [row] = align_video_events(
        [_window(right=right)], [_event(500_000_000)], [_frame(0.5)], duration_seconds=2
    )
    assert row["video_seconds"] == right / 2
    assert row["offset_ms"] == (-1.5 if right > 1 else 1.5)


def test_frame_alias_is_order_independent_and_conflicting_hashes_are_rejected():
    earlier_id, later_id = _frame(0, "1"), _frame(0, "2")
    for frames in ([later_id, earlier_id], [earlier_id, later_id]):
        [row] = align_video_events([_window()], [_event()], frames, duration_seconds=1)
        assert row["frame_ref"] == earlier_id
    with pytest.raises(ResearchGitError, match="conflicting"):
        align_video_events(
            [_window()],
            [_event()],
            [earlier_id, _frame(0, "2", "b")],
            duration_seconds=1,
        )


def test_cardinality_limits_are_inclusive_without_duration_scanning():
    windows = [
        _window((i - 22) * _SECOND, (i - 21) * _SECOND, i, i + 1) for i in range(32)
    ]
    events = [_event(i * _SECOND // 4 - 22 * _SECOND) for i in range(128)]
    frames = [_frame(i / 16) for i in reversed(range(512))]
    rows = align_video_events(
        windows, events, frames, duration_seconds=1e12, tolerance_ms=1000
    )
    assert len(rows) == len(events)
    assert all(row["status"] == "matched" and row["offset_ms"] == 0 for row in rows)


@pytest.mark.parametrize(
    "patch",
    [
        {"windows": []},
        {"windows": [_window()] * 33},
        {"events": []},
        {"events": [_event()] * 129},
        {"frames": [_frame()] * 513},
        {"events": [_event(1), _event(0)]},
        {"windows": [_window(), _window(_SECOND - 1, 2 * _SECOND, 1, 2)]},
        {"windows": [_window(), _window(_SECOND, 2 * _SECOND, 0.999, 1.999)]},
        {"windows": [_window(start=1, end=1)]},
        {"windows": [_window(left=1, right=1)]},
        {"windows": [_window(right=1.003000001)]},
        {"windows": [_window(right=0.996999999)]},
        {"windows": [_window(left=-1)]},
        {"windows": [_window(left=math.nan)]},
        {"windows": [_window(right=math.inf)]},
        {"windows": [_window(right=True)]},
        {"windows": [dict(_window(), start_ns=False)]},
        {"windows": [dict(_window(), end_ns=2**63)]},
        {"windows": [dict(_window(), start_ns=1.0)]},
        {"windows": [dict(_window(), start_ns=-1)]},
        {"duration_seconds": 0.5},
        {"duration_seconds": True},
        {"duration_seconds": 0},
        {"duration_seconds": 10**400},
        {"duration_seconds": math.inf},
        {"duration_seconds": "2"},
        {"duration_seconds": math.nan},
        {"tolerance_ms": True},
        {"tolerance_ms": 1.0},
        {"tolerance_ms": 1001},
        {"tolerance_ms": -1},
        {"events": [dict(_event(), step_ref=_PRIVATE)]},
        {"events": [dict(_event(), monotonic_ns=True)]},
        {"events": [dict(_event(), monotonic_ns=-1)]},
        {"events": [dict(_event(), monotonic_ns=2**63)]},
        {"frames": [_frame(2)]},
        {"frames": [_frame(-1)]},
        {"frames": [_frame(False)]},
        {"frames": [_frame(math.nan)]},
        {"frames": [_frame(math.inf)]},
        {"frames": [dict(_frame(), artifact_hash=_PRIVATE)]},
        {"frames": [dict(_frame(), evidence_id=_PRIVATE)]},
        {"frames": [dict(_frame(), roi=_PRIVATE)]},
    ],
)
def test_invalid_windows_clocks_budgets_and_references_fail_without_echo(patch):
    options = dict(
        windows=[_window()], events=[_event()], frames=[_frame()], duration_seconds=2
    )
    with pytest.raises(ResearchGitError) as issue:
        align_video_events(**{**options, **patch})
    assert _PRIVATE not in str(issue.value)
