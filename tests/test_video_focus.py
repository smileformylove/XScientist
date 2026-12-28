"""Deterministic request-time allocation. No decoder, repository or VLM needed."""

from copy import deepcopy
import math

import pytest

from xscientist.research_git import ResearchGitError
from xscientist.video_focus import event_sampling


def _cue(index, start, end=None):
    return {
        "segment_index": index,
        "start_seconds": start,
        "end_seconds": end if end is not None else start + 0.000001,
    }


def _hit(kind, start, end):
    return {
        "selector": {"start_seconds": start, "end_seconds": end},
        "relations": [{"type": kind, "target": "target"}],
    }


def test_one_point_clips_to_start_and_counts_only_selected_cues():
    cues = [_cue(7, 0.2, 0.7), _cue(2, 0.51), _cue(1, 1.0)]
    result = event_sampling(cues, start=0.5, end=1.0, max_frames=1, relations=[])
    assert result == {
        "target_seconds": [0.5],
        "selected_segments": [7],
        "omitted_relations": [],
    }


def test_flash_keeps_both_neighbors_other_cues_and_global_context():
    cues = [_cue(4, 1.35), _cue(8, 1.3500001), _cue(2, 1.8), _cue(9, 1.35)]
    result = event_sampling(cues, start=0, end=4, max_frames=8, relations=[])
    points = result["target_seconds"]
    assert {1.25, 1.35, 1.45, 1.8} <= set(points)
    assert 1.3500001 not in points
    assert points[0] < 0.5 and points[-1] >= 3.5
    assert result["selected_segments"] == [4, 2, 9]


@pytest.mark.parametrize(
    "budget,missing",
    [(1, ["supports", "refutes"]), (2, ["refutes"]), (3, [])],
)
def test_first_cue_then_both_relations_before_unrelated_cue(budget, missing):
    result = event_sampling(
        [_cue(3, 1.35), _cue(1, 0.7)],
        start=0,
        end=4,
        max_frames=budget,
        relations=[_hit("supports", 0, 0.4), _hit("refutes", 2.1, 2.5)],
    )
    assert result["omitted_relations"] == missing
    assert result["selected_segments"] == [3]
    points = result["target_seconds"]
    assert 1.35 in points
    if budget > 1:
        assert 0 <= points[0] < 0.4
    if budget > 2:
        assert 2.1 <= points[-1] < 2.5


def test_covered_relations_share_requests_and_end_is_exclusive():
    result = event_sampling(
        [_cue(7, 2), _cue(5, 0.85)],
        start=0,
        end=4,
        max_frames=2,
        relations=[_hit("supports", 0, 1), _hit("refutes", 0.8, 2)],
    )
    assert result == {
        "target_seconds": [0.85, 2],
        "selected_segments": [7, 5],
        "omitted_relations": [],
    }
    one = event_sampling(
        [_cue(7, 2)],
        start=0,
        end=4,
        max_frames=1,
        relations=[_hit("supports", 2, 3), _hit("refutes", 1, 2)],
    )
    assert one["omitted_relations"] == ["refutes"]


def test_sub_microsecond_window_does_not_force_duplicate_requests():
    start = 1.35
    end = math.nextafter(start, math.inf)
    result = event_sampling(
        [_cue(5, start)], start=start, end=end, max_frames=16, relations=[]
    )
    assert result["target_seconds"] == [start]


def test_all_budgets_are_ordered_bounded_deterministic_and_pure():
    cues = [_cue(i, t) for i, t in enumerate([2.45, 0.7, 1.25, 3.5, 0.9, 4])]
    relations = [_hit("refutes", 0.2, 0.51), _hit("supports", 3.75, 4.5)]
    original = deepcopy((cues, relations))
    for budget in range(1, 17):
        result = event_sampling(
            cues, start=0.5, end=4, max_frames=budget, relations=relations
        )
        assert result == event_sampling(
            cues, start=0.5, end=4, max_frames=budget, relations=relations
        )
        points = result["target_seconds"]
        assert 2.45 in points
        assert points == sorted(set(points))
        assert len(points) <= budget and 0.5 <= points[0] <= points[-1] < 4
        assert result["selected_segments"] == [
            row["segment_index"] for row in cues if row["start_seconds"] in points
        ]
    assert (cues, relations) == original


@pytest.mark.parametrize(
    "patch",
    [
        {"cues": []},
        {"cues": [_cue(1, 4)]},
        {"cues": [_cue(-1, 1)]},
        {"cues": [_cue(1, 1, 0.5)]},
        {"cues": [{}]},
        {"max_frames": 0},
        {"max_frames": True},
        {"max_frames": 17},
        {"max_frames": 2.0},
        {"start": -1},
        {"start": float("nan")},
        {"end": float("inf")},
        {"end": 0},
        {"relations": [_hit("refutes", 2, 1)]},
        {"relations": [{}]},
    ],
)
def test_invalid_sampling_contract_rejected(patch):
    args = dict(cues=[_cue(0, 1)], start=0, end=4, max_frames=4, relations=[])
    with pytest.raises(ResearchGitError):
        event_sampling(**{**args, **patch})
