"""Exercise real evidence bindings with deterministic synthetic clip features."""

import json
from unittest.mock import patch

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from tests.test_video_motion import clip
from xscientist.research_cli import main
from xscientist.research_git import ResearchGitError
from xscientist.video_actions import (
    REVIEW,
    action_request,
    confirm_video_action,
    search_video_actions,
    _track_support,
    _agreement,
)
from xscientist.video_evidence import record_video_evidence
from xscientist.video_action_calibration import calibrate_action_negatives


class Encoder:
    vector_space = "test.motion"
    dimensions = 2
    model_hash = digest("weights")
    preprocessing_hash = digest("rgb")

    def encode_clip(self, images):
        assert all(im.mode == "RGB" and not im.info for im in images)
        n = sum(im.getpixel((0, 0))[0] > 120 for im in images)
        return [len(images) - n, n]

    def encode_text(self, text):
        return [1, 0] if text == "private-dark" else [0, 1]


@pytest.fixture
def window(clip):
    pytest.importorskip("PIL")
    repo, asset = clip
    record_video_evidence(
        repo.path,
        asset,
        start_seconds=1,
        end_seconds=1.6,
        max_frames=6,
        requested_seconds=[1.0, 1.1, 1.2, 1.3, 1.4, 1.5],
        result="private-source",
    )
    return repo.path, asset, ["private-dark", "private-bright"]


def test_joint_clips_faithful_timestamps_direction_and_cli(window, capsys):
    repo, asset, steps = window
    opts = dict(steps=steps, encoder=Encoder())
    report = search_video_actions(repo, asset, **opts)
    assert "private" not in json.dumps(report)
    assert report["search_hash"] == digest(
        {k: v for k, v in report.items() if k != "search_hash"}
    )
    (event,) = report["results"]
    assert event["step_sample_counts"] == [3, 3] and event["first_after_seconds"] == 1.3
    assert (
        len(report["trace"][0]["cosines"]) == 5
        and not report["continuous_coverage_established"]
    )
    for change in [
        dict(steps=steps[::-1]),
        dict(end_seconds=1.3),
        dict(max_gap_seconds=0.05),
    ]:
        assert not search_video_actions(repo, asset, **{**opts, **change})["results"]
    capsys.readouterr()
    with patch("xscientist.video_native.LocalVideoEncoder", return_value=Encoder()):
        assert (
            main(
                [
                    "video",
                    "search-actions",
                    "--repo",
                    str(repo),
                    "--asset",
                    asset,
                    "--step",
                    steps[0],
                    "--step",
                    steps[1],
                    "--video-model-dir",
                    "local",
                    "--json",
                ]
            )
            == 0
        )
    assert json.loads(capsys.readouterr().out) == report


def _perfect_review(req, steps):
    states = "AAABBB" if digest(steps[0]) == req["label_hashes"][0] else "BBBAAA"
    return dict(
        protocol_kind=REVIEW,
        request_hash=req["request_hash"],
        reviewer="test",
        states=states,
    )


def test_order_blind_review_and_fusion(window, tmp_path, capsys):
    repo, asset, steps = window
    req = action_request(repo, asset, steps=steps)
    assert req == action_request(repo, asset, steps=steps[::-1])
    review = _perfect_review(req, steps)
    opts = dict(steps=steps, review=review, review_hash=digest(review))
    rep = search_video_actions(repo, asset, **opts)
    assert rep["results"][0]["split"] == 3
    assert rep["results"][0]["review_agreement"] == 1
    assert search_video_actions(repo, asset, **opts, encoder=Encoder())["results"]
    assert not search_video_actions(repo, asset, **{**opts, "steps": steps[::-1]})[
        "results"
    ]
    for bad in (
        dict(end_seconds=1.5),
        dict(steps=["private-other", steps[1]]),
        dict(review_hash=digest("wrong")),
        dict(review_hash=None),
    ):
        with pytest.raises(ResearchGitError):
            search_video_actions(repo, asset, **{**opts, **bad})
    for bad in ({"states": "AA"}, {"states": "ABAB00"}, {"extra": True}):
        new = {**review, **bad}
        with pytest.raises(ResearchGitError):
            search_video_actions(
                repo, asset, steps=steps, review=new, review_hash=digest(new)
            )
    path = tmp_path / "review"
    path.write_text(json.dumps(review))
    args = [
        "--repo",
        str(repo),
        "--asset",
        asset,
        "--step",
        steps[0],
        "--step",
        steps[1],
        "--json",
    ]
    capsys.readouterr()
    assert main(["video", "action-request", *args]) == 0
    assert json.loads(capsys.readouterr().out) == req
    assert (
        main(
            [
                "video",
                "search-actions",
                *args,
                "--review",
                str(path),
                "--review-hash",
                opts["review_hash"],
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out) == rep


def test_confirm_preserves_the_split_and_counts_unknowns(window, tmp_path, capsys):
    repo, asset, steps = window
    first = _perfect_review(action_request(repo, asset, steps=steps), steps)
    search = search_video_actions(
        repo, asset, steps=steps, review=first, review_hash=digest(first)
    )
    second = dict(first, reviewer="test/stills")
    opts = dict(steps=steps, search=search, search_hash=search["search_hash"])

    def check(doc, **overrides):
        return confirm_video_action(
            repo, asset, review=doc, review_hash=digest(doc), **{**opts, **overrides}
        )

    accepted = check(second)
    assert accepted["decision"] == "supported" and accepted["step_support"] == [3, 3]
    assert accepted["event_hash"] == search["results"][0]["event_hash"]
    abstain = check(dict(second, states="??" + second["states"][2:]))
    assert abstain["decision"] == "insufficient_support"
    assert abstain["step_support"] == [1, 3]
    assert abstain["step_sample_counts"] == [3, 3]
    for bad in (
        first,
        dict(first, states="??????"),
        dict(second, request_hash=digest("other")),
    ):
        with pytest.raises(ResearchGitError):
            check(bad)
    empty = search_video_actions(repo, asset, steps=steps[::-1], encoder=Encoder())
    for bad in (
        dict(steps=steps[::-1]),
        dict(search_hash=digest("other")),
        dict(search=dict(search, decision="rejected")),
        dict(search=empty, search_hash=empty["search_hash"], steps=steps[::-1]),
    ):
        with pytest.raises(ResearchGitError):
            check(second, **bad)
    argv = ["video", "confirm-action", "--repo", str(repo), "--asset", asset]
    for step in steps:
        argv.extend(["--step", step])
    for name, doc, pin in (
        ("search", search, search["search_hash"]),
        ("review", second, digest(second)),
    ):
        path = tmp_path / name
        path.write_text(json.dumps(doc))
        argv.extend([f"--{name}", str(path), f"--{name}-hash", pin])
    capsys.readouterr()
    assert main(argv) == 0
    assert json.loads(capsys.readouterr().out) == accepted


def test_target_loss_cannot_certify_identity():
    good = dict(
        status="tracked",
        break_before=False,
        track_id=1,
        confidence=0.8,
        relative_motion=0.04,
    )
    track = {"frames": [good, good.copy()]}
    assert 1 < _track_support(track, 1, True) <= 1.12
    for bad in [
        dict(relative_motion=None),
        dict(break_before=True),
        dict(track_id=2),
        dict(confidence=0.1),
        dict(status="lost"),
    ]:
        track["frames"][1] = {**good, **bad}
        assert _track_support(track, 1, True) == 0
        assert _track_support(track, 1, False) == 1
    assert _agreement([1, 0, 0, -1, -1], 3) == 0


@pytest.mark.parametrize("saturated", [False, True])
def test_fit_cli_replay_rejects_equal_cutoff(window, tmp_path, capsys, saturated):
    repo, asset, steps = window
    if saturated:
        req = action_request(repo, asset, steps=steps)
        review = _perfect_review(req, steps)
        options = dict(review=review, review_hash=digest(review))
    else:
        options = dict(encoder=Encoder())
    report = search_video_actions(repo, asset, steps=steps, **options)
    examples = []
    argv = ["video", "calibrate-actions", "--json"]
    for i in range(4):
        for kind in ("reverse", "missing"):
            # Synthetic independent receipt identities for the CLI round trip.
            record = dict(
                report, source_content_hash=digest(i), query_hash=digest(kind)
            )
            del record["search_hash"]
            pin = digest(record)
            record["search_hash"] = pin
            examples.append((kind, record, pin))
            path = tmp_path / f"report-{i}-{kind}"
            path.write_text(json.dumps(record))
            argv.extend(["--negative", kind, str(path), pin])
    capsys.readouterr()
    assert main(argv) == 0
    output = capsys.readouterr()
    assert ("No action score" in output.err) == saturated
    profile = json.loads(output.out)
    assert profile == calibrate_action_negatives(examples)
    result = search_video_actions(
        repo,
        asset,
        steps=steps,
        calibration=profile,
        calibration_hash=profile["calibration_hash"],
        **options,
    )
    assert result["decision"] == "below_threshold" and not result["results"]
    assert result["candidate_score"] == profile["exclusive_threshold"]
    if saturated:
        path = tmp_path / "profile.json"
        path.write_text(json.dumps(profile))
        review_path = tmp_path / "review.json"
        review_path.write_text(json.dumps(review))
        assert (
            main(
                [
                    "video",
                    "search-actions",
                    "--repo",
                    str(repo),
                    "--asset",
                    asset,
                    "--step",
                    steps[0],
                    "--step",
                    steps[1],
                    "--review",
                    str(review_path),
                    "--review-hash",
                    digest(review),
                    "--calibration",
                    str(path),
                    "--calibration-hash",
                    profile["calibration_hash"],
                ]
            )
            == 0
        )
        output = capsys.readouterr()
        assert json.loads(output.out) == result
        assert "No action score" in output.err


def test_reject_invalid_inputs_and_corrupt_features(window):
    repo, asset, steps = window
    for bad in (
        {"tracking": 1},
        {"box": {}},
        {"steps": steps * 2},
        {"steps": ["A", " a "]},
        {"encoder": None},
        {"model_dir": "x"},
        {"tracking": True, "max_gap_seconds": 0.01},
        {"encoder": object()},
        {"calibration_hash": digest(1)},
    ):
        with pytest.raises(ResearchGitError):
            search_video_actions(
                repo, asset, **{**dict(steps=steps, encoder=Encoder()), **bad}
            )
    with patch.object(Encoder, "encode_clip", return_value=[float("nan"), 0]):
        with pytest.raises(ResearchGitError):
            search_video_actions(repo, asset, steps=steps, encoder=Encoder())
