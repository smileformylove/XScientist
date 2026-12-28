"""Check CLI routing without reading any user videos or calling model providers."""

import json
from unittest.mock import patch

import pytest

from xscientist.research_cli import main


@pytest.mark.parametrize("as_json", [False, True])
def test_extract_ocr_empty(as_json, capsys):
    operation = {"status": "no_text", "segment_count": 0, "evidence_id": "ev"}
    with patch(
        "xscientist.video_extractors.extract_video_ocr",
        return_value={"operation": operation},
    ) as run:
        args = [
            "video",
            "extract-ocr",
            "--asset",
            "asset",
            "--start",
            "1.5",
            "--end",
            "4",
            "--repo",
            "study",
            "--language",
            "eng+chi_sim",
            "--psm",
            "11",
            "--max-frames",
            "3",
            "--no-commit",
        ]
        assert main(args + (["--json"] if as_json else [])) == 0
    run.assert_called_once_with(
        "study",
        "asset",
        start_seconds=1.5,
        end_seconds=4,
        max_frames=3,
        language="eng+chi_sim",
        psm=11,
        commit=False,
    )
    output = json.loads(capsys.readouterr().out)
    assert (output["operation"] if as_json else output) == operation


@pytest.mark.parametrize("completed", [True, False])
def test_video_eval_exit_status(completed, capsys):
    report = {
        "completed": completed,
        "policies": {},
        "probes": {"test": completed},
        "limitations": "Synthetic sampling only.",
        "report_hash": "digest",
    }
    with patch(
        "xscientist.video_policy_eval.evaluate_video_policies", return_value=report
    ):
        for extra in ([], ["--json"]):
            assert main(["video", "evaluate", *extra]) == (0 if completed else 3)
            text = capsys.readouterr().out
            if extra:
                assert json.loads(text) == report
            else:
                assert ("test  pass" if completed else "test  fail") in text


def test_empty_shot_index(capsys):
    operation = {"status": "no_candidates", "segment_count": 0}
    with patch(
        "xscientist.video_shots.extract_video_shots",
        return_value={"operation": operation},
    ) as run:
        assert (
            main(
                [
                    "video",
                    "extract-shots",
                    "--asset",
                    "asset",
                    "--threshold",
                    "0.5",
                    "--max-candidates",
                    "5",
                ]
            )
            == 0
        )
    run.assert_called_once_with(
        ".",
        "asset",
        start_seconds=0,
        end_seconds=None,
        threshold=0.5,
        max_candidates=5,
        commit=True,
    )
    assert json.loads(capsys.readouterr().out) == operation


def test_timeline(capsys):
    operation = {"frame_count": 8, "keyframe_count": 2}
    with patch(
        "xscientist.video_timeline.index_video_timeline",
        return_value={"operation": operation},
    ) as run:
        assert (
            main(
                ["video", "index-timeline", "--asset", "asset", "--json", "--no-commit"]
            )
            == 0
        )
    run.assert_called_once_with(".", "asset", commit=False)
    assert json.loads(capsys.readouterr().out)["operation"] == operation


def test_focus_and_crop_routing(capsys):
    roi = {"x": 0.25, "y": 0.0, "width": 0.5, "height": 1.0}
    common = ["--roi", "0.25", "0", ".5", "1", "--json"]
    with patch(
        "xscientist.video_crops.crop_video_evidence", return_value={"ok": True}
    ) as crop:
        assert main(["video", "crop", "--evidence", "ev", "--no-commit", *common]) == 0
        crop.assert_called_once_with(".", "ev", roi=roi, commit=False)
    assert json.loads(capsys.readouterr().out) == {"ok": True}
    with patch(
        "xscientist.video_planning.plan_video_inspection", return_value={"actions": []}
    ) as plan:
        assert (
            main(
                [
                    "video",
                    "plan",
                    "flash",
                    "--asset",
                    "asset",
                    "--event-index",
                    "idx",
                    *common,
                ]
            )
            == 0
        )
        assert plan.call_args.kwargs["event_index_id"] == "idx"
        assert plan.call_args.kwargs["roi"] == roi
    assert json.loads(capsys.readouterr().out) == {"actions": []}


@pytest.mark.parametrize("ok", [False, True])
def test_seek_report_and_incomplete_exit_code(ok, capsys):
    report = {
        "cases": [],
        "report_hash": "hash",
        "completed": ok,
        "limitations": "Synthetic",
    }
    with patch("xscientist.video_seek_eval.evaluate_video_seeks", return_value=report):
        for extra in ([], ["--json"]):
            assert main(["video", "evaluate-seeks", *extra]) == (0 if ok else 3)
            text = capsys.readouterr().out
            if extra:
                assert json.loads(text) == report
            else:
                assert "Synthetic" in text
