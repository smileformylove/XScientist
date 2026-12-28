"""Replay a real video-backed omission study without calling an online model."""

import json

import pytest

from tests.test_research_workflow import _delegate
from tests.test_skill_auto_workflow import _DOMAIN, _TASK, _select_pair
from tests.test_video_inspection import provider
from tests.test_video_retrieval import study
from tests.test_video_workflow import (
    _delegate_judge,
    _inspect,
    _judge_flash,
    pillow_image,
    pixel_reader,
    video_file,
)
from xscientist.research_git import ResearchGitError
from xscientist.research_workflow import run_research_workflow
from xscientist.skill_library import SkillLibrary
from xscientist.video_evidence import _blob


def test_real_flash_and_cached_omission_are_audited_from_video_receipts(
    study, video_file, pixel_reader
):
    repo, asset = study
    library = SkillLibrary(repo)
    versions = _select_pair(library)
    omitted = versions["inspect-calibration"]["version_ref"]
    retained = versions["execute-calibration"]["version_ref"]

    def respond(role, _prompt, request):
        results = request["video"]["results"]
        if role == "coordinator":
            if not request["recent"]:
                return _delegate("inspector", asset)
            if not results:
                assert (
                    request["recent"][-1]["result"]["video_request"]
                    == _inspect(asset, 1.30, 1.50, 4)["arguments"]
                )
                return _inspect(asset, 1.30, 1.50, 4)
            if request["remaining_dispatches"] == 2:
                return _delegate("inspector", asset)
            if request["recent"][-1]["role"] == "inspector":
                return _delegate_judge(asset)
            return {"action": "stop", "reason": "The measurement was reviewed."}
        if role == "judge":
            return _judge_flash(asset, results[0])
        assert role == "inspector"
        if not results:
            return {
                "summary": "Review the trigger.",
                "observations": [],
                "gaps": ["No frames checked."],
                "video_request": _inspect(asset, 1.30, 1.50, 4)["arguments"],
            }
        return {
            "summary": "private calibration report",
            "observations": [
                {
                    "statement": results[0]["findings"][0]["statement"],
                    "source_ids": [asset],
                }
            ],
            "gaps": [],
        }

    def record(run, omit=None):
        result = run_research_workflow(
            repo.path,
            run_id=run,
            task=_TASK,
            target_ids=[asset],
            responder=respond,
            responder_id="local:fixture",
            record_clock=True,
            max_dispatches=4,
            video_client=pixel_reader,
            video_model="openai_compat/glm-5.3",
            max_video_calls=1,
            max_video_frames=8,
            max_video_decodes=2,
            auto_skills=_DOMAIN,
            omit_skill=omit,
        )
        assert result["status"] == "completed", result
        [observed] = result["video"]["results"]
        assert observed["sampled_seconds"] == [1.30, 1.35, 1.40, 1.45]
        [finding] = observed["findings"]
        assert finding["frame_refs"][0]["timestamp_seconds"] == 1.35
        return repo.get(observed["inspection_ref"])["payload"]

    original = record("full")
    cached = record("omission", omitted)
    assert original["preparation"]["decode_operations"] == 1
    assert cached["preparation"]["decode_operations"] == 0
    assert original["frame_count"] == cached["frame_count"] == 4
    assert pixel_reader.chat.completions.create.call_count == 2

    def replay():
        return library.contribution(full_run="full", ablated_runs=["omission"])

    before = repo.objects()
    report = replay()
    [pair] = report["comparisons"]
    full, arm = report["full"], pair["ablated"]
    assert set(full["active_roles"]["inspector"]) == {omitted, retained}
    assert arm["active_roles"]["inspector"] == [retained]
    for side, receipt in [(full, original), (arm, cached)]:
        assert side["reviewed_completion"] and side["judge_ref"]
        assert side["video_inspections"] == 1
        assert side["video_frames"] == receipt["frame_count"]
        assert (
            side["video_decode_operations"]
            == receipt["preparation"]["decode_operations"]
        )
    assert pair["delta"]["video_frames"] == 0
    assert pair["delta"]["video_decode_operations"] == 1
    # The omission arm started with a populated frame cache. Crediting a
    # lower decode count to either procedure would confound the comparison.
    assert full["video_reused_frames"] == 0
    assert arm["video_reused_frames"] == 4
    assert pair["assessment"] == "inconclusive"
    assert "unequal_frame_reuse" in pair["reasons"]
    assert replay() == report
    assert repo.objects() == before
    assert pixel_reader.chat.completions.create.call_count == 2
    serialized = json.dumps(report)
    for private in (
        str(repo.path),
        str(video_file),
        video_file.name,
        "private calibration",
        "A white frame",
        "data:image/",
        "iVBORw0KGgo",
    ):
        assert private not in serialized

    # A receipt alone cannot stand in for a lost source frame.
    _blob(repo, original["items"][0]["frames"][1]["artifact_hash"]).unlink()
    with pytest.raises(ResearchGitError):
        replay()
    assert pixel_reader.chat.completions.create.call_count == 2
