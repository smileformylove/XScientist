from __future__ import annotations

import re
from copy import deepcopy

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash
from ai_scientist.protocol.video import video_payload_issues
from tests.test_video_inspection import provider
from tests.test_video_retrieval import study
from tests.test_video_timeline import video_file
from xscientist import video_evidence
from xscientist.research_git import ResearchGitError
from xscientist.video_planning import run_video_inspection
from xscientist.video_timeline import index_video_timeline


def test_failed_indexed_seek_needs_a_second_decode_before_provider_call(
    study, provider, monkeypatch
):
    repo, asset = study
    index_video_timeline(repo.path, asset)
    run = video_evidence._run_media_tool
    attempts = []

    def shifted(name, args, *, timeout):
        output = run(name, args, timeout=timeout)
        if "-i" in args:
            attempts.append("seek" if "-ss" in args else "sequential")
        if "-ss" in args:
            # Offset the actual VFR frame by one tick only for the indexed read.
            return re.sub(r"\bpts:\s*2500\b", "pts: 2501", output, count=1)
        return output

    monkeypatch.setattr(video_evidence, "_run_media_tool", shifted)

    def inspect(max_decodes):
        return run_video_inspection(
            repo.path,
            asset,
            "What is visible after the trigger?",
            start_seconds=2.4,
            end_seconds=4,
            max_frames=1,
            max_decodes=max_decodes,
            client=provider,
            model="openai_compat/glm-5.3",
        )

    with pytest.raises(ResearchGitError):
        inspect(1)
    assert attempts == ["seek"]
    provider.chat.completions.create.assert_not_called()
    assert not repo.objects(kind="evidence")
    assert not repo.objects(kind="context_snapshot")

    attempts.clear()
    result = inspect(2)
    assert attempts == ["seek", "sequential"]
    provider.chat.completions.create.assert_called_once()
    receipt = repo.get(result["object"].object_id)["payload"]
    assert receipt["frame_count"] == 1
    assert receipt["items"][0]["frames"][0]["timestamp_seconds"] == 2.5
    preparation = receipt["preparation"]
    assert preparation["decode_operations"] == 2
    assert preparation["seek_retries"] == 1
    assert preparation["decoded_frames"] == 1
    assert not video_payload_issues("context_snapshot", receipt)

    # Recommit each change to exercise the accounting rules independently
    # of the outer context hash.
    for change in (
        {"seek_retries": 0},
        {"seek_retries": 2},
        {"decode_operations": 1},
        {"decode_operations": 3},
        {"decoded_frames": 0},
    ):
        invalid = deepcopy(receipt)
        invalid["preparation"].update(change)
        invalid.pop("context_hash")
        invalid["context_hash"] = canonical_content_hash(invalid)
        assert video_payload_issues("context_snapshot", invalid), change
