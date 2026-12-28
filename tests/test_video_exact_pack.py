"""Exact visual requests must fit completely, including every evidence alias."""

from __future__ import annotations

import json

import pytest

from ai_scientist.utils.semantic_memory import estimate_text_tokens
from tests.test_video_inspection import provider
from tests.test_video_retrieval import study, video_file
from xscientist.video_evidence import (
    _VideoFrameSelectionError,
    build_video_evidence_pack,
    prepare_video_evidence_prompt,
    record_video_evidence,
)
from xscientist.video_inspection import inspect_video_evidence


def _sample(repo, asset, annotation):
    saved = record_video_evidence(
        repo.path,
        asset,
        start_seconds=0,
        end_seconds=2,
        max_frames=8,
        result=annotation * 80,
        commit=False,
    )
    ref = saved["object"].object_id
    frames = repo.get(ref)["payload"]["frames"]
    return ref, [{"evidence_id": ref, **frame} for frame in frames]


def _inspect(repo, ids, provider, **options):
    return inspect_video_evidence(
        repo.path,
        ids,
        message="Inspect all requested frames.",
        model="openai_compat/glm-5.3",
        client=provider,
        commit=False,
        **options,
    )["inspection"]


@pytest.mark.parametrize("max_frames,budget_tokens", [(1, 4000), (8, 512)])
def test_explicit_request_never_sends_a_partial_pack(
    study, provider, max_frames, budget_tokens
):
    repo, asset = study
    evidence, refs = _sample(repo, asset, "Frame context. ")
    limits = dict(max_frames=max_frames, budget_tokens=budget_tokens)
    # Ordinary round-robin packing still chooses a subset under either limit.
    ordinary = build_video_evidence_pack(repo.path, [evidence], **limits)
    assert 0 < ordinary["frame_count"] < len(refs)
    with pytest.raises(_VideoFrameSelectionError, match="exact frame references"):
        _inspect(repo, [evidence], provider, frame_refs=refs, **limits)
    provider.chat.completions.create.assert_not_called()
    assert not repo.objects(kind="context_snapshot")
    with pytest.raises(_VideoFrameSelectionError):
        prepare_video_evidence_prompt(
            repo.path, [evidence], message="Preview.", frame_refs=refs, **limits
        )


def test_one_shared_image_must_still_carry_every_requested_evidence_id(study, provider):
    repo, asset = study
    first, a = _sample(repo, asset, "First annotation. ")
    second, b = _sample(repo, asset, "Second annotation. ")
    ids, refs = [first, second], [a[0], b[0]]
    assert first != second
    assert a[0]["artifact_hash"] == b[0]["artifact_hash"]
    options = dict(frame_refs=refs, max_frames=1)
    receipt = _inspect(repo, ids, provider, **options)
    content = provider.chat.completions.create.call_args.kwargs["messages"][-1][
        "content"
    ]
    pack = json.loads(content[1]["text"])
    assert sum(part["type"] == "image_url" for part in content) == 1
    assert receipt["frame_count"] == pack["frame_count"] == 1
    for manifest in (pack, receipt):
        assert [
            {"evidence_id": item["evidence_id"], **frame}
            for item in manifest["items"]
            for frame in item["frames"]
        ] == refs
    # A budget one token below this manifest fits one reference to the image.
    # Checking only the unique image count would silently lose the second ID.
    budget = estimate_text_tokens({**pack, "budget_tokens": 512}) - 1
    assert 512 <= budget < 1000
    partial = build_video_evidence_pack(
        repo.path, ids, max_frames=1, budget_tokens=budget
    )
    assert partial["frame_count"] == len(partial["items"]) == 1
    with pytest.raises(_VideoFrameSelectionError):
        _inspect(repo, ids, provider, budget_tokens=budget, **options)
    provider.chat.completions.create.assert_called_once()


def test_unrequested_text_cannot_displace_a_requested_frame(study):
    repo, asset = study
    omitted, _ = _sample(repo, asset, "Unrequested annotation. ")
    selected, refs = _sample(repo, asset, "Selected annotation. ")
    pack = build_video_evidence_pack(
        repo.path,
        [omitted, selected],
        max_frames=1,
        budget_tokens=512,
        frame_refs=refs[:1],
    )
    [row] = pack["items"]
    assert {"evidence_id": row["evidence_id"], **row["frames"][0]} == refs[0]
    assert pack["omitted_evidence_count"] == 1
    assert "Unrequested" not in json.dumps(pack)
