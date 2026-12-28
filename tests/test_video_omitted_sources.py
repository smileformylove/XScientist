"""An unpictured source must not influence a replayable visual observation."""

from __future__ import annotations

import base64
import hashlib
import json
from unittest import mock

from ai_scientist.protocol.canonical_json import canonical_content_hash
from tests.test_video_inspection import provider
from tests.test_video_observation import response_for
from tests.test_video_retrieval import study, video_file
from tests.test_video_workflow import video_file as other_video
from xscientist.video_catalog import list_video_observations
from xscientist.video_evidence import (
    prepare_video_evidence_prompt,
    record_video_evidence,
    register_video_asset,
)
from xscientist.video_inspection import inspect_video_evidence
from xscientist.video_workflow import VideoReview


def test_omitted_video_leaves_no_annotation_in_the_model_request_or_replay(
    study, other_video, provider
):
    repo, asset = study
    other = register_video_asset(repo.path, other_video)["object"].object_id
    canary = "Only the second recording mentions an amber marker."

    def sample(source, text):
        return record_video_evidence(
            repo.path,
            source,
            start_seconds=0,
            end_seconds=1,
            max_frames=1,
            result=text,
            commit=False,
        )["object"].object_id

    visible = sample(asset, "The test pattern is visible.")
    omitted = sample(other, canary)
    [frame] = repo.get(visible)["payload"]["frames"]
    excluded = (canary, omitted, other, repo.get(other)["payload"]["content_hash"])

    def check_scope(value):
        serialized = json.dumps(value)
        assert all(text not in serialized for text in excluded)

    ids = [visible, omitted]
    options = dict(
        message="Describe the displayed pixels.", max_frames=1, budget_tokens=4000
    )
    preview = prepare_video_evidence_prompt(repo.path, ids, **options)
    # An explicit subset must impose the same boundary, even with spare image slots.
    subset = prepare_video_evidence_prompt(
        repo.path,
        ids,
        **{**options, "max_frames": 2},
        frame_refs=[{"evidence_id": visible, **frame}],
    )
    create = provider.chat.completions.create
    create.return_value.choices[0].message.content = response_for(
        {"evidence_id": visible, "timestamp_seconds": frame["timestamp_seconds"]}
    )
    saved = inspect_video_evidence(
        repo.path,
        ids,
        **options,
        client=provider,
        model="openai_compat/glm-5.3",
        structured=True,
        commit=False,
    )
    request = create.call_args.kwargs["messages"][-1]["content"]
    assert request == preview == subset
    check_scope(request)
    manifest = json.loads(request[1]["text"])
    assert manifest["frame_count"] == 1
    assert manifest["omitted_evidence_count"] == 1
    [item] = manifest["items"]
    assert item["source_id"] == asset and item["evidence_id"] == visible
    assert item["frames"] == [frame]
    [image] = [part for part in request if part["type"] == "image_url"]
    png = base64.b64decode(image["image_url"]["url"].split(",", 1)[1], validate=True)
    assert "sha256:" + hashlib.sha256(png).hexdigest() == frame["artifact_hash"]
    receipt = repo.get(saved["object"].object_id)
    check_scope(receipt)
    pack_hash = manifest.pop("pack_hash")
    assert (
        pack_hash == canonical_content_hash(manifest) == receipt["payload"]["pack_hash"]
    )
    [sent] = receipt["payload"]["items"]
    assert sent["source_id"] == asset and sent["evidence_id"] == visible
    assert sent["frames"] == [frame]

    with mock.patch(
        "xscientist.video_evidence._run_media_tool", side_effect=AssertionError
    ):
        [entry] = list_video_observations(repo.path, asset_ids=[asset])["observations"]
        assert entry["asset_ids"] == [asset] and entry["workflow_reusable"]
        assert not list_video_observations(repo.path, asset_ids=[other])["observations"]
        replay = VideoReview(
            repo,
            [asset],
            client=None,
            model=None,
            observation_refs=[entry["observation_ref"]],
            max_calls=1,
            max_frames=1,
            max_decodes=0,
        ).view([asset])
    check_scope([entry, replay])
    [result] = replay["results"]
    assert result["reused"] and result["observation_ref"] == saved["observation_ref"]
    assert result["findings"] == saved["observation"]["findings"]
    create.assert_called_once()
