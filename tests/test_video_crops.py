"""Real sampled PNGs, native Research VCS edges and crop revalidation."""

from __future__ import annotations

import json
from copy import deepcopy
from unittest import mock

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash
from ai_scientist.protocol.video import video_payload_issues
from tests.test_video_retrieval import study, video_file
from xscientist.research_git import ResearchGitError
from xscientist.video_crops import crop_video_evidence
from xscientist.video_evidence import (
    _VideoArtifacts,
    build_video_evidence_pack,
    record_video_evidence,
)
from xscientist.video_region import verify_crop

_ROI = {"x": 0.125, "y": 0.25, "width": 0.5, "height": 0.5}


@pytest.fixture
def sampled(study):
    pytest.importorskip("PIL.Image")
    repo, asset = study
    hypothesis = repo.record(
        "hypothesis", {"statement": "Light appears", "falsifier": "Darkness"}
    )
    repo.commit(stage="planning", subject="Check for light")
    saved = record_video_evidence(
        repo.path,
        asset,
        start_seconds=0.1,
        end_seconds=1.9,
        max_frames=3,
        result="parent-conclusion-canary",
        supports=[hypothesis.object_id],
    )
    return repo, repo.get(saved["object"].object_id)


def test_crop_preserves_real_sample_times_and_binds_only_the_source_and_parent(sampled):
    repo, original = sampled
    parent_id = original["object_id"]
    parent = original["payload"]
    with mock.patch(
        "xscientist.video_evidence._run_media_tool", side_effect=AssertionError
    ):
        saved = crop_video_evidence(repo.path, parent_id, roi=_ROI)
        crop_id = saved["object"].object_id
        head = repo.status()["head"]
        assert saved["checkpoint"].commit == head
        repeated = crop_video_evidence(repo.path, parent_id, roi=_ROI)
        assert repeated["object"].object_id == crop_id
        assert not repeated["object"].created
        assert repo.status()["head"] == head
        pack = build_video_evidence_pack(repo.path, [crop_id])
    item = repo.get(crop_id)
    assert "parent-conclusion-canary" not in json.dumps(item)
    assert len(item["relations"]) == 2
    for ref in (parent["source_id"], parent_id):
        assert {"type": "derived_from", "target": ref} in item["relations"]
    crop = item["payload"]
    assert crop["protocol_kind"] == "xscientist.video-evidence.v2"
    assert crop["verification_status"] == "unverified_observation"
    assert crop["selector"] == {
        **parent["selector"],
        "region": {
            "parent_evidence_id": parent_id,
            "coordinate_space": "normalized_sampled_frame_top_left",
            "roi": _ROI,
        },
    }
    assert pack["items"][0]["selector"] == crop["selector"]
    assert pack["items"][0]["frames"] == crop["frames"]
    assert crop["sampling"] == parent["sampling"]
    assert set(crop["artifact_hashes"]) == {
        parent["source_content_hash"],
        *(frame["artifact_hash"] for frame in crop["frames"]),
    }
    artifacts = _VideoArtifacts(repo)
    for frame, region in zip(parent["frames"], crop["frames"], strict=True):
        assert region["timestamp_seconds"] == frame["timestamp_seconds"]
        assert frame["artifact_hash"] not in crop["artifact_hashes"]
        verify_crop(
            artifacts.frame_bytes(frame["artifact_hash"]),
            _ROI,
            artifacts.frame_bytes(region["artifact_hash"]),
        )
    assert repo.fsck()["ok"]


def test_rehashed_crop_cannot_change_roi_parent_sampling_or_time(sampled):
    repo, original = sampled
    head = repo.status()["head"]
    saved = crop_video_evidence(
        repo.path, original["object_id"], roi=_ROI, commit=False
    )
    assert saved["checkpoint"] is None
    item = repo.get(saved["object"].object_id)
    with pytest.raises(ResearchGitError, match="nested"):
        crop_video_evidence(repo.path, item["object_id"], roi=_ROI, commit=False)
    for change in ("roi", "missing_edge", "nested", "sampling", "time"):
        payload = deepcopy(item["payload"])
        relations = deepcopy(item["relations"])
        region = payload["selector"]["region"]
        if change == "roi":
            region["roi"]["x"] = 0.375
        elif change == "missing_edge":
            relations.remove({"type": "derived_from", "target": original["object_id"]})
        elif change == "nested":
            region["parent_evidence_id"] = item["object_id"]
            relations.remove({"type": "derived_from", "target": original["object_id"]})
            relations.append({"type": "derived_from", "target": item["object_id"]})
        elif change == "sampling":
            payload["sampling"]["decoder_version"] = "altered"
        else:
            payload["frames"][0]["timestamp_seconds"] = 0.125
        payload["evidence_hash"] = canonical_content_hash(
            {key: value for key, value in payload.items() if key != "evidence_hash"}
        )
        assert not video_payload_issues("evidence", payload)
        forged = repo.record(
            "evidence", payload, state="completed", relations=relations
        )
        with pytest.raises(ResearchGitError, match="parent|sampling|nested"):
            build_video_evidence_pack(repo.path, [forged.object_id])
    assert repo.status()["head"] == head


def test_explicit_sampling_survives_crop_but_all_parent_frames_must_verify(sampled):
    repo, original = sampled
    payload = deepcopy(original["payload"])
    payload["protocol_kind"] = "xscientist.video-evidence.v2"
    payload["sampling"]["policy"] = "explicit_first_frame_at_or_after"
    payload["sampling"]["requested_seconds"] = [
        frame["timestamp_seconds"] for frame in payload["frames"]
    ]
    payload["evidence_hash"] = canonical_content_hash(
        {k: v for k, v in payload.items() if k != "evidence_hash"}
    )
    parent = repo.record(
        "evidence", payload, state="completed", relations=original["relations"]
    )
    saved = crop_video_evidence(repo.path, parent.object_id, roi=_ROI, commit=False)
    crop_id = saved["object"].object_id
    assert repo.get(crop_id)["payload"]["sampling"] == payload["sampling"]
    pack = build_video_evidence_pack(repo.path, [crop_id], max_frames=1)
    last = payload["frames"][-1]
    assert (
        pack["items"][0]["frames"][0]["timestamp_seconds"] != last["timestamp_seconds"]
    )
    digest = last["artifact_hash"]
    path = _VideoArtifacts(repo).path(digest)
    raw = path.read_bytes()
    path.write_bytes(bytes([raw[0] ^ 1]) + raw[1:])
    with pytest.raises(ResearchGitError, match="hash mismatch"):
        build_video_evidence_pack(repo.path, [crop_id], max_frames=1)
