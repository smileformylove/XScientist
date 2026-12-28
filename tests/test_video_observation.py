from __future__ import annotations

import copy
import json

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash
from ai_scientist.protocol.research_vcs import research_payload_issues
from xscientist.research_git import ResearchGitError
from xscientist.video_evidence import _blob
from xscientist.video_observation import (
    load_video_observation,
    parse_video_response,
    record_video_observation,
)
from tests.test_video_inspection import evidence, inspect, provider
from tests.test_video_retrieval import study, video_file

EVIDENCE_ID = "rso-1234567890abcdef"
DIGEST = "sha256:" + "a" * 64
FRAME = {"evidence_id": EVIDENCE_ID, "timestamp_seconds": 0}
MANIFEST = {
    "items": [
        {
            "evidence_id": EVIDENCE_ID,
            "frames": [{"timestamp_seconds": 0, "artifact_hash": DIGEST}],
        }
    ]
}


def response_for(*refs, statement="Bright pixels are visible."):
    return json.dumps(
        {"findings": [{"statement": statement, "frame_refs": refs}], "gaps": []}
    )


def test_parse_resolves_exact_receipt_hash_and_allows_gap_only():
    hashed = {**FRAME, "artifact_hash": DIGEST}
    for frame in (FRAME, hashed):
        result = parse_video_response(response_for(frame), MANIFEST)
        assert result["findings"][0]["frame_refs"] == [hashed]
    gap = {"findings": [], "gaps": ["The interval contains unsampled points."]}
    assert parse_video_response(json.dumps(gap), MANIFEST) == gap


def test_frame_must_be_bound_to_its_own_evidence_in_a_joint_inspection():
    other = "rso-0000000000000000"
    manifest = copy.deepcopy(MANIFEST)
    manifest["items"].append(
        {
            "evidence_id": other,
            "frames": [
                {"timestamp_seconds": 0, "artifact_hash": DIGEST},
                {"timestamp_seconds": 1, "artifact_hash": DIGEST},
            ],
        }
    )
    alias = {**FRAME, "evidence_id": other}
    both = parse_video_response(response_for(FRAME, alias), manifest)
    assert [ref["evidence_id"] for ref in both["findings"][0]["frame_refs"]] == [
        EVIDENCE_ID,
        other,
    ]
    with pytest.raises(ResearchGitError, match="outside the inspection"):
        parse_video_response(response_for({**FRAME, "timestamp_seconds": 1}), manifest)


def test_findings_and_frame_limits_are_inclusive():
    manifest = copy.deepcopy(MANIFEST)
    manifest["items"][0]["frames"] = [
        {"timestamp_seconds": i, "artifact_hash": DIGEST} for i in range(17)
    ]
    refs = [{**FRAME, "timestamp_seconds": i} for i in range(16)]
    finding = {"statement": "x" * 500, "frame_refs": refs}
    allowed = {"findings": [finding] * 4, "gaps": ["missing"] * 4}
    assert len(parse_video_response(json.dumps(allowed), manifest)["findings"]) == 4
    for invalid in (
        {**allowed, "findings": [finding] * 5},
        {**allowed, "gaps": ["x" * 501]},
        {
            **allowed,
            "findings": [
                {**finding, "frame_refs": refs + [{**FRAME, "timestamp_seconds": 16}]}
            ],
        },
    ):
        with pytest.raises(ResearchGitError):
            parse_video_response(json.dumps(invalid), manifest)


@pytest.mark.parametrize(
    "response",
    [
        "free form",
        '{"findings": [], "gaps": [], "gaps": ["missing"]}',
        '{"findings": [], "gaps": []}',
        '{"findings": [], "gaps": ["  "]}',
        '{"findings": [], "gaps": ["missing"], "verified": true}',
        json.dumps({"findings": [], "gaps": ["missing"] * 5}),
        json.dumps({"findings": [], "gaps": ["contact someone@example.invalid"]}),
        response_for(statement="no citation"),
        response_for(FRAME, statement="x" * 501),
        response_for(FRAME, statement="  "),
        response_for(FRAME, statement="password=example-only"),
        response_for({**FRAME, "timestamp_seconds": False}),
        response_for({**FRAME, "timestamp_seconds": float("nan")}),
        response_for({**FRAME, "timestamp_seconds": 99}),
        response_for({**FRAME, "evidence_id": "rso-0000000000000000"}),
        response_for({**FRAME, "artifact_hash": "sha256:" + "b" * 64}),
        response_for(FRAME, {**FRAME, "artifact_hash": DIGEST}),
    ],
)
def test_parse_rejects_missing_ambiguous_private_and_unseen_inputs(response):
    with pytest.raises(ResearchGitError):
        parse_video_response(response, MANIFEST)


def _inspect(repo, asset, provider, *, structured=True, commit=True):
    evidence_id = evidence(repo, asset)
    frames = repo.get(evidence_id)["payload"]["frames"]
    chosen = {"evidence_id": evidence_id, **frames[0]}
    response = response_for(
        {"evidence_id": evidence_id, "timestamp_seconds": chosen["timestamp_seconds"]}
    )
    provider.chat.completions.create.return_value.choices[0].message.content = response
    head = repo.status()["head"]
    saved = inspect(
        repo,
        evidence_id,
        provider,
        frame_refs=[chosen],
        structured=structured,
        commit=commit,
    )
    if not commit:
        assert saved["checkpoint"] is None
        assert repo.status()["head"] == head
    return saved, response, frames


def test_legacy_receipt_cannot_authorize_a_structured_observation(study, provider):
    repo, asset = study
    saved, response, _ = _inspect(repo, asset, provider, structured=False)
    assert "observation_hash" not in saved["inspection"]
    with pytest.raises(ResearchGitError, match="structured inspection"):
        record_video_observation(
            repo.path, saved["object"].object_id, response=response
        )


def test_observation_round_trip_binds_response_and_exact_submitted_frames(
    study, provider
):
    repo, asset = study
    saved, response, frames = _inspect(repo, asset, provider)
    inspection = saved["object"].object_id
    head = repo.status()["head"]
    with pytest.raises(ResearchGitError, match="response hash"):
        record_video_observation(repo.path, inspection, response=response + " ")
    assert repo.status()["head"] == head
    assert saved["checkpoint"].committed
    record = repo.get(saved["observation_ref"])
    payload = load_video_observation(repo.path, record["object_id"])
    assert saved["inspection"]["observation_hash"] == canonical_content_hash(
        {"findings": payload["findings"], "gaps": payload["gaps"]}
    )
    assert record["kind"] == "context_snapshot"
    assert record["relations"] == [{"type": "derived_from", "target": inspection}]
    assert payload["inspection_ref"] == inspection
    assert payload["response_hash"] == canonical_content_hash(response)
    assert payload["scientific_status"] == "unverified_model_response"
    assert payload["coverage_kind"] == "sparse_frames"
    assert payload["audio_inspected"] is False
    assert (
        payload["findings"][0]["frame_refs"][0]["artifact_hash"]
        == frames[0]["artifact_hash"]
    )
    assert "private-question-canary" not in json.dumps(record)
    assert not repo.objects(kind="claim")
    assert repo.fsck()["ok"]
    assert not record_video_observation(repo.path, inspection, response=response)[
        "object"
    ].created

    for patch in (
        {"findings": [], "gaps": []},
        {"findings": [{"statement": "Missing digest", "frame_refs": [FRAME]}]},
        {"scientific_status": "verified"},
        {"gaps": ["contact someone@example.invalid"]},
    ):
        bad = {**payload, **patch}
        bad.pop("context_hash")
        bad["context_hash"] = canonical_content_hash(bad)
        assert research_payload_issues("context_snapshot", bad)


def test_read_revalidates_cross_object_bindings_and_frame_bytes(study, provider):
    repo, asset = study
    saved, response, frames = _inspect(repo, asset, provider, commit=False)
    inspection = saved["object"].object_id
    ref = saved["observation_ref"]
    record = repo.get(ref)
    payload = record["payload"]
    no_edge = repo.record("context_snapshot", payload, state="completed")
    with pytest.raises(ResearchGitError, match="binding mismatch"):
        load_video_observation(repo.path, no_edge.object_id)

    forged = copy.deepcopy(payload)
    forged["findings"][0]["statement"] = "This was never returned by the provider."
    forged.pop("context_hash")
    forged["context_hash"] = canonical_content_hash(forged)
    assert not research_payload_issues("context_snapshot", forged)
    rewritten = repo.record(
        "context_snapshot", forged, state="completed", relations=record["relations"]
    )
    with pytest.raises(ResearchGitError, match="observation hash"):
        load_video_observation(repo.path, rewritten.object_id)

    # The PNG may be identical across two timestamps. Its hash alone cannot
    # authorize a time that was decoded but omitted from the provider input.
    forged = copy.deepcopy(payload)
    forged["findings"][0]["frame_refs"][0]["timestamp_seconds"] = frames[1][
        "timestamp_seconds"
    ]
    forged.pop("context_hash")
    forged["context_hash"] = canonical_content_hash(forged)
    assert not research_payload_issues("context_snapshot", forged)
    bad = repo.record(
        "context_snapshot", forged, state="completed", relations=record["relations"]
    )
    with pytest.raises(ResearchGitError, match="outside the inspection"):
        load_video_observation(repo.path, bad.object_id)

    path = _blob(repo, frames[0]["artifact_hash"])
    original = path.read_bytes()
    path.write_bytes(bytes([original[0] ^ 1]) + original[1:])
    with pytest.raises(ResearchGitError, match="hash mismatch"):
        load_video_observation(repo.path, ref)
    with pytest.raises(ResearchGitError, match="hash mismatch"):
        record_video_observation(repo.path, inspection, response=response, commit=False)
