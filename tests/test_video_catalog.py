from __future__ import annotations

import json
from unittest import mock

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash
from tests.test_video_inspection import evidence, inspect, provider
from tests.test_video_observation import _inspect, response_for
from tests.test_video_retrieval import study, video_file
from xscientist import video_evidence
from xscientist.research_cli import main
from xscientist.research_git import ResearchGitError
from xscientist.video_catalog import list_video_observations
from xscientist.video_inspection import inspect_video_evidence
from xscientist.video_observation import load_video_observation


def test_observations_are_bounded_before_repository_access(tmp_path):
    for limit in (True, 0, -1, 129, 1.5):
        with pytest.raises(ResearchGitError, match="limit"):
            list_video_observations(tmp_path, limit=limit)
    for ids in ("asset", ["asset"] * 33, [""], [None]):
        with pytest.raises(ResearchGitError, match="asset IDs"):
            list_video_observations(tmp_path, asset_ids=ids)


def test_observations_rank_verified_inputs_once_without_decoding_or_calling_vlm(
    study, provider, capsys
):
    repo, asset = study
    evidence_id = evidence(repo, asset)
    # Legacy free-form output is not an observation.
    inspect(repo, evidence_id, provider, commit=False)
    create = provider.chat.completions.create
    for response in (
        response_for({"evidence_id": evidence_id, "timestamp_seconds": 0}),
        json.dumps({"findings": [], "gaps": ["The motion is unclear."]}),
    ):
        create.return_value.choices[0].message.content = response
        inspect(repo, evidence_id, provider, structured=True, commit=False)
    head = repo.status()["head"]
    create.reset_mock()
    with mock.patch.object(
        video_evidence, "_run_media_tool", side_effect=AssertionError
    ):
        with mock.patch.object(
            video_evidence,
            "_verify_pointer_object",
            wraps=video_evidence._verify_pointer_object,
        ) as verify:
            catalog = list_video_observations(repo.path)
        rows = catalog["observations"]
        assert len(rows) == catalog["match_count"] == 2
        assert catalog["omitted_count"] == 0
        keys = [(row["created_at"], row["observation_ref"]) for row in rows]
        assert keys == sorted(keys, reverse=True)
        digests = repo.get(rows[0]["inspection_ref"])["payload"]["artifact_hashes"]
        assert sorted(call.args[1] for call in verify.call_args_list) == digests
        assert any(row["gaps"] and not row["findings"] for row in rows)
        for row in rows:
            assert row["workflow_reusable"] is True
            assert row["scientific_status"] == "unverified_model_response"
            assert row["coverage_kind"] == "sparse_frames"
            assert row["audio_inspected"] is False
            assert row["sampled_seconds"] == {asset: [0, 1.5]}
            assert row["evidence_sources"] == {evidence_id: asset}
            payload = load_video_observation(repo.path, row["observation_ref"])
            assert row["findings"] == payload["findings"]
            assert row["gaps"] == payload["gaps"]
            assert "response" not in row
        serialized = json.dumps(catalog)
        assert "private-response-canary" not in serialized
        assert "private-question-canary" not in serialized
        assert "base64" not in serialized
        capsys.readouterr()
        assert (
            main(
                [
                    "video",
                    "observations",
                    "--repo",
                    str(repo.path),
                    "--asset",
                    asset,
                    "--limit",
                    "1",
                    "--json",
                ]
            )
            == 0
        )
        result = json.loads(capsys.readouterr().out)
        assert result["observations"] == rows[:1]
        assert result["omitted_count"] == 1
        assert result["catalog_hash"] == canonical_content_hash(
            {key: value for key, value in result.items() if key != "catalog_hash"}
        )
    create.assert_not_called()
    assert repo.status()["head"] == head


def test_all_sources_must_be_in_scope_even_if_only_one_is_cited(
    study, video_file, provider
):
    repo, asset = study
    # Distinct source IDs can share the same bytes.
    other = video_evidence.register_video_asset(
        repo.path, video_file, title="Second source"
    )["object"].object_id
    first = evidence(repo, asset)
    second = evidence(repo, other)
    assert asset != other and first != second
    create = provider.chat.completions.create
    create.return_value.choices[0].message.content = response_for(
        {"evidence_id": first, "timestamp_seconds": 0}
    )
    single = inspect(repo, first, provider, structured=True, commit=False)
    joint = inspect_video_evidence(
        repo.path,
        [first, second],
        frame_refs=[
            {"evidence_id": first, **repo.get(first)["payload"]["frames"][0]},
            {"evidence_id": second, **repo.get(second)["payload"]["frames"][2]},
        ],
        message="Compare the samples.",
        client=provider,
        model="openai_compat/glm-5.3",
        structured=True,
        commit=False,
    )
    only_first = list_video_observations(repo.path, asset_ids=[asset], limit=1)
    [row] = only_first["observations"]
    assert row["observation_ref"] == single["observation_ref"]
    assert only_first["match_count"] == 1 and only_first["omitted_count"] == 0
    assert other not in json.dumps(only_first)
    assert joint["observation_ref"] not in json.dumps(only_first)
    only_second = list_video_observations(repo.path, asset_ids=[other])
    assert only_second["observations"] == [] and only_second["omitted_count"] == 0
    all_rows = list_video_observations(repo.path, asset_ids=[other, asset])[
        "observations"
    ]
    [combined] = [
        row for row in all_rows if row["observation_ref"] == joint["observation_ref"]
    ]
    assert combined["asset_ids"] == sorted([asset, other])
    assert combined["workflow_reusable"] is False
    assert combined["sampled_seconds"] == {asset: [0], other: [1]}
    assert combined["evidence_sources"] == {first: asset, second: other}


def test_observation_discovery_rechecks_cas_and_inspection_commitments(study, provider):
    repo, asset = study
    saved, _, frames = _inspect(repo, asset, provider, commit=False)
    assert list_video_observations(repo.path)["match_count"] == 1
    path = video_evidence._blob(repo, frames[0]["artifact_hash"])
    original = path.read_bytes()
    path.write_bytes(bytes([original[0] ^ 1]) + original[1:])
    with pytest.raises(ResearchGitError, match="hash mismatch"):
        list_video_observations(repo.path, asset_ids=[asset])
    path.write_bytes(original)
    record = repo.get(saved["observation_ref"])
    payload = record["payload"]
    payload["findings"][0]["statement"] = "A fabricated claim."
    payload.pop("context_hash")
    payload["context_hash"] = canonical_content_hash(payload)
    repo.record(
        "context_snapshot", payload, state="completed", relations=record["relations"]
    )
    with pytest.raises(ResearchGitError, match="observation hash"):
        list_video_observations(repo.path, asset_ids=[asset])
