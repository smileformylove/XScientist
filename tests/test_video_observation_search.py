"""Find existing frame-cited answers and reuse them in a model-free review."""

import json
from unittest import mock

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash
from ai_scientist.utils.semantic_memory import estimate_text_tokens
from tests.test_video_inspection import evidence, inspect, provider
from tests.test_video_observation import response_for
from tests.test_video_retrieval import import_text, study, video_file
from xscientist import video_evidence
from xscientist.research_cli import main
from xscientist.research_git import ResearchGitError
from xscientist.research_workflow import run_research_workflow
from xscientist.video_catalog import (
    _event_matches,
    _finding_key,
    search_video_observations,
)
from xscientist.video_inspection import inspect_video_evidence


def _save(repo, provider, evidence_id, response):
    provider.chat.completions.create.return_value.choices[0].message.content = response
    return inspect(repo, evidence_id, provider, structured=True, commit=False)


def _point(evidence_id, timestamp):
    return {"evidence_id": evidence_id, "timestamp_seconds": timestamp}


def test_overlapping_cues_expire_at_their_own_end_and_crops_remain_separate():
    cues = [
        {"start_seconds": 0, "end_seconds": 2, "text": "火车"},
        {"start_seconds": 1, "end_seconds": 1.5, "text": "火车进站"},
    ]
    matches = _event_matches(cues, "火车进站", {0, 1, 1.5, 2})
    assert {t: hit["segment_index"] for t, hit in matches.items()} == {
        0: 0,
        1: 1,
        1.5: 0,
    }
    same_pixels = {
        "statement": "Light.",
        "frame_refs": [{**_point("item", 0), "artifact_hash": "identical"}],
    }
    assert (
        len(
            {
                _finding_key(same_pixels, {}),
                _finding_key(same_pixels, {"item": (("x", 0.0),)}),
                _finding_key(same_pixels, {"item": (("x", 0.5),)}),
            }
        )
        == 3
    )


def test_cli_locates_only_cited_points_and_budgets_whole_replay(
    study, tmp_path, provider, capsys
):
    repo, asset = study
    index = import_text(tmp_path, repo, asset)["object"].object_id
    item = evidence(repo, asset)
    early, late = _point(item, 0), _point(item, 1.5)
    response = {
        "findings": [
            {"statement": "Earlier frame canary.", "frame_refs": [early]},
            {"statement": "A bright dot appears.", "frame_refs": [late]},
            {"statement": "Red marker comparison.", "frame_refs": [early, late]},
        ],
        "gaps": ["The motion between frames is unclear."],
    }
    saved = _save(repo, provider, item, json.dumps(response))
    create = provider.chat.completions.create
    create.reset_mock()
    capsys.readouterr()
    head = repo.status()["head"]
    with mock.patch.object(
        video_evidence, "_run_media_tool", side_effect=AssertionError
    ):
        args = [
            "video",
            "observations",
            "--repo",
            str(repo.path),
            "--asset",
            asset,
            "--query",
            "red marker",
            "--start",
            "1.5",
            "--end",
            "1.75",
            "--event-index",
            index,
            "--limit",
            "1",
            "--json",
        ]
        assert main(args) == 0
        serialized = capsys.readouterr().out
        for private in (
            "Earlier frame canary",
            "Red marker comparison",
            "private-question",
            "private-footage",
            "private-transcript",
            str(tmp_path),
        ):
            assert private not in serialized
        report = json.loads(serialized)
        assert report["search_hash"] == canonical_content_hash(
            {k: v for k, v in report.items() if k != "search_hash"}
        )
        assert (
            report["source_content_hash"] == repo.get(asset)["payload"]["content_hash"]
        )
        assert report["observation_refs"] == [saved["observation_ref"]]
        assert report["workflow_replays_full_observation"] is True
        assert report["event_index_ref"] == index
        (row,) = report["observations"]
        assert row["omitted_finding_count"] == 2
        assert main(args[:-1]) == 0
        shown = capsys.readouterr().out
        assert "Replay includes 2 additional findings" in shown
        assert "Earlier frame canary" not in shown
        assert row["gaps"] == response["gaps"]
        assert row["scientific_status"] == "unverified_model_response"
        (finding,) = row["findings"]
        assert finding["finding_index"] == 1
        assert finding["statement_score"] == 0
        assert (
            finding["frame_refs"] == saved["observation"]["findings"][1]["frame_refs"]
        )
        cue = finding["event_match"]
        assert cue["segment_index"] == 1 and cue["timestamp_seconds"] == 1.5
        assert cue["start_seconds"] == 1 and cue["end_seconds"] == 1.75
        assert cue["score"] > 0
        # Neither a nearby frame nor a comparison straddling the window qualifies.
        for kwargs in (
            {"start_seconds": 1.5},
            {"start_seconds": 1, "end_seconds": 1.5, "event_index_id": index},
        ):
            assert not search_video_observations(
                repo.path, asset, "red marker", **kwargs
            )["observation_refs"]
        budget = report["estimated_replay_tokens"]
        assert main([*args, "--budget-tokens", str(budget - 1)]) == 0
        blocked = json.loads(capsys.readouterr().out)
        assert not blocked["observation_refs"] and blocked["skipped_for_budget"] == 1
        assert repo.status()["head"] == head

        def respond(role, _prompt, request):
            view = request["video"]
            assert estimate_text_tokens(view) == budget
            assert view["remaining_calls"] == view["remaining_decodes"] == 0
            (restored,) = view["results"]
            assert restored["reused"] is True
            assert restored["findings"] == saved["observation"]["findings"]
            if role == "judge":
                return {
                    "summary": "The cited frame shows a bright dot.",
                    "verdict": "sufficient",
                    "source_ids": [asset],
                    "observation_refs": report["observation_refs"],
                }
            if request["recent"]:
                return {"action": "stop", "reason": "The saved frame suffices."}
            return {
                "action": "delegate",
                "role": "judge",
                "assignment": "Check the dot at 1.5 seconds.",
                "target_ids": [asset],
            }

        review = run_research_workflow(
            repo.path,
            run_id="reuse-by-event",
            task="Is there a dot at the red marker?",
            target_ids=[asset],
            video_observation_refs=report["observation_refs"],
            max_dispatches=1,
            responder=respond,
        )
        assert review["status"] == "completed"
    create.assert_not_called()


def test_aliases_deduplicate_without_losing_conflicts_or_distinct_times(
    study, provider
):
    repo, asset = study
    first = evidence(repo, asset)
    alias = video_evidence.record_video_evidence(
        repo.path,
        asset,
        start_seconds=0,
        end_seconds=2,
        max_frames=4,
        result="Another reference to the same frames.",
    )["object"].object_id
    assert alias != first
    for item, time, statement in (
        (first, 0, "Lamp on."),
        (alias, 0, "Lamp on."),
        (first, 0, "Lamp off."),
        (first, 1.5, "Lamp on."),
    ):
        _save(
            repo, provider, item, response_for(_point(item, time), statement=statement)
        )
    _save(
        repo, provider, first, json.dumps({"findings": [], "gaps": ["Lamp unknown."]})
    )
    with mock.patch.object(
        video_evidence,
        "_verify_pointer_object",
        wraps=video_evidence._verify_pointer_object,
    ) as verify:
        result = search_video_observations(repo.path, asset, "lamp")
    assert result["match_count"] == 4 and result["omitted_count"] == 1
    assert len(result["observation_refs"]) == 3
    assert {
        (hit["statement"], hit["frame_refs"][0]["timestamp_seconds"])
        for row in result["observations"]
        for hit in row["findings"]
    } == {
        ("Lamp on.", 0),
        ("Lamp off.", 0),
        ("Lamp on.", 1.5),
    }
    digests = [call.args[1] for call in verify.call_args_list]
    assert len(digests) == len(set(digests)) == 3
    limited = search_video_observations(repo.path, asset, "lamp", limit=1)
    assert limited["observation_refs"] == result["observation_refs"][:1]
    assert limited["omitted_count"] == 3


def test_wrong_source_joint_inspection_and_changed_bytes(
    study, video_file, tmp_path, provider
):
    repo, asset = study
    other = video_evidence.register_video_asset(
        repo.path, video_file, title="Different asset with identical bytes"
    )["object"].object_id
    index = import_text(tmp_path, repo, asset)["object"].object_id
    first, second = evidence(repo, asset), evidence(repo, other)
    response = response_for(_point(first, 0), statement="Bright pixels.")
    provider.chat.completions.create.return_value.choices[0].message.content = response
    inspect_video_evidence(
        repo.path,
        [first, second],
        frame_refs=[
            {"evidence_id": first, **repo.get(first)["payload"]["frames"][0]},
            {"evidence_id": second, **repo.get(second)["payload"]["frames"][2]},
        ],
        message="Compare.",
        client=provider,
        model="openai_compat/glm-5.3",
        structured=True,
        commit=False,
    )
    assert not search_video_observations(repo.path, asset, "bright")["observations"]
    with pytest.raises(ResearchGitError, match="selected asset"):
        search_video_observations(repo.path, other, "bright", event_index_id=index)
    _save(repo, provider, first, response)
    assert not search_video_observations(repo.path, other, "bright")["observations"]
    for digest in (
        repo.get(index)["payload"]["content_hash"],
        repo.get(first)["payload"]["frames"][0]["artifact_hash"],
        repo.get(asset)["payload"]["content_hash"],
    ):
        path = video_evidence._blob(repo, digest)
        raw = path.read_bytes()
        path.write_bytes(bytes([raw[0] ^ 1]) + raw[1:])
        with pytest.raises(ResearchGitError, match="hash mismatch"):
            search_video_observations(repo.path, asset, "bright", event_index_id=index)
        path.write_bytes(raw)


def test_query_controls_are_explicit_and_bounded(study, capsys):
    repo, asset = study
    for kwargs in (
        {"limit": True},
        {"limit": 5},
        {"budget_tokens": 0},
        {"budget_tokens": 8193},
        {"start_seconds": float("nan")},
        {"start_seconds": 1, "end_seconds": 1},
        {"end_seconds": 2.1},
    ):
        with pytest.raises(ResearchGitError):
            search_video_observations(repo.path, asset, "dot", **kwargs)
    for query in (" ", "a" * 513):
        with pytest.raises(ResearchGitError):
            search_video_observations(repo.path, asset, query)
    for args in (
        ["--query", "lamp"],
        ["--query", "lamp", "--asset", asset, "--asset", asset],
        ["--start", "0", "--asset", asset],
        ["--event-index", asset],
    ):
        assert main(["video", "observations", "--repo", str(repo.path), *args]) == 2
        assert "observation search" in capsys.readouterr().err
