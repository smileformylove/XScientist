"""A text locator is a scoped retrieval cue, never an accepted observation."""

from __future__ import annotations

import json

import pytest

from ai_scientist.protocol.schemas import schema_validator
from ai_scientist.utils.semantic_memory import estimate_text_tokens
from tests.test_video_retrieval import import_text, study, video_file
from xscientist import research_cli
from xscientist.research_git import ResearchGitError
from xscientist.research_run import ResearchRunLedger
from xscientist.video_evidence import TIME_ORIGIN, register_video_asset
from xscientist.video_workflow import VideoReview, video_refs


def _index(tmp_path, repo, asset, kind):
    body = {
        "time_origin": TIME_ORIGIN,
        "segments": [
            {
                "start_seconds": n / 10,
                "end_seconds": (n + 1) / 10,
                "text": "marker password=fake-value" if n == 7 else "something else",
            }
            for n in range(12)
        ],
    }
    return import_text(tmp_path, repo, asset, body=body, kind=kind)["object"].object_id


def test_index_locators_are_redacted_bounded_and_scoped(study, tmp_path, video_file):
    repo, asset = study
    other = register_video_asset(repo.path, video_file, title="A second run")[
        "object"
    ].object_id
    ids = [_index(tmp_path, repo, asset, "ocr"), _index(tmp_path, repo, other, "shot")]

    def review(targets):
        return VideoReview(
            repo,
            targets,
            client=object(),
            model="fake",
            observation_refs=[],
            index_refs=ids,
            task="marker",
            max_calls=1,
            max_frames=8,
            max_decodes=2,
        )

    with pytest.raises(ResearchGitError, match="targeted asset"):
        review([asset])
    scoped = review([asset, other])
    both = scoped.view([asset, other])
    assert set(video_refs(both)) == set(ids)
    assert {cue["asset_id"] for cue in both["cues"][:2]} == {asset, other}
    assert len(both["cues"]) == 8
    assert both["omitted_cues"] == 16
    only = scoped.view([asset])
    schema_validator("video_workflow").validate(only)
    assert video_refs(only) == ids[:1]
    assert only["omitted_cues"] == 4
    assert other not in json.dumps(only)
    assert "fake-value" not in json.dumps(only)
    first = only["cues"][0]
    assert first["start_seconds"] == 0.7
    assert first["verification_status"] == "unverified_source_text"
    assert not only["results"]
    shortened = scoped.view([asset], budget_tokens=estimate_text_tokens(only) - 1)
    assert shortened["omitted_cues"] == 5 and len(shortened["cues"]) == 7
    assert scoped.view([asset]) == only


def test_workflow_records_explicit_cue_refs_without_billing_a_visual_call(
    study, tmp_path, monkeypatch, capsys
):
    from ai_scientist import vlm

    repo, asset = study
    index = _index(tmp_path, repo, asset, "ocr")
    received = []

    def respond(role, prompt, request):
        received.append(request)
        return {"action": "wait", "reason": "Confirm the trigger before decoding."}

    monkeypatch.setattr(vlm, "create_client", lambda model: (object(), model))
    monkeypatch.setattr(
        research_cli, "_workflow_model_responder", lambda model: respond
    )
    assert (
        research_cli.main(
            [
                "workflow",
                "run",
                "cue-review",
                "--target",
                asset,
                "--repo",
                str(repo.path),
                "--task",
                "Check the marker",
                "--model",
                "fake",
                "--video-model",
                "fake",
                "--video-index",
                index,
                "--json",
            ]
        )
        == 3
    )
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "waiting"
    assert received[0]["video"]["cues"][0]["index_ref"] == index
    rows = ResearchRunLedger(repo).history("cue-review")
    assert index in rows[0]["payload"]["context_refs"]
    assert index in rows[1]["payload"]["context_refs"]
    assert "fake-value" not in json.dumps([report, received, rows])
    assert "marker password" not in json.dumps(rows)
