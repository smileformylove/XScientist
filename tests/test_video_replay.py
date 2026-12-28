"""A grant only permits the explicitly mapped slices of a single run and video."""

import json
from copy import deepcopy
import time
from unittest.mock import patch

import pytest

from ai_scientist.protocol.schemas import schema_validator
from ai_scientist.protocol.canonical_json import canonical_content_hash
from xscientist.video_replay import validate_replay_report
from tests.test_video_retrieval import study, video_file
from xscientist import research_cli, research_run
from xscientist.research_actions import ResearchActionLedger
from xscientist.research_git import ResearchGitError
from xscientist.research_run import ResearchRunLedger
from xscientist.video_evidence import _VideoArtifacts, record_video_evidence
from xscientist.video_replay import _read_grant, replay_video_run, video_replay_template


def test_no_grant_access_without_explicit_authorization():
    with patch("xscientist.video_replay._read_grant", side_effect=AssertionError):
        for value in [False, 1, "true"]:
            with pytest.raises(ResearchGitError, match="explicit permission"):
                replay_video_run(
                    "unused",
                    "unused",
                    "unused",
                    allow_replay=value,
                    evidence_ids=[],
                    grant_path="unused",
                )


@pytest.mark.parametrize(
    "raw",
    [
        b'{"revoked":true,"revoked":false}',
        b'{"note":"private-canary"}',
        b"1" * 131073,
        b"[NaN]",
        b"[" * 1200 + b"]" * 1200,
        b"\xff",
    ],
)
def test_invalid_grant_is_rejected_without_echoing_path_or_body(tmp_path, raw):
    path = tmp_path / "private-canary.json"
    path.write_bytes(raw)
    with pytest.raises(ResearchGitError) as error:
        _read_grant(path)
    assert "canary" not in str(error.value)


@pytest.fixture
def session(study, tmp_path, monkeypatch):
    repo, asset = study
    saved = record_video_evidence(
        repo.path,
        asset,
        start_seconds=0,
        end_seconds=2,
        max_frames=4,
        result="private annotation",
    )
    evidence = saved["object"].object_id
    ticks = iter([1_000_000_000, 1_500_000_000, 1_750_000_000, 2_000_000_000])
    monkeypatch.setattr(research_run, "monotonic_ns", lambda: next(ticks))
    steps = ResearchRunLedger(repo, record_clock=True)
    refs = []
    for n in range(4):
        step = steps.append(
            "inspect", "step-" + str(n), "execute", "completed", {"ordinal": n}
        )
        refs.append(step["object_id"])
    grant = video_replay_template(repo.path, asset, "inspect")
    schema_validator("video_replay_grant").validate(grant)
    assert grant["revoked"] and not grant["windows"]
    grant.update(
        revoked=False,
        expires_at_unix=int(time.time()) + 3600,
        windows=[
            dict(
                start_ns="1000000000",
                end_ns="1500000000",
                start_seconds=0,
                end_seconds=0.5,
            ),
            dict(
                start_ns="1750000000",
                end_ns="2250000000",
                start_seconds=0.75,
                end_seconds=1.25,
            ),
        ],
    )
    path = tmp_path / "grant.json"

    def replay(**overrides):
        path.write_text(json.dumps({**grant, **overrides}))
        return replay_video_run(
            repo.path,
            asset,
            "inspect",
            evidence_ids=[evidence],
            grant_path=path,
            allow_replay=True,
            tolerance_ms=50,
        )

    return repo, asset, evidence, refs, path, grant, replay


def test_paused_events_and_frame_gaps_do_not_claim_coverage(session, capsys):
    repo, asset, evidence, refs, path, grant, replay = session
    report = replay()
    assert [item["step_ref"] for item in report["events"]] == [
        refs[0],
        refs[2],
        refs[3],
    ]
    assert refs[1] not in json.dumps(report)
    assert report["omitted_count"] == 1 and report["missing_count"] == 1
    assert report["matched_count"] == 2 and report["events"][1]["frame_ref"] is None
    assert report["needs_review"] and not report["scientific_promotion_allowed"]
    base = ["--repo", str(repo.path), "--run", "inspect", "--asset", asset]
    assert research_cli.main(["video", "replay-template", *base]) == 0
    assert json.loads(capsys.readouterr().out)["revoked"]
    assert (
        research_cli.main(
            [
                "video",
                "replay",
                *base,
                "--grant",
                str(path),
                "--evidence",
                evidence,
                "--allow-replay",
            ]
        )
        == 3
    )
    text = capsys.readouterr().out
    assert refs[1] not in text and "missing 1" in text


def test_external_status_has_to_cite_the_matched_frame_and_cannot_override_receipt(
    session,
):
    repo, asset, evidence, refs, path, grant, replay = session
    initial = replay()
    first = initial["events"][0]
    signal = {
        "step_ref": refs[0],
        "observed_status": "failed",
        "frame_ref": first["frame_ref"],
        "state_hash": "sha256:" + "f" * 64,
    }
    report = replay(signals=[signal])
    actual = report["events"][0]
    assert (
        actual["step_status"] == "completed" and actual["observed_status"] == "failed"
    )
    assert actual["conflict"] and report["conflict_count"] == 1
    assert report["needs_review"] and not report["scientific_promotion_allowed"]
    validate_replay_report(report)
    for mutation in (
        {"offset_ms": 51},
        {"offset_ms": 1},
        {"conflict": False},
        {"status": "missing_frame"},
        {"step_ref": report["events"][-1]["step_ref"]},
        {"raw_text": "private-canary"},
    ):
        changed = deepcopy(report)
        changed["events"][0].update(mutation)
        if mutation.get("conflict") is False:
            changed["conflict_count"] = 0
        changed.pop("report_hash")
        changed["report_hash"] = canonical_content_hash(changed)
        with pytest.raises(ResearchGitError):
            validate_replay_report(changed)
    for signals in (
        [signal, signal],
        [dict(signal, step_ref=refs[1])],
        [dict(signal, frame_ref=report["events"][-1]["frame_ref"])],
        [dict(signal, description="private-canary")],
    ):
        with pytest.raises(ResearchGitError):
            replay(signals=signals)


def test_corrupt_matched_frame_blocks_replay(session):
    repo, _, evidence, _, _, _, replay = session
    digest = repo.get(evidence)["payload"]["frames"][0]["artifact_hash"]
    _VideoArtifacts(repo).path(digest).write_bytes(b"broken")
    with pytest.raises(ResearchGitError):
        replay()


def test_revocation_during_frame_verification_blocks_release(session, monkeypatch):
    _, _, _, _, path, grant, replay = session
    original = _VideoArtifacts.frame_bytes

    def revoke(self, digest):
        path.write_text(json.dumps(dict(grant, revoked=True)))
        return original(self, digest)

    monkeypatch.setattr(_VideoArtifacts, "frame_bytes", revoke)
    with pytest.raises(ResearchGitError, match="revoked"):
        replay()


def test_wrong_action_cannot_be_attached_to_a_step(study, monkeypatch, tmp_path):
    repo, asset = study
    evidence = record_video_evidence(
        repo.path, asset, start_seconds=0, end_seconds=2, max_frames=1, result="sample"
    )["object"].object_id
    actions = ResearchActionLedger(repo)
    actions.begin("tool-1", "video.inspect", {"x": 1})
    action = actions.finish("tool-1", "completed", {"ok": True})
    monkeypatch.setattr(research_run, "monotonic_ns", lambda: 0)
    ResearchRunLedger(repo, record_clock=True).append(
        "run",
        "step",
        "inspect",
        "completed",
        {"x": 2},
        output_value={"ok": True},
        action_ref=action["object_id"],
    )
    grant = video_replay_template(repo.path, asset, "run")
    grant.update(
        revoked=False,
        expires_at_unix=int(time.time()) + 3600,
        windows=[
            dict(start_ns="0", end_ns="1000000000", start_seconds=0, end_seconds=1)
        ],
    )
    path = tmp_path / "grant.json"
    path.write_text(json.dumps(grant))
    with pytest.raises(ResearchGitError, match="action"):
        replay_video_run(
            repo.path,
            asset,
            "run",
            evidence_ids=[evidence],
            grant_path=path,
            allow_replay=True,
        )


def test_replay_grant_does_not_cover_steps_appended_after_it_was_issued(
    study, tmp_path, monkeypatch
):
    repo, asset = study
    ledger = ResearchRunLedger(repo, record_clock=True)
    monkeypatch.setattr(research_run, "monotonic_ns", lambda: 100)
    ledger.append("session", "one", "plan", "completed", {})
    grant = video_replay_template(repo.path, asset, "session")
    grant.update(
        revoked=False,
        expires_at_unix=int(time.time()) + 3600,
        windows=[
            dict(start_ns="0", end_ns="1000000000", start_seconds=0, end_seconds=1)
        ],
    )
    path = tmp_path / "grant.json"
    path.write_text(json.dumps(grant))
    ledger.append("session", "two", "execute", "completed", {})
    new = video_replay_template(repo.path, asset, "session")
    assert new["run_snapshot_hash"] != grant["run_snapshot_hash"]
    with pytest.raises(ResearchGitError, match="snapshot"):
        replay_video_run(
            repo.path,
            asset,
            "session",
            evidence_ids=[],
            grant_path=path,
            allow_replay=True,
        )
    records = ledger.history("session")
    records[-1]["relations"] = []
    with (
        patch.object(ResearchRunLedger, "history", return_value=records),
        pytest.raises(ResearchGitError, match="predecessor"),
    ):
        video_replay_template(repo.path, asset, "session")
