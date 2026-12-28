"""Exercise native ARA commits, measured outcomes and video evidence."""

import shutil
from copy import deepcopy

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from tests.test_research_workflow import _repo
from tests.test_video_actions import Encoder, _perfect_review, window
from tests.test_video_motion import clip
from xscientist.research_commands import save_experiment, save_evidence
from xscientist.research_git import ResearchGitError
from xscientist.research_vcs import ResearchRepository
from xscientist.video_actions import (
    action_request,
    search_video_actions,
    confirm_video_action,
)
from xscientist import research_method_assets as ara

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="Git is required")
SOURCE = digest("first")
FRESH = digest("fresh")
SELECT = dict(domain="digits", source_hash=FRESH, methods=["norm", "raw"])
METRICS = dict(
    method="norm",
    domain="digits",
    source_hash=SOURCE,
    candidate_accuracy=0.7,
    baseline_accuracy=0.6,
    replication_candidate_accuracy=0.65,
    replication_baseline_accuracy=0.54,
    quality=0.9,
)


def _measurement(repo, extra=None, *, datasets=None, forged=None):
    metrics = {**METRICS, **(extra or {})}
    attempt = save_experiment(
        str(repo.path),
        summary="Measure held-out accuracy.",
        status="completed",
        metrics=metrics,
        dataset_hashes=datasets or [metrics["source_hash"]],
        commit=False,
    )["object"]
    evidence = save_evidence(
        str(repo.path),
        result_summary="Paired results.",
        attempt_ids=[attempt.object_id],
        metrics={**metrics, **(forged or {})},
        commit=False,
    )["object"]
    return dict(
        method=metrics["method"],
        domain=metrics["domain"],
        source_hash=metrics["source_hash"],
        gain=0.1,
        replication_gain=0.11,
        quality=metrics["quality"],
        evidence_id=evidence.object_id,
    )


def _commit(repo):
    repo.commit(stage="evidence", subject="Save trial data")


def test_committed_history_and_source_isolation(tmp_path):
    repo = _repo(tmp_path)
    request = _measurement(repo)
    with pytest.raises(ResearchGitError, match="committed"):
        ara.record_method_outcome(repo, **request)
    _commit(repo)
    receipt = ara.record_method_outcome(repo, **request)
    assert not ara.record_method_outcome(repo, **request).created
    assert ara.method_history(repo, **SELECT) == []
    _commit(repo)
    history = ara.method_history(repo, **SELECT)
    assert len(history) == 1 and history[0].keys() == request.keys()
    assert history[0]["gain"] == pytest.approx(0.1)
    assert history[0]["replication_gain"] == pytest.approx(0.11)
    assert ara.method_history(repo, **{**SELECT, "source_hash": SOURCE}) == []
    other = {**SELECT, "domain": "credit"}
    assert ara.method_history(repo, **other) == []
    assert ara.method_history(repo, include_other_domains=True, **other) == history
    for mismatch in (
        {"gain": 0.3},
        {"domain": "credit"},
        {"source_hash": FRESH},
        {"replication_gain": False},
        {"quality": 1},
    ):
        with pytest.raises(ResearchGitError):
            ara.record_method_outcome(repo, **{**request, **mismatch})
    repo.record(
        "evidence",
        {"result": "Correction."},
        state="completed",
        relations=[{"type": "supersedes", "target": request["evidence_id"]}],
    )
    _commit(repo)
    assert ara.method_history(repo, **SELECT) == []
    receipt.path.unlink()
    with pytest.raises(ResearchGitError, match="modified or deleted"):
        ara.method_history(repo, **SELECT)


def test_reject_changed_measurement_and_dataset_alias(tmp_path):
    repo = _repo(tmp_path)
    wrong_source = _measurement(repo, datasets=[FRESH])
    wrong_metric = _measurement(repo, forged={"quality": 0.55})
    multiple = _measurement(repo, datasets=[SOURCE, FRESH])
    _commit(repo)
    for kwargs in (wrong_source, wrong_metric):
        with pytest.raises(ResearchGitError):
            ara.record_method_outcome(repo, **kwargs)
    ara.record_method_outcome(repo, **multiple)
    _commit(repo)
    assert ara.method_history(repo, **SELECT) == []
    assert (
        len(ara.method_history(repo, **{**SELECT, "source_hash": digest("other")})) == 1
    )


def test_repeat_votes_and_forged_observation(tmp_path):
    repo = _repo(tmp_path)
    request = _measurement(repo)
    alias = _measurement(repo, {"run": 2})
    _commit(repo)
    ara.record_method_outcome(repo, **request)
    rec = ara.record_method_outcome(repo, **alias)
    _commit(repo)
    assert len(ara.method_history(repo, **SELECT)) == 1
    forged = repo.get(rec.object_id)
    forged["payload"]["metrics"]["gain"] = 1
    repo.record(
        "observation",
        forged["payload"],
        state="completed",
        relations=forged["relations"],
    )
    _commit(repo)
    with pytest.raises(ResearchGitError, match="replay"):
        ara.method_history(repo, **SELECT)


def test_visual_receipts_are_bound_but_still_unverified(window):
    path, asset_id, steps = window
    repo = ResearchRepository(path)
    search = search_video_actions(path, asset_id, steps=steps, encoder=Encoder())
    req = action_request(path, asset_id, steps=steps)
    opts = dict(
        asset_id=asset_id, steps=steps, search=search, search_hash=search["search_hash"]
    )
    bare = ara.record_action_evidence(repo, **opts)
    assert repo.get(bare.object_id)["payload"]["confirmation"] == "unreviewed"
    review = _perfect_review(req, steps)
    confirmation = confirm_video_action(
        path, **opts, review=review, review_hash=digest(review)
    )
    confirmed = {
        **opts,
        "confirmation": confirmation,
        "confirmation_hash": confirmation["confirmation_hash"],
    }
    obj = ara.record_action_evidence(repo, **confirmed)
    payload = repo.get(obj.object_id)["payload"]
    assert (
        payload["verification_status"] == "unverified_observation"
        and payload["confirmation"] == "supported"
    )
    assert payload["samples"] == search["results"][0]["samples"]
    assert (
        payload["first_after_seconds"] == 1.3 and payload["last_before_seconds"] == 1.2
    )
    assert not payload["continuous_coverage_established"]
    assert "private-" not in str(payload)
    for bad in (
        dict(steps=steps[::-1]),
        dict(search_hash=digest("forged")),
        dict(confirmation_hash=None),
    ):
        with pytest.raises(ResearchGitError):
            ara.record_action_evidence(repo, **{**confirmed, **bad})
    altered = deepcopy(search)
    event = altered["results"][0]
    event["first_after_seconds"] = 1.4
    del event["event_hash"]
    event["event_hash"] = digest(
        [search["request_hash"], search["query_hash"], search["policy_hash"], event]
    )
    del altered["search_hash"]
    altered["search_hash"] = digest(altered)
    with pytest.raises(ResearchGitError, match="samples"):
        ara.record_action_evidence(
            repo, **{**opts, "search": altered, "search_hash": altered["search_hash"]}
        )
    bad = dict(confirmation, step_support=[0, 0])
    del bad["confirmation_hash"]
    bad["confirmation_hash"] = digest(bad)
    with pytest.raises(ResearchGitError, match="votes"):
        ara.record_action_evidence(
            repo, **opts, confirmation=bad, confirmation_hash=bad["confirmation_hash"]
        )
    _commit(repo)
    request = _measurement(
        repo,
        {
            "visual_evidence_id": obj.object_id,
            "source_hash": search["source_content_hash"],
        },
    )
    _commit(repo)
    with pytest.raises(ResearchGitError, match="measured experiment"):
        ara.record_method_outcome(repo, **{**request, "evidence_id": obj.object_id})
    outcome = ara.record_method_outcome(repo, **request)
    _commit(repo)
    assert {"type": "cites", "target": obj.object_id} in repo.get(outcome.object_id)[
        "relations"
    ]
    assert len(ara.method_history(repo, **SELECT)) == 1
    repo.record(
        "evidence",
        {"result": "Supersede old frames."},
        state="completed",
        relations=[
            {"type": "supersedes", "target": req["frame_refs"][0]["evidence_id"]}
        ],
    )
    _commit(repo)
    assert not ara.method_history(repo, **SELECT)
    with pytest.raises(ResearchGitError):
        ara.record_action_evidence(repo, **confirmed)
