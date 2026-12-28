"""Distill only reviewed, correctly bound, closed action histories."""

from __future__ import annotations

import json
import shutil

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash
from tests.test_research_workflow import _delegate, _repo
from xscientist.research_actions import ResearchActionLedger
from xscientist.research_git import ResearchGitError
from xscientist.research_run import ResearchRunLedger
from xscientist.research_workflow import run_research_workflow
from xscientist.skill_distill import distill_skill

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="Git is required")


def _action(repo, run_id, kind, *, status="completed", refs=(), **overrides):
    actions = ResearchActionLedger(repo)
    action_id = f"{run_id}-{kind}"
    request = {"prompt": "private-canary /tmp/private-path", "stage": kind}
    result = {"result": "private-canary"} if status == "completed" else None
    actions.begin(action_id, kind, request, consumes=refs)
    receipt = actions.finish(action_id, status, result)
    fields = dict(
        step_type=kind,
        status=status,
        input_value=request,
        output_value=result,
        action_ref=receipt["object_id"],
        context_refs=refs,
    )
    return ResearchRunLedger(repo).append(run_id, kind, **{**fields, **overrides})


def _stop(repo, run_id, refs=()):
    return ResearchRunLedger(repo).append(
        run_id,
        "stop",
        "stop",
        "completed",
        {},
        output_value={"done": True},
        context_refs=refs,
    )


def reviewed_run(repo, run_id="review", *, input_value=None):
    """Minimal real four-step ledger fixture for downstream skill tests."""
    plan = ResearchRunLedger(repo).append(
        run_id,
        "plan",
        "plan",
        "completed",
        {"sample": 1} if input_value is None else input_value,
        output_value={"criteria": "Check samples."},
    )
    inspected = _action(repo, run_id, "inspect")
    judged = _action(repo, run_id, "judge", refs=[inspected["object_id"]])
    return [plan, inspected, judged, _stop(repo, run_id, [judged["object_id"]])]


def _distill(repo, run_id="review", **options):
    return distill_skill(
        repo,
        run_id,
        **{"skill_id": "check-samples", "domain": "measurement", **options},
    )


def test_same_procedure_discards_run_specific_content_and_keeps_provenance(tmp_path):
    repo = _repo(tmp_path)
    rows = reviewed_run(repo, "first", input_value={"directory": "/tmp/experiment-a"})
    reviewed_run(repo, "second", input_value={"directory": "/tmp/experiment-b"})
    before = repo.status()
    a, b = _distill(repo, "first"), _distill(repo, "second")
    assert repo.status() == before
    assert a["step_refs"] == [row["object_id"] for row in rows]
    assert a["action_refs"] == [row["payload"]["action_ref"] for row in rows[1:3]]
    assert a["input_hashes"] == sorted({row["payload"]["input_hash"] for row in rows})
    assert a["run_snapshot_hash"] == canonical_content_hash(a["step_refs"])
    assert a["run_snapshot_hash"] != b["run_snapshot_hash"]
    assert a["skill_type"] == "procedure_template"
    text = a["markdown"]
    assert text == b["markdown"]
    _, frontmatter, body = text.split("---")
    name, description = frontmatter.strip().splitlines()
    assert name == 'name: "check-samples"'
    assert description.startswith("description: ") and "measurement" in description
    assert (
        body.index("Define the question")
        < body.index("Compare each")
        < body.index("Review the findings")
    )
    for hidden in (
        "private-canary",
        "first",
        "/tmp",
        "sha256:",
        "rso-",
        "experiment-a",
    ):
        assert hidden not in text


def test_action_order_changes_the_template(tmp_path):
    repo = _repo(tmp_path)
    for run_id, order in (("a", ("inspect", "execute")), ("b", ("execute", "inspect"))):
        for kind in order:
            latest = _action(repo, run_id, kind)
        _action(repo, run_id, "judge", refs=[latest["object_id"]])
        _stop(repo, run_id)
    a, b = (_distill(repo, key)["markdown"] for key in ("a", "b"))
    assert a.index("Compare each") < a.index("action inputs")
    assert b.index("action inputs") < b.index("Compare each")


@pytest.mark.parametrize(
    "value", ["", "Bad", "a_b", "one--two", "-bad", "a" * 65, "test\n---", None]
)
def test_unsafe_names_and_domains_are_rejected_before_reading_history(value):
    for key in ("domain", "skill_id"):
        with pytest.raises(ResearchGitError, match="slug"):
            _distill(None, **{key: value})


def test_clocked_workflow_repair_becomes_a_conditional_strategy(tmp_path):
    repo = _repo(tmp_path)
    target = repo.record("evidence", {"summary": "private-canary"}).object_id
    routes = iter(
        [
            _delegate("inspector", target),
            _delegate("repair_planner", target),
            _delegate("inspector", target),
            _delegate("judge", target),
            {"action": "stop", "reason": "The new evidence answers the question."},
        ]
    )
    inspections = iter(
        [
            {"invalid": "private-canary"},
            {
                "summary": "Repeat",
                "observations": [{"statement": "Repeat", "source_ids": [target]}],
                "gaps": [],
            },
        ]
    )

    def answer(role, _prompt, _request):
        if role == "coordinator":
            return next(routes)
        if role == "inspector":
            return next(inspections)
        if role == "repair_planner":
            return {
                "summary": "Repeat",
                "repairs": ["Check the sample again"],
                "source_ids": [target],
            }
        return {
            "summary": "Sufficient",
            "verdict": "sufficient",
            "source_ids": [target],
        }

    report = run_research_workflow(
        repo.path,
        run_id="recovered",
        task="Review the repeat sample.",
        target_ids=[target],
        max_dispatches=4,
        responder=answer,
        record_clock=True,
    )
    assert report["status"] == "completed"
    result = _distill(repo, "recovered")
    assert result["skill_type"] == "repair_strategy"
    assert len(result["action_refs"]) == len(report["calls"])
    text = result["markdown"]
    assert "If a check fails" in text and "Pause if" in text
    assert "private-canary" not in text and "Check the sample again" not in text
    assert report["clock"]["clock_id"] not in text


def test_bound_action_retry_needs_fresh_review(tmp_path):
    repo = _repo(tmp_path)
    failed = _action(repo, "review", "inspect", status="timed_out")
    ledger = ResearchActionLedger(repo)
    original = repo.get(failed["payload"]["action_ref"])["payload"]
    ledger.begin("review-inspect", "inspect", original["input_hash"], retry=True)
    finished = ledger.finish("review-inspect", "completed", {"result": "ok"})
    retry = ResearchRunLedger(repo).append(
        "review",
        "retry",
        "inspect",
        "completed",
        original["input_hash"],
        action_ref=finished["object_id"],
        output_value=finished["payload"]["output_hash"],
    )
    _action(repo, "review", "judge", refs=[retry["object_id"]])
    _stop(repo, "review")
    strategy = _distill(repo)
    assert strategy["skill_type"] == "repair_strategy"
    assert "timed out" in strategy["markdown"]


def test_independent_review_must_cover_the_actual_result_and_be_disjoint(tmp_path):
    repo = _repo(tmp_path)
    target = _action(repo, "review", "execute")["object_id"]
    for run_id, reviewer in (
        ("review", "agent:review"),
        ("self", "agent:xscientist"),
        ("unrelated", "agent:review"),
    ):
        step = (
            target
            if run_id == "review"
            else _action(repo, run_id, "execute")["object_id"]
        )
        evaluation = repo.record(
            "review",
            {"summary": "private-canary", "status": "verified"},
            state="verified",
            relations=[
                {
                    "type": "evaluates",
                    "target": target if run_id == "unrelated" else step,
                }
            ],
            actor={"actor_id": reviewer, "authority": "independent_evaluator"},
        )
        _stop(repo, run_id, [evaluation.object_id])
    assert "independent assessment" in _distill(repo)["markdown"]
    for run_id in ("self", "unrelated"):
        with pytest.raises(ResearchGitError, match="independent"):
            _distill(repo, run_id)


@pytest.mark.parametrize(
    "change",
    [
        {"step_type": "execute"},
        {"input_value": {"other": 1}},
        {"output_value": "unrelated"},
        {"requires_human": True},
    ],
)
def test_action_binding_cannot_be_relabelled(tmp_path, change):
    repo = _repo(tmp_path)
    _action(repo, "review", "inspect", **change)
    _action(repo, "review", "judge")
    _stop(repo, "review")
    with pytest.raises(ResearchGitError):
        _distill(repo)


def test_missing_predecessor_cannot_be_replaced_by_a_valid_step_hash(tmp_path):
    repo = _repo(tmp_path)
    inspected = _action(repo, "review", "inspect")
    _action(repo, "review", "judge")
    # Keep a valid, individually hashed Research Object but link to the wrong predecessor.
    stop = _stop(repo, "other")["payload"]
    stop.update(run_id="review", sequence=2)
    stop.pop("step_hash")
    stop["step_hash"] = canonical_content_hash(stop)
    repo.record(
        "research_run",
        stop,
        state="completed",
        relations=[{"type": "supersedes", "target": inspected["object_id"]}],
    )
    with pytest.raises(ResearchGitError, match="predecessor"):
        _distill(repo)


def test_damaged_step_is_rejected_even_with_a_terminal_judgment(tmp_path):
    repo = _repo(tmp_path)
    rows = reviewed_run(repo)
    path = (
        repo.path
        / ".xscientist"
        / "objects"
        / "research_run"
        / (rows[0]["object_id"] + ".json")
    )
    data = json.loads(path.read_text())
    data["payload"]["step_hash"] = canonical_content_hash({})
    path.write_text(json.dumps(data))
    with pytest.raises(ResearchGitError):
        _distill(repo)


def test_missing_judgment_incomplete_history_and_unresolved_failures(tmp_path):
    repo = _repo(tmp_path)
    _action(repo, "pending", "inspect")
    with pytest.raises(ResearchGitError, match="stop"):
        _distill(repo, "pending")
    _stop(repo, "pending")
    with pytest.raises(ResearchGitError, match="judge"):
        _distill(repo, "pending")
    _action(repo, "failed", "execute", status="failed")
    _action(repo, "failed", "inspect")
    _action(repo, "failed", "judge")
    _stop(repo, "failed")
    with pytest.raises(ResearchGitError, match="unresolved"):
        _distill(repo, "failed")


def test_real_judge_only_workflow_has_a_completed_source_review(tmp_path):
    repo = _repo(tmp_path)
    target = repo.record(
        "evidence", {"summary": "An existing reviewable result."}
    ).object_id

    def respond(role, _prompt, request):
        if role == "coordinator":
            if not request["recent"]:
                return _delegate("judge", target)
            return {"action": "stop", "reason": "Reviewed."}
        return {"summary": "Reviewed.", "source_ids": [target], "verdict": "sufficient"}

    report = run_research_workflow(
        repo.path,
        run_id="review",
        task="Check the existing result.",
        target_ids=[target],
        responder=respond,
        max_dispatches=1,
    )
    assert report["status"] == "completed"
    result = _distill(repo)
    assert result["skill_type"] == "procedure_template"
    assert result["step_refs"][-1] == report["terminal_step_ref"]
    assert result["markdown"].count("Review the findings") == 1


def test_a_judge_of_an_earlier_result_cannot_validate_the_latest_work(tmp_path):
    repo = _repo(tmp_path)
    old = _action(repo, "review", "inspect")
    _action(repo, "review", "execute")
    _action(repo, "review", "judge", refs=[old["object_id"]])
    _stop(repo, "review")
    with pytest.raises(ResearchGitError, match="judge"):
        _distill(repo)


def test_video_instructions_come_from_the_bound_action_type(tmp_path):
    repo = _repo(tmp_path)
    sample = _action(repo, "review", "video.inspect", step_type="inspect")
    _action(repo, "review", "judge", refs=[sample["object_id"]])
    _stop(repo, "review")
    text = _distill(repo)["markdown"]
    assert "sampled video frames" in text and "timestamps" in text


def test_an_unlinked_repair_and_another_inspection_do_not_resolve_a_failure(tmp_path):
    repo = _repo(tmp_path)
    _action(repo, "review", "inspect", status="failed")
    _action(repo, "review", "repair")
    _action(repo, "review", "video.inspect", step_type="inspect")
    _action(repo, "review", "judge")
    _stop(repo, "review")
    with pytest.raises(ResearchGitError, match="unresolved"):
        _distill(repo)
