"""Skill retirement signals are computed from receipts in ledger order."""

from copy import deepcopy
import shutil

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from tests.test_research_workflow import _repo
from tests.test_skill_protocol import _event
from xscientist.research_actions import ResearchActionLedger
from xscientist.research_context import record_research_context_snapshot
from xscientist.research_git import ResearchGitError
from xscientist.research_run import ResearchRunLedger
from xscientist.research_vcs import ResearchRepository
from xscientist.skill_health import measure_skill_use, skill_health


def test_window_needs_five_independent_conclusions_and_three_failures():
    def observed(case, outcome):
        return {
            "case_hash": digest(case),
            "outcome": outcome,
            "observation_ref": "ignored",
        }

    rows = [observed(i, "failure") for i in range(3)]
    rows.extend(
        [observed(0, "failure"), observed(3, "success"), observed(4, "inconclusive")]
    )
    assert not skill_health(rows)["retire"]
    rows += [observed(0, "success"), observed(4, "success")]
    assert skill_health(rows) == {
        "window_size": 5,
        "failure_threshold": 3,
        "samples": 5,
        "successes": 2,
        "failures": 3,
        "duplicates": 2,
        "inconclusive": 1,
        "case_hashes": [digest(i) for i in range(5)],
        "retire": True,
    }
    rows += [observed(5, "success"), observed(0, "failure")]
    before = deepcopy(rows)
    report = skill_health(rows)
    assert rows == before
    assert report["case_hashes"] == [digest(i) for i in range(1, 6)]
    assert report["failures"] == 2 and not report["retire"]
    assert not skill_health([])["retire"]


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    if not shutil.which("git"):
        pytest.skip("Git is required")
    repo = _repo(tmp_path_factory.mktemp("health"))
    target = repo.record("evidence", {"summary": "private sample"}).object_id
    context = record_research_context_snapshot(repo, target_ids=[target])
    # The library verifies eligibility and selection history separately. These
    # typed objects isolate this layer's version and workflow bindings.
    pins = []
    for name in ("inspect-samples", "inspect-units"):
        artifact = digest(name)
        payload = _event(
            skill_id=name,
            skill_artifact_hash=artifact,
            content_hash=artifact,
            artifact_hashes=[artifact],
        )
        version = repo.record("source_snapshot", payload, state="completed")
        selected = repo.record(
            "source_snapshot",
            _event(
                "select",
                skill_id=name,
                sequence=1,
                previous_ref=version.object_id,
                version_ref=version.object_id,
                reason_code="validated",
            ),
            state="completed",
        )
        pins.append((repo.get(version.object_id), selected.object_id))
    return repo, repo.get(context.object_id), pins


def _trace(study, tmp_path, *, mode="selected", error=None, combined=False, omit=None):
    original, context, pins = study
    repo = ResearchRepository(shutil.copytree(original.path, tmp_path / "study"))
    steps, actions = ResearchRunLedger(repo), ResearchActionLedger(repo)
    chosen = pins[: 2 if combined else 1]
    labels = [
        {
            "skill_id": version["payload"]["skill_id"],
            "skill_artifact_hash": version["payload"]["skill_artifact_hash"],
            "use": "activated",
        }
        for version, _ in chosen
    ]
    plan = steps.append(
        "native",
        "workflow-start",
        "plan",
        "completed",
        "private case",
        output_value={"controls": {}},
        context_refs=[] if omit == "selection" else [ref for _, ref in chosen],
        skill_mode=mode,
        skill_trial=None if mode == "automatic" else dict(labels[0], use="selected"),
    )
    prior = plan
    roles = ["coordinator", "inspector", "coordinator"]
    if not error:
        roles += ["judge", "coordinator"]
    for index, role in enumerate(roles, 1):
        actor = f"agent:workflow-{role}"
        name = "workflow-" + digest(["native", index])[7:]
        kind = (
            "delegate"
            if role == "coordinator"
            else "inspect" if role == "inspector" else "judge"
        )
        if index == len(roles):
            kind = "plan"
        refs = [context["object_id"]]
        handoff = []
        if role == "inspector" and omit != "version":
            refs.extend(version["object_id"] for version, _ in chosen)
        if role == "judge" and omit != "review":
            handoff = [work["object_id"]]
            refs.extend(handoff)
        agent = {
            "role": role,
            "context_hash": context["payload"]["context_hash"],
            "prompt_hash": digest(role),
            "contract_hash": digest(["contract", role]),
            "handoff_step_refs": handoff,
        }
        inputs = {"agent_call": agent, "request": "private request"}
        code = error if role == "inspector" else None
        status = "failed" if code else "completed"
        output = None if code else {"private reply": index}
        late = role == "inspector" and omit == "dispatch"
        actions.begin(
            name,
            f"workflow.{role}",
            inputs,
            consumes=[context["object_id"]] if late else refs,
            actor_id=actor,
            parent_action_id=(
                None
                if role == "coordinator"
                else "workflow-" + digest(["native", index - 1])[7:]
            ),
        )
        result = actions.finish(
            name,
            status,
            output,
            error_code=code,
            actor_id=actor,
            consumes=refs if late else [],
        )
        prior = steps.append(
            "native",
            f"workflow-call-{index}",
            kind,
            status,
            inputs,
            output_value=output,
            error_code=code,
            context_refs=refs,
            actor_id=actor,
            action_ref=result["object_id"],
            agent_call=agent,
            skill_trial=labels[0] if role == "inspector" and not combined else None,
            skill_trials=labels if role == "inspector" and combined else None,
        )
        if role == "inspector":
            work = prior
    steps.append(
        "native",
        "workflow-stop",
        "stop",
        "blocked" if error else "completed",
        {"last_step_ref": prior["object_id"]},
        output_value={"done": True},
        error_code="workflow_judgment_required" if error else None,
        requires_human=bool(error),
        next_action="workflow.review" if error else None,
        context_refs=[prior["object_id"]],
    )
    return repo, [version for version, _ in chosen]


def test_completed_work_must_have_a_review_of_that_activation(study, tmp_path):
    repo, (version,) = _trace(study, tmp_path)
    rows = ResearchRunLedger(repo).history("native")
    assert measure_skill_use(repo, version, run_id="native") == {
        "run_id": "native",
        "case_hash": digest("private case"),
        "step_refs": [s["object_id"] for s in rows],
        "activation_refs": [rows[2]["object_id"]],
        "outcome": "success",
        "reason_code": "reviewed_completion",
    }


@pytest.mark.parametrize(
    "changes,expected",
    [
        (
            {"error": "workflow_invalid_response"},
            ("failure", "invalid_worker_response"),
        ),
        (
            {"error": "workflow_responder_failed"},
            ("inconclusive", "unverified_outcome"),
        ),
        ({"omit": "review"}, ("inconclusive", "unverified_outcome")),
        (
            {
                "mode": "automatic",
                "combined": True,
                "error": "workflow_invalid_response",
            },
            ("inconclusive", "combined_use"),
        ),
    ],
)
def test_attribute_only_isolated_worker_results(study, tmp_path, changes, expected):
    repo, versions = _trace(study, tmp_path, **changes)
    for version in versions:
        row = measure_skill_use(repo, version, run_id="native")
        assert (row["outcome"], row["reason_code"]) == expected
        assert "private" not in str(row)


@pytest.mark.parametrize(
    "changes",
    [
        {"mode": "trial"},
        {"omit": "version"},
        {"omit": "selection"},
        {"omit": "dispatch"},
    ],
)
def test_reject_trial_or_missing_provenance(study, tmp_path, changes):
    repo, (version,) = _trace(study, tmp_path, **changes)
    with pytest.raises(ResearchGitError, match="skill"):
        measure_skill_use(repo, version, run_id="native")
