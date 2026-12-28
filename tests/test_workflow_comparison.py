"""A comparison verdict is checked against native measurements, not a prose claim."""

from copy import deepcopy
import json
import shutil

import pytest
from jsonschema import Draft202012Validator

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from ai_scientist.protocol.schemas import schema_validator
from tests.test_research_workflow import _delegate, _repo
from tests.test_skill_retirement import _select
from xscientist import research_cli
from xscientist.research_commands import save_evidence, save_experiment
from xscientist.research_git import ResearchGitError
from xscientist.research_run import ResearchRunLedger
from xscientist.research_workflow import (
    _result,
    research_workflow_contracts,
    run_research_workflow,
)
from xscientist.skill_library import SkillLibrary
from xscientist.workflow_comparison import _project, load_measurement

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="Git is required")

KEYS = ("logistic_accuracy", "majority_accuracy")
IRIS = {
    "n": 150,
    KEYS[0]: 143 / 150,
    KEYS[1]: 50 / 150,
    "logistic_correct": 143,
    "majority_correct": 50,
    "gap_percentage_points": 62,
}
PAIRED = {
    "n": 100,
    KEYS[0]: 0.8,
    KEYS[1]: 0.7,
    "logistic_correct": 80,
    "majority_correct": 70,
    "paired_test": {
        "method": "mcnemar_exact_two_sided",
        "candidate_metric": KEYS[0],
        "baseline_metric": KEYS[1],
        "candidate_only": 10,
        "baseline_only": 0,
        "p_value": 0.001953125,
    },
}


def _record(repo, metrics=IRIS):
    attempt = save_experiment(
        str(repo.path),
        summary="Review predictions.",
        status="completed",
        metrics=metrics,
        commit=False,
    )["object"].object_id
    evidence = save_evidence(
        str(repo.path),
        result_summary="Misleading summary claiming 100% and significance.",
        metrics=metrics,
        attempt_ids=[attempt],
        commit=False,
    )["object"].object_id
    return evidence, attempt


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    repo = _repo(tmp_path_factory.mktemp("iris"))
    source, attempt = _record(repo)
    return repo, source, attempt


def _judgment(measurement, direction="higher"):
    fields = {
        "source_id",
        "candidate",
        "baseline",
        "unit",
        "difference",
        "difference_unit",
        "inference",
        "p_value",
    }
    values = {k: v for k, v in measurement.items() if k in fields}
    return {
        "summary": measurement["summary"],
        "verdict": "sufficient",
        "source_ids": [measurement["source_id"]],
        "comparison": {**values, "direction": direction},
    }


def _run(study, name, responder, **options):
    repo, source, _ = study
    return run_research_workflow(
        repo.path,
        run_id=name,
        task="Compare recorded accuracies.",
        target_ids=[source],
        responder=responder,
        compare_accuracy=(source, *KEYS),
        **options,
    )


def test_cli_comparison_is_strict_without_changing_default_contracts(
    study, monkeypatch, capsys
):
    repo, source, _ = study
    plain = research_workflow_contracts()
    assert (
        plain["roles"]["judge"]["contract_hash"]
        == "sha256:55fa82d73208090948bb0841902855ee8b59855ea2df12759cd1cacd57efaa67"
    )
    assert research_cli.main(["workflow", "contracts", "--compare-accuracy"]) == 0
    strict = json.loads(capsys.readouterr().out)["roles"]
    assert strict == research_workflow_contracts(compare_accuracy=True)["roles"]
    assert plain == research_workflow_contracts()
    assert "measurement" not in plain["roles"]["judge"]["input_schema"]["properties"]
    assert "comparison" not in plain["roles"]["judge"]["output_schema"]["properties"]
    assert "measurement" in strict["judge"]["input_schema"]["required"]
    prompt = strict["judge"]["prompt"]
    assert "descriptive_only" in prompt and "top-level source_ids" in prompt
    assert "statistical test and none is recorded, return needs_evidence" in prompt
    video = research_workflow_contracts(video=True, compare_accuracy=True)["roles"][
        "judge"
    ]
    assert set(video["output_schema"]["then"]["required"]) == {
        "comparison",
        "observation_refs",
    }
    seen = []

    def respond(role, prompt, request):
        seen.append(request)
        if role == "judge":
            return _judgment(request["measurement"])
        if len(seen) == 1:
            return _delegate("judge", source)
        return {"action": "stop", "reason": "A new unsupported significance claim."}

    monkeypatch.setattr(research_cli, "_workflow_model_responder", lambda _: respond)
    assert (
        research_cli.main(
            [
                "workflow",
                "run",
                "native",
                "--repo",
                str(repo.path),
                "--model",
                "local",
                "--task",
                "Compare.",
                "--target",
                source,
                "--compare-accuracy",
                source,
                *KEYS,
                "--json",
            ]
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert (
        report["status"] == "completed" and not report["scientific_promotion_allowed"]
    )
    first, judge, last = seen
    for req in seen:
        Draft202012Validator(strict[req["role"]]["input_schema"]).validate(req)
        schema_validator("research_agent_workflow").validate(req)
    assert "measurement" not in first and "measurement" not in last
    measured = judge["measurement"]
    assert measured["candidate"] == 95.33 and measured["baseline"] == 33.33
    assert measured["difference"] == 62 and measured["inference"] == "descriptive_only"
    assert report["comparison"] == {**measured, "direction": "higher"}
    assert (
        report["reason"]
        == "Candidate 95.33%, baseline 33.33%, difference 62.00 percentage points."
    )
    assert report["calls"][1]["result"] == last["recent"][0]["result"]
    assert "100%" not in json.dumps(measured)
    assert (
        "comparison"
        not in research_workflow_contracts()["roles"]["judge"]["output_schema"][
            "properties"
        ]
    )


@pytest.mark.parametrize(
    "change",
    [
        {"candidate": 95.32},
        {"baseline": 33.34},
        {"baseline": True},
        {"direction": "lower"},
        {"difference": -62},
        {"difference": 61.99},
        {"unit": "ratio"},
        {"difference_unit": "percent"},
        {"source_id": "rso-ffffffffffffffff"},
        {"inference": "mcnemar_exact_two_sided", "p_value": 0.001},
        {"p_value": 0.001},
        {"unexpected": "significant"},
    ],
)
def test_wrong_claim_invalid_even_with_correct_summary(study, change):
    repo, source, _ = study
    measurement = load_measurement(repo, [source], (source, *KEYS), False)
    req = {
        "measurement": measurement,
        "target_ids": [source],
        "context": {
            "sources": [
                {
                    "object_id": source,
                    "kind": "evidence",
                    "state": "completed",
                    "role": "target",
                }
            ]
        },
        "recent": [],
    }
    schema = research_workflow_contracts(compare_accuracy=True)["roles"]["judge"][
        "output_schema"
    ]
    value = _judgment(measurement)
    assert _result("judge", value, req, schema) == value
    value["comparison"].update(change)
    with pytest.raises(ValueError):
        _result("judge", value, req, schema)


def test_paired_statistic_counts_and_provenance(tmp_path):
    repo = _repo(tmp_path)
    source, attempt = _record(repo, PAIRED)

    def respond(role, prompt, req):
        assert req["task_scope"]["inference"] == "mcnemar_exact_two_sided"
        if role == "judge":
            assert "recorded exact paired test" in req["assignment"]
            return _judgment(req["measurement"])
        return (
            {"action": "stop", "reason": "Done."}
            if req["recent"]
            else _delegate("judge", source)
        )

    report = _run((repo, source, attempt), "paired", respond, require_paired_test=True)
    assert report["status"] == "completed"
    pair = report["comparison"]
    assert (
        pair["p_value"] == 0.001953125
        and pair["candidate_only"] == 10
        and pair["n"] == 100
    )
    bad = deepcopy(PAIRED)
    bad["paired_test"].update(candidate_only=11, baseline_only=1, p_value=26 / 4096)
    assert _project(bad, KEYS, True)["p_value"] == 26 / 4096
    conflicting = save_evidence(
        str(repo.path),
        result_summary="Alternative counts.",
        attempt_ids=[attempt],
        metrics=bad,
        commit=False,
    )["object"].object_id
    with pytest.raises(ResearchGitError, match="disagree"):
        load_measurement(repo, [conflicting], (conflicting, *KEYS), True)


@pytest.mark.parametrize(
    "change",
    [
        {"method": "other"},
        {"candidate_metric": KEYS[1]},
        {"candidate_only": 11},
        {"candidate_only": True},
        {"candidate_only": 31, "baseline_only": 21},
        {"baseline_only": -1},
        {"p_value": 0.05},
        {"p_value": False},
        {"candidate_only": 10**500},
        {"arbitrary": 1},
    ],
)
def test_reject_bad_pairing_before_expensive_arithmetic(change):
    data = deepcopy(PAIRED)
    data["paired_test"].update(change)
    with pytest.raises(ResearchGitError):
        _project(data, KEYS, True)


def test_bounds_and_signed_difference():
    reversed_pair = _project({KEYS[0]: 0.55, KEYS[1]: 0.75}, KEYS, False)
    assert reversed_pair["difference"] == -20
    tied = _project({KEYS[0]: 0.4, KEYS[1]: 0.4}, KEYS, False)
    assert tied["difference"] == 0
    for row in (
        {"n": False},
        {"logistic_correct": 142},
        {KEYS[0]: float("nan")},
        {KEYS[1]: True},
        {"gap_percentage_points": -62},
        {KEYS[0]: 1.5},
    ):
        with pytest.raises(ResearchGitError):
            _project({**IRIS, **row}, KEYS, False)
    large = deepcopy(PAIRED)
    large.update(n=10000, logistic_correct=8000, majority_correct=7000)
    large["paired_test"].update(candidate_only=1001, baseline_only=1)
    with pytest.raises(ResearchGitError):
        _project(large, KEYS, True)


def test_missing_test_hash_or_target_fails_before_any_call(study):
    repo, source, attempt = study
    with pytest.raises(ResearchGitError, match="McNemar"):
        _run(
            study,
            "missing",
            lambda *_: pytest.fail("must not call"),
            require_paired_test=True,
        )
    assert not ResearchRunLedger(repo).history("missing")
    with pytest.raises(ResearchGitError, match="explicit"):
        load_measurement(repo, [attempt], (source, *KEYS), False)
    forged = repo.record(
        "evidence",
        {"result": "100%", "metrics": IRIS, "measurement_hash": "sha256:" + "0" * 64},
        state="completed",
        relations=[{"type": "derived_from", "target": attempt}],
    ).object_id
    with pytest.raises(ResearchGitError, match="measurement hash"):
        load_measurement(repo, [forged], (forged, *KEYS), False)


def test_coordinator_and_judge_share_one_correction(study):
    repo, source, _ = study
    requests = []

    def respond(role, prompt, req):
        requests.append(req)
        if len(requests) == 1:
            return "{"
        if role == "coordinator":
            return _delegate("judge", source)
        return {
            "summary": "Unverified result.",
            "verdict": "sufficient",
            "source_ids": [source],
        }

    report = _run(study, "shared", respond, max_dispatches=1, auto_repair=True)
    assert report["status"] == "blocked" and len(requests) == 3
    assert report["repairs_used"] == 1 and "comparison" not in report
    assert report["calls"][-1]["response_issue"] == "missing_fields"


@pytest.mark.parametrize("error", ["difference", "direction"])
def test_checked_judge_without_prose_supersedes_only_failed_handoff(study, error):
    _, source, _ = study
    held = []

    def respond(role, prompt, request):
        held.append(request)
        if role == "coordinator":
            if not request["recent"]:
                return _delegate("judge", source)
            return {"action": "stop", "reason": "Reviewed."}
        result = _judgment(request["measurement"])
        del result["summary"]
        if not request.get("measurement_repair"):
            if error == "direction":
                del result["comparison"]["direction"]
            else:
                result["comparison"]["difference"] = 0
        return result

    report = _run(study, "render-" + error, respond, auto_repair=True, max_dispatches=1)
    assert report["status"] == "completed" and report["repairs_used"] == 1
    _, failed, fixed, closing = report["calls"]
    assert failed["response_issue"] == "comparison_mismatch"
    hint = held[2]["measurement_repair"]["instruction"]
    assert "measurement.difference" in hint and "comparison.direction" in hint
    assert "direction" not in held[2]["measurement"]
    assert fixed["repair_of"] == failed["step_ref"]
    assert fixed["summary"] == held[1]["measurement"]["summary"] == report["reason"]
    assert held[-1]["available_step_refs"] == [fixed["step_ref"]]
    assert [r["step_ref"] for r in held[-1]["recent"]] == [fixed["step_ref"]]
    assert "stop and reason" in held[-1]["assignment"]
    assert closing["result"]["action"] == "stop"


@pytest.mark.parametrize("malformed", [True, False])
def test_private_judge_cannot_request_repair(study, malformed):
    _, source, _ = study

    def respond(role, prompt, request):
        if role == "coordinator":
            return _delegate("judge", source)
        return (
            "email sensitive@example.org {"
            if malformed
            else {"summary": "email sensitive@example.org"}
        )

    report = _run(
        study, "private-judge-" + str(int(malformed)), respond, auto_repair=True
    )
    assert report["status"] == "blocked" and report["repairs_used"] == 0
    assert report["calls"][-1]["response_issue"] == "private_value"
    assert "sensitive@example.org" not in json.dumps(report)


def test_plain_and_inconclusive_judgments_still_require_summary():
    for enabled in (True, False):
        schema = research_workflow_contracts(compare_accuracy=enabled)["roles"][
            "judge"
        ]["output_schema"]
        assert not Draft202012Validator(schema).is_valid(
            {"verdict": "needs_evidence", "source_ids": []}
        )
        assert not Draft202012Validator(schema).is_valid(
            {"verdict": "sufficient", "source_ids": ["rso-0123456789abcdef"]}
        )


def test_wrong_measurement_and_unsupported_claim_cannot_close(study):
    repo, source, _ = study
    requests = []

    def respond(role, prompt, req):
        requests.append(req)
        if role == "coordinator":
            return _delegate("judge", source)
        result = _judgment(req["measurement"])
        if "measurement_repair" in req:
            result["comparison"]["candidate"] = 99
        else:
            result["summary"] = "A statistically significant result."
        return result

    report = _run(study, "no-bypass", respond, max_dispatches=1, auto_repair=True)
    assert report["status"] == "blocked" and report["repairs_used"] == 1
    assert len(requests) == 3 and "statistically significant" not in json.dumps(
        [requests, report]
    )
    assert [r["response_issue"] for r in report["calls"][1:]] == [
        "comparison_summary",
        "comparison_mismatch",
    ]


def test_judge_repair_keeps_the_failure_and_pins_skill_attribution(tmp_path):
    repo = _repo(tmp_path)
    library = SkillLibrary(repo)
    version = _select(library)
    source, attempt = _record(repo)
    routes = iter(
        [
            _delegate("inspector", source),
            _delegate("judge", source),
            {"action": "stop", "reason": "Reviewed."},
        ]
    )
    seen = []

    def respond(role, prompt, req):
        seen.append(req)
        if role == "coordinator":
            return next(routes)
        if role == "inspector":
            return {
                "summary": "Inspected.",
                "observations": [{"statement": "Matched.", "source_ids": [source]}],
                "gaps": [],
                "handoff": {
                    "next_role": "judge",
                    "reason": "Add a new significance requirement.",
                    "missing_inputs": [],
                },
            }
        if "measurement_repair" in req:
            return _judgment(req["measurement"])
        return {
            "summary": "Only the gap was 62 points.",
            "verdict": "sufficient",
            "source_ids": [source],
        }

    report = _run(
        (repo, source, attempt),
        "corrected",
        respond,
        max_dispatches=2,
        skill_version=version,
        auto_repair=True,
    )
    assert report["status"] == "completed"
    assert report["repairs_used"] == 1
    (usage,) = report["skill_usage"]
    assert usage["event_ref"] and usage["outcome"] == "inconclusive"
    assert library.history("calibrate")["pending_runs"] == []
    first, correction = seen[3:5]
    assert "Add a new significance requirement" in json.dumps(seen[2]["recent"])
    assert first["recent"] == correction["recent"] == []
    assert "Add a new significance requirement" not in json.dumps(first)
    contract = research_workflow_contracts(compare_accuracy=True)["roles"]["judge"]
    assert not contract["history_roles"]
    assert not Draft202012Validator(contract["input_schema"]).is_valid(
        {**first, "recent": seen[2]["recent"]}
    )
    assert correction["measurement_repair"]["issue"] == "missing_fields"
    hint = correction["measurement_repair"]["instruction"]
    assert "top-level source_ids" in hint and "omit comparison" in hint
    assert {k: v for k, v in correction.items() if k != "measurement_repair"} == first
    rows = ResearchRunLedger(repo).history("corrected")
    failure, fixed = rows[4:6]
    assert failure["payload"]["output_hash"] == digest(
        {"response_issue": "missing_fields"}
    )
    assert fixed["payload"]["agent_call"]["repair_of"] == failure["object_id"]
    assert fixed["payload"]["workflow_decision"]["decision"] == "sufficient"
    assert (
        repo.get(fixed["payload"]["action_ref"])["payload"]["parent_action_id"]
        == report["calls"][3]["action_id"]
    )


def test_hidden_source_never_reaches_the_judge(study):
    repo, source, attempt = study
    roles = []

    def respond(role, prompt, request):
        roles.append(role)
        return _delegate("judge", attempt)

    result = run_research_workflow(
        repo.path,
        run_id="hidden",
        task="Compare.",
        target_ids=[source, attempt],
        compare_accuracy=(source, *KEYS),
        responder=respond,
        auto_repair=True,
    )
    assert result["status"] == "blocked" and "comparison" not in result
    assert result["calls"][-1]["summary"] == "workflow_context_unusable"
    assert roles == ["coordinator"]


def test_source_superseded_during_stop_cannot_complete(tmp_path):
    repo = _repo(tmp_path)
    source, attempt = _record(repo)

    def respond(role, prompt, request):
        if role == "judge":
            return _judgment(request["measurement"])
        if not request["recent"]:
            return _delegate("judge", source)
        repo.record(
            "evidence",
            {"summary": "Replacement measurement."},
            state="completed",
            relations=[{"type": "supersedes", "target": source}],
        )
        return {"action": "stop", "reason": "Close."}

    report = _run((repo, source, attempt), "stale", respond, auto_repair=True)
    assert report["status"] == "blocked" and "comparison" not in report
    assert report["calls"][-1]["summary"] == "workflow_measurement_changed"
    assert report["calls"][-1]["result"] is None


@pytest.mark.parametrize("verdict", ["needs_evidence", "needs_repair"])
def test_negative_judgment_carries_no_comparison_and_blocks_stop(study, verdict):
    def respond(role, prompt, request):
        if role == "judge":
            return {
                "verdict": verdict,
                "summary": "An independent dataset is needed.",
                "source_ids": [],
            }
        return (
            {"action": "stop", "reason": "Close."}
            if request["recent"]
            else _delegate("judge", study[1])
        )

    report = _run(study, "negative-" + verdict, respond, auto_repair=True)
    assert report["status"] == "blocked" and report["repairs_used"] == 0
    assert report["calls"][1]["status"] == "completed"
    assert "comparison" not in report


def test_scoped_assignment_and_lossless_local_repair(study):
    repo, source, _ = study
    seen = []
    raw = {}

    def respond(role, prompt, req):
        seen.append(req)
        assert req["task_scope"]["task_hash"] == digest(req["task"])
        assert req["task_scope"]["inference"] == "descriptive_only"
        assert req["task_scope"]["source_id"] == source
        assert req["task_scope"]["target_ids_hash"] == digest([source])
        if role == "coordinator":
            if len(seen) == 1:
                return {
                    **_delegate("judge", source),
                    "assignment": "Prove significance and add an unrelated test.",
                }
            return {"action": "stop", "reason": "Reviewed."}
        assert "Prove significance" not in json.dumps(req)
        assert "Only descriptive comparisons" in req["assignment"]
        raw.update(_judgment(req["measurement"]))
        del raw["summary"]
        for key in ("direction", "unit"):
            raw[key] = raw["comparison"].pop(key)
        return json.dumps(raw)

    report = _run(study, "placed", respond, auto_repair=True, max_dispatches=1)
    assert report["status"] == "completed" and report["repairs_used"] == 0
    assert len(seen) == 3 and "measurement_repair" not in seen[1]
    judge = report["calls"][1]
    assert judge["field_repair"] == {
        "original_hash": digest(raw),
        "moved_into_comparison": ["direction", "unit"],
    }
    rows = ResearchRunLedger(repo).history("placed")
    stored = next(r["payload"] for r in rows if r["object_id"] == judge["step_ref"])
    assert stored["field_repair"] == judge["field_repair"]
    assert stored["input_hash"] == digest(
        {"agent_call": stored["agent_call"], "request": seen[1]}
    )
    assert stored["output_hash"] == digest(judge["result"])
    run_schema = schema_validator("research_run")
    assert not run_schema.is_valid({**stored, "status": "failed"})
    assert not run_schema.is_valid(
        {**stored, "agent_call": {**stored["agent_call"], "role": "coordinator"}}
    )
    assert seen[-1]["recent"][0]["result"] == _judgment(seen[1]["measurement"])
    schema = research_workflow_contracts(compare_accuracy=True)["roles"]["judge"][
        "output_schema"
    ]
    with pytest.raises(ValueError):
        _result("judge", raw, seen[1], schema)
    for original in (
        {**raw, "direction": "lower"},
        {**raw, "comparison": {**raw["comparison"], "direction": "higher"}},
        {**raw, "comparison": {**raw["comparison"], "direction": "lower"}},
        {**raw, "inference": "descriptive_only"},
        {**raw, "summary": "Significant."},
        {**raw, "verdict": "needs_repair"},
        {**raw, "source_ids": []},
        {**raw, "unknown": 1},
        {k: v for k, v in raw.items() if k != "direction"},
        '{"direction":"lower",' + json.dumps(raw)[1:],
    ):
        metadata = {}
        with pytest.raises(ValueError):
            _result("judge", original, seen[1], schema, field_repair=metadata)
        assert metadata == {}
