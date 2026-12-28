"""Skill selection depends on all the evidence for one immutable version."""

from copy import deepcopy

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from ai_scientist.utils.evolution_harness import bind_skill_backtest
from xscientist.research_git import ResearchGitError
from xscientist.skill_lifecycle import reduce_skill_history


def _append(events, kind, **data):
    event = {
        "object_id": f"rso-{len(events) + 1:016x}",
        "payload": {
            "skill_id": "check-samples",
            "domain": "video-2",
            "event": kind,
            "sequence": len(events),
            "previous_ref": events[-1]["object_id"] if events else None,
            **data,
        },
    }
    events.append(event)
    return event["object_id"]


def _version(events, **changes):
    versions = [row for row in events if row["payload"]["event"] == "version"]
    index = len(versions) + 1
    values = {
        "version": index,
        "parent_ref": versions[-1]["object_id"] if versions else None,
        "skill_type": "procedure_template",
        "skill_artifact_hash": digest(["artifact", index]),
        "source_run_id": f"training-{index}",
        "producer_id": "agent:training",
        "input_hashes": [digest(["training", index])],
    }
    return _append(events, "version", **{**values, **changes})


def _evaluate(events, target, split="historical", *, case=None, **changes):
    version = next(event["payload"] for event in events if event["object_id"] == target)
    case = case or split
    backtest = bind_skill_backtest(
        {
            **{
                key: version[key]
                for key in (
                    "skill_id",
                    "skill_type",
                    "producer_id",
                    "domain",
                    "skill_artifact_hash",
                )
            },
            "split": split,
            "passed": True,
            "evaluator_id": "service:reviewer",
            "evaluator_authority": "independent_evaluator",
            "evaluator_protocol_hash": digest("protocol"),
            **changes,
        }
    )
    return _append(
        events,
        "evaluation",
        version_ref=target,
        evaluation={
            "case_hash": digest(case),
            "baseline_run": "baseline-" + case,
            "trial_run": f"test-{len(events)}",
            "backtest": backtest,
        },
    )


def _choose(events, version_ref, action="select", reason=None):
    defaults = {"select": "validated", "retire": "obsolete", "rollback": "regression"}
    return _append(
        events, action, version_ref=version_ref, reason_code=reason or defaults[action]
    )


def _validated(events, select=True):
    target = _version(events)
    _evaluate(events, target)
    _evaluate(events, target, "holdout")
    if select:
        _choose(events, target)
    return target


def test_approval_is_advisory_and_requires_an_explicit_decision():
    events = []
    first = _version(events, title="private title", step_refs=["rso-" + "1" * 16])
    initial = reduce_skill_history(events)
    assert initial["current_ref"] is None
    assert initial["versions"][0]["status"] == "candidate"
    historical = _evaluate(events, first)
    pending = reduce_skill_history(events)["versions"][0]
    assert pending["status"] == "candidate"
    assert pending["historical_verified"] and not pending["holdout_verified"]
    assert not pending["independent_evaluator_verified"]
    holdout = _evaluate(events, first, "holdout")
    complete = reduce_skill_history(events)
    assert complete["current_ref"] is None
    version = complete["versions"][0]
    assert version["status"] == "reusable"
    assert version["independent_evaluator_verified"] and version["holdout_verified"]
    assert version["quarantine_reasons"] == []
    assert [row["evaluation_ref"] for row in version["evaluations"]] == [
        historical,
        holdout,
    ]
    assert not version["ever_selected"]
    head = _choose(events, first)
    original = deepcopy(events)
    result = reduce_skill_history(events)
    assert result["skill_id"] == "check-samples" and result["domain"] == "video-2"
    assert result["head_ref"] == head and result["event_count"] == 4
    assert result["current_ref"] == first
    assert result["decisions"] == [
        dict(event_ref=head, event="select", version_ref=first, reason_code="validated")
    ]
    assert not result["automatic_application_allowed"]
    assert not result["production_promotion_allowed"]
    assert result["requires_fresh_evolution_gate"]
    assert "private title" not in str(result)
    assert result == reduce_skill_history(events)
    result["versions"][0]["evaluations"][0]["backtest"]["passed"] = False
    result["versions"][0]["input_hashes"].clear()
    assert events == original


def test_versions_can_reuse_cases_in_same_split_but_do_not_share_validation():
    events = []
    one = _validated(events)
    two = _version(events)
    _evaluate(events, two, "holdout")
    result = reduce_skill_history(events)
    assert result["current_ref"] == one
    assert [row["status"] for row in result["versions"]] == ["reusable", "candidate"]
    _evaluate(events, two)
    _choose(events, two)
    _choose(events, one, "rollback")
    assert reduce_skill_history(events)["current_ref"] == one
    _choose(events, two)
    assert reduce_skill_history(events)["current_ref"] == two
    _choose(events, one, "retire", "superseded")
    assert reduce_skill_history(events)["current_ref"] == two


@pytest.mark.parametrize(
    "bad_row,reason",
    [
        (dict(passed=False), "holdout_validation_incomplete"),
        (dict(evaluator_id="agent:training"), "independent_evaluator_missing"),
        (dict(evaluator_authority="human"), "independent_evaluator_missing"),
        (
            dict(evaluator_authority="deterministic_gate"),
            "independent_evaluator_missing",
        ),
    ],
)
def test_adverse_evaluation_sticks_and_revokes_selection_until_explicit_rollback(
    bad_row, reason
):
    events = []
    one = _validated(events)
    two = _validated(events)
    failure = _evaluate(events, two, "holdout", case="new", **bad_row)
    assert reduce_skill_history(events)["current_ref"] is None
    _evaluate(events, two, "holdout", case="another")
    result = reduce_skill_history(events)
    version = result["versions"][1]
    assert version["status"] == "quarantined" and version["ever_selected"]
    assert version["evaluations"][2]["evaluation_ref"] == failure
    assert reason in version["quarantine_reasons"]
    assert result["current_ref"] is None
    _choose(events, one, "rollback")
    assert reduce_skill_history(events)["current_ref"] == one
    _choose(events, two)
    with pytest.raises(ResearchGitError, match="reusable"):
        reduce_skill_history(events)


def test_failed_replaced_version_cannot_be_rollback_target():
    events = []
    old = _validated(events)
    current = _validated(events)
    _evaluate(events, old, case="additional", passed=False)
    result = reduce_skill_history(events)
    assert result["current_ref"] == current
    assert result["versions"][0]["status"] == "quarantined"
    _choose(events, old, "rollback")
    with pytest.raises(ResearchGitError):
        reduce_skill_history(events)


@pytest.mark.parametrize("action", ["select", "retire", "rollback", "evaluation"])
def test_retirement_preserves_history_and_is_terminal(action):
    events = []
    old = _validated(events)
    selected = _validated(events)
    retired = _choose(events, selected, "retire", "unsafe")
    result = reduce_skill_history(events)
    assert result["current_ref"] is None
    assert result["versions"][1]["status"] == "retired"
    assert result["versions"][1]["retired_by"] == retired
    assert len(result["versions"][1]["evaluations"]) == 2
    _choose(events, old, "rollback")
    assert reduce_skill_history(events)["current_ref"] == old
    if action == "evaluation":
        _evaluate(events, selected, case="additional")
    else:
        _choose(events, selected, action)
    with pytest.raises(ResearchGitError, match="retired"):
        reduce_skill_history(events)


@pytest.mark.parametrize("action", ["select", "rollback"])
def test_cannot_select_an_unvalidated_or_never_selected_older_version(action):
    events = []
    first = _version(events)
    _evaluate(events, first)
    _choose(events, first, action)
    with pytest.raises(ResearchGitError):
        reduce_skill_history(events)
    events.pop()
    _evaluate(events, first, "holdout")
    _validated(events)
    _choose(events, first, action)
    with pytest.raises(ResearchGitError):
        reduce_skill_history(events)


@pytest.mark.parametrize(
    "action,reason",
    [
        ("rollback", "regression"),
        ("select", "validated"),
        ("select", "manual"),
        ("retire", "validated"),
        ("execute", "manual"),
        ("install", "validated"),
    ],
)
def test_disallow_noop_selection_or_unknown_actions_and_reason_codes(action, reason):
    events = []
    member = _validated(events)
    _choose(events, member, action, reason)
    with pytest.raises(ResearchGitError):
        reduce_skill_history(events)


@pytest.mark.parametrize(
    "field,value",
    [
        ("skill_id", "different"),
        ("domain", "different"),
        ("skill_type", "analyzer"),
        ("producer_id", "agent:other"),
        ("skill_artifact_hash", digest("other")),
    ],
)
def test_valid_backtest_hash_does_not_allow_an_unrelated_source(field, value):
    events = []
    target = _version(events)
    _evaluate(events, target, **{field: value})
    with pytest.raises(ResearchGitError, match="backtest"):
        reduce_skill_history(events)


@pytest.mark.parametrize(
    "bad_row",
    [
        {"passed": False},
        {"passed": 1},
        {"backtest_hash": digest("forged")},
        {"split": "HOLDOUT"},
        {"evaluator_id": " service:reviewer "},
        {"extra": "canary"},
    ],
)
def test_reject_tampered_or_noncanonical_backtest(bad_row):
    events = []
    target = _version(events)
    _evaluate(events, target, "holdout")
    events[-1]["payload"]["evaluation"]["backtest"].update(bad_row)
    with pytest.raises(ResearchGitError) as error:
        reduce_skill_history(events)
    assert "canary" not in str(error.value)


@pytest.mark.parametrize(
    "condition",
    [
        "same-case",
        "same-case-other-split",
        "other-version-other-split",
        "in-training",
        "later-training",
        "foreign-training",
        "baseline-source",
        "trial-source",
        "source-after-trial",
        "same-run",
        "reused-trial",
        "baseline-another-case",
        "trial-is-baseline",
        "baseline-was-trial",
    ],
)
def test_disjoint_evaluation_cases_splits_and_sources(condition):
    events = []
    first = _version(events)
    _evaluate(events, first)
    if condition == "same-case":
        _evaluate(events, first)
    elif condition in {"same-case-other-split", "other-version-other-split"}:
        target = _version(events) if condition.startswith("other-") else first
        _evaluate(events, target, "holdout", case="historical")
    elif condition in {"in-training", "foreign-training"}:
        target = _version(events) if condition.startswith("foreign-") else first
        _evaluate(events, target, "holdout")
        events[-1]["payload"]["evaluation"]["case_hash"] = digest(["training", 1])
    elif condition == "later-training":
        _version(events, input_hashes=[digest("historical")])
    elif condition == "source-after-trial":
        _version(events, source_run_id="test-1")
    else:
        _evaluate(events, first, "holdout")
        pair = events[-1]["payload"]["evaluation"]
        pair.update(
            {
                "baseline-source": dict(baseline_run="training-1"),
                "trial-source": dict(trial_run="training-1"),
                "same-run": dict(trial_run=pair["baseline_run"]),
                "reused-trial": dict(trial_run="test-1"),
                "baseline-another-case": dict(baseline_run="baseline-historical"),
                "trial-is-baseline": dict(trial_run="baseline-historical"),
                "baseline-was-trial": dict(baseline_run="test-1"),
            }[condition]
        )
    with pytest.raises(ResearchGitError):
        reduce_skill_history(events)


@pytest.mark.parametrize(
    "overrides",
    [
        {"skill_id": "wrong--name"},
        {"domain": "Wrong"},
        {"skill_id": "s" * 65},
        {"version": True},
        {"version": 2},
        {"version": 1.0},
        {"skill_type": []},
        {"parent_ref": "rso-" + "0" * 16},
        {"previous_ref": "rso-" + "1" * 16},
        {"sequence": False},
        {"producer_id": "private-canary!"},
        {"skill_artifact_hash": "bad"},
        {"input_hashes": []},
        {"input_hashes": [[]]},
        {"input_hashes": [digest(i) for i in range(129)]},
        {"input_hashes": [digest("a")] * 2},
    ],
)
def test_malformed_version_or_identity(overrides):
    events = []
    _version(events, **overrides)
    with pytest.raises(ResearchGitError) as error:
        reduce_skill_history(events)
    assert "canary" not in str(error.value)


@pytest.mark.parametrize(
    "change",
    [
        {"skill_id": "other"},
        {"domain": "other"},
        {"sequence": 0},
        {"previous_ref": None},
        {"parent_ref": None},
        {"version": 3},
        {"skill_artifact_hash": digest(["artifact", 1])},
    ],
)
def test_reject_disconnected_mixed_or_repeated_versions(change):
    events = []
    _validated(events)
    _version(events, **change)
    with pytest.raises(ResearchGitError):
        reduce_skill_history(events)


def test_receipts_must_have_unique_ids_and_refer_to_earlier_versions():
    events = []
    target = _version(events)
    evaluation = _evaluate(events, target)
    _evaluate(events, target, "holdout")
    last = events[-1]
    last["payload"]["version_ref"] = evaluation
    with pytest.raises(ResearchGitError):
        reduce_skill_history(events)
    last["payload"]["version_ref"] = target
    last["object_id"] = evaluation
    with pytest.raises(ResearchGitError):
        reduce_skill_history(events)


@pytest.mark.parametrize("bad", [None, {}, [], [{}], [{"payload": []}], [None] * 257])
def test_invalid_history(bad):
    with pytest.raises(ResearchGitError):
        reduce_skill_history(bad)


def test_event_limit_cannot_lock_in_an_active_selection():
    events = []
    current = _validated(events)
    while len(events) < 255:
        _version(events)
    state = reduce_skill_history(events)
    assert state["remaining_events"] == 1
    assert state["operating_available"] is False
    _version(events)
    with pytest.raises(ResearchGitError, match="withdraw"):
        reduce_skill_history(events)
    events.pop()
    _choose(events, current, "retire")
    state = reduce_skill_history(events)
    assert state["remaining_events"] == 0 and state["current_ref"] is None


def test_maximum_valid_inputs():
    events = []
    _version(events, input_hashes=[digest(i) for i in range(128)])
    for _ in range(255):
        _version(events)
    assert len(reduce_skill_history(events)["versions"]) == 256
    _version(events)
    with pytest.raises(ResearchGitError):
        reduce_skill_history(events)
