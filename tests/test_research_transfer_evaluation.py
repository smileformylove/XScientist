"""Frozen, paired comparisons on independent holdouts."""

import json
from copy import deepcopy

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from xscientist.research_git import ResearchGitError
from xscientist.research_transfer_evaluation import (
    evaluate_transfer,
    lock_transfer_protocol,
)


def _trial(n=6):
    tasks, scores = [], []
    for i in range(n):
        tasks.append(
            {
                "source_hash": digest(i),
                "modality": "text" if i % 2 else "table",
                "choices": {"none": ["a"], "global": ["a"], "conditional": ["a"]},
            }
        )
        for method, value in (("a", 0.5), ("b", 0.6), ("c", 0.8)):
            scores.append(
                dict(
                    source_hash=digest(i),
                    method=method,
                    accuracy=value,
                    replication_accuracy=value,
                )
            )
    plan = [dict(step=0, learning_sources=[], tasks=deepcopy(tasks))]
    for task in tasks:
        task["choices"].update({"global": ["b"], "conditional": ["c"]})
    plan.append(dict(step=1, learning_sources=[digest("train")], tasks=tasks))
    return plan, scores


def _evaluate(plan, scores, **kwargs):
    protocol = lock_transfer_protocol(plan, **kwargs)
    return evaluate_transfer(
        protocol, scores, expected_protocol_hash=protocol["protocol_hash"]
    )


def test_cold_start_paired_lift_and_replay():
    plan, scores = _trial()
    protocol = lock_transfer_protocol(plan)
    pinned = protocol["protocol_hash"]
    assert pinned == digest({k: v for k, v in protocol.items() if k != "protocol_hash"})
    plan[1]["tasks"].clear()
    report = evaluate_transfer(protocol, scores, expected_protocol_hash=pinned)
    assert report == evaluate_transfer(
        json.loads(json.dumps(protocol)), scores[::-1], expected_protocol_hash=pinned
    )
    assert report["report_hash"] == digest(
        {k: v for k, v in report.items() if k != "report_hash"}
    )
    start, end = report["checkpoints"]
    assert start["vs_none"]["accuracy"]["ties"] == 6
    assert start["vs_global"]["accuracy"]["sign_p"] == 1
    assert end["vs_none"]["accuracy"]["macro_delta"] == pytest.approx(0.3)
    paired = end["vs_global"]["replication_accuracy"]
    assert paired["macro_delta"] == pytest.approx(0.2)
    assert paired["wins"] == 6 and paired["sign_p"] == 2 / 64
    assert paired["loo_min"] == pytest.approx(0.2)
    assert report["recommendation"] == "candidate_for_review"


def test_sign_test_omits_ties_and_leave_one_out_extremes():
    plan, scores = _trial(7)
    scores[2]["accuracy"] = 0.4
    scores[5]["accuracy"] = 0.5
    result = _evaluate(plan, scores)
    paired = result["checkpoints"][-1]["vs_none"]["accuracy"]
    assert (paired["wins"], paired["ties"], paired["losses"]) == (5, 1, 1)
    assert paired["sign_p"] == 14 / 64
    assert paired["worst_delta"] == -0.1 and paired["worst_source_hash"] == digest(0)
    assert paired["loo_min"] == pytest.approx(1.1 / 6)
    assert paired["loo_max"] == pytest.approx(1.5 / 6)
    assert result["recommendation"] == "insufficient_evidence"


def test_only_last_step_counts_and_replication_harm_in_one_modality_triggers_rollback():
    plan, scores = _trial()
    assert _evaluate(plan, scores)["recommendation"] == "candidate_for_review"
    last = deepcopy(plan[1])
    last.update(step=2, learning_sources=[digest("train"), digest("more")])
    for task in last["tasks"][::2]:
        task["choices"]["conditional"] = ["d"]
        scores.append(
            dict(
                source_hash=task["source_hash"],
                method="d",
                accuracy=1,
                replication_accuracy=0.45,
            )
        )
    result = _evaluate(plan + [last], scores)
    end = result["checkpoints"][-1]
    assert end["vs_global"]["replication_accuracy"]["macro_delta"] > 0
    assert (
        end["by_modality"]["table"]["vs_none"]["replication_accuracy"]["macro_delta"]
        < 0
    )
    assert result["recommendation"] == "rollback"


def test_offsetting_changes_do_not_trigger_rollback_on_roundoff():
    plan, scores = _trial()
    for score, accuracy in zip(scores[2::6], [0.8, 0.3, 0.4]):
        score["accuracy"] = accuracy
    result = _evaluate(plan, scores)
    group = result["checkpoints"][-1]["by_modality"]["table"]
    assert group["vs_none"]["accuracy"]["macro_delta"] == 0
    assert result["recommendation"] == "insufficient_evidence"


def test_budget_means_are_not_best_of_and_singletons_are_inconclusive():
    plan, scores = _trial(1)
    for checkpoint in plan:
        for choices in checkpoint["tasks"][0]["choices"].values():
            choices.append("d")
    scores.append(
        dict(source_hash=digest(0), method="d", accuracy=0, replication_accuracy=0)
    )
    report = _evaluate(plan, scores, budget=2)
    end = report["checkpoints"][-1]
    assert end["means"]["conditional"]["accuracy"] == 0.4
    assert end["vs_none"]["accuracy"]["loo_min"] is None
    assert report["recommendation"] == "insufficient_evidence"


def test_global_control_and_size_limit_positive_claims():
    assert _evaluate(*_trial(5))["recommendation"] == "insufficient_evidence"
    plan, scores = _trial()
    for score in scores[1::3]:
        score["replication_accuracy"] = 0.8
    assert _evaluate(plan, scores)["recommendation"] == "insufficient_evidence"
    scores[1]["replication_accuracy"] = 0.9
    assert _evaluate(plan, scores)["recommendation"] == "rollback"


@pytest.mark.parametrize(
    "change",
    [
        lambda p: p[0].update(step=False),
        lambda p: p[1].update(step=2),
        lambda p: p[0].update(learning_sources=[digest("x")]),
        lambda p: p[1].update(learning_sources=[]),
        lambda p: p[1].update(learning_sources=[digest(3)]),
        lambda p: p[1].update(learning_sources=[digest("x")] * 2),
        lambda p: p.append(
            dict(p[1], step=2, learning_sources=[digest("x"), digest("y")])
        ),
        lambda p: p[1]["tasks"].pop(),
        lambda p: p[0]["tasks"].append(p[0]["tasks"][0]),
        lambda p: p[1]["tasks"][0].update(modality="text"),
        lambda p: p[1]["tasks"][0].update(source_hash=[]),
        lambda p: p[1]["tasks"][0].update(accuracy=0.7),
        lambda p: p[1]["tasks"][0]["choices"].update(none=["b"]),
        lambda p: p[0]["tasks"][0]["choices"].update(conditional=["b"]),
        lambda p: p[1]["tasks"][0]["choices"].pop("global"),
        lambda p: p[1]["tasks"][0]["choices"].update(conditional=["c", "b"]),
        lambda p: p[1]["tasks"][0]["choices"].update(conditional=["broken\n"]),
    ],
)
def test_reject_invalid_trajectory(change):
    plan, _ = _trial()
    change(plan)
    with pytest.raises(ResearchGitError):
        lock_transfer_protocol(plan)


@pytest.mark.parametrize("budget", [True, 0, 1.0, 2])
def test_reject_bad_budget_and_repeated_picks(budget):
    plan, _ = _trial()
    if budget == 2:
        for picks in plan[0]["tasks"][0]["choices"].values():
            picks.append(picks[0])
    with pytest.raises(ResearchGitError):
        lock_transfer_protocol(plan, budget=budget)


@pytest.mark.parametrize(
    "change",
    [
        lambda s: s.pop(),
        lambda s: s.append(s[0]),
        lambda s: s[1].update(s[0]),
        lambda s: s[1].update(method="extra"),
        lambda s: s[1].update(accuracy=True),
        lambda s: s[1].update(replication_accuracy=float("nan")),
        lambda s: s[1].update(accuracy=1.001),
        lambda s: s[1].update(arm="global"),
    ],
)
def test_reject_invalid_score(change):
    plan, scores = _trial()
    change(scores)
    with pytest.raises(ResearchGitError):
        _evaluate(plan, scores)


def test_external_pin_catches_modified_or_relocked_decisions_and_policy():
    plan, scores = _trial()
    protocol = lock_transfer_protocol(plan)
    pinned = protocol["protocol_hash"]
    protocol["checkpoints"][1]["tasks"][0]["choices"]["conditional"] = ["b"]
    relocked = lock_transfer_protocol(protocol["checkpoints"])
    changed_rules = lock_transfer_protocol(plan)
    changed_rules["policy"]["max_sign_p"] = 1
    for tampered in (protocol, relocked, changed_rules):
        with pytest.raises(ResearchGitError):
            evaluate_transfer(tampered, scores, expected_protocol_hash=pinned)
