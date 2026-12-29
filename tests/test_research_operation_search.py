"""End-to-end development search with measured, host-owned semantic receipts."""

import hashlib
import json

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from xscientist.research_operation_search import run_visual_operation_search
from xscientist.research_visual_semantics import (
    evaluate_visual_semantics,
    lock_visual_semantics,
)

Image = pytest.importorskip("PIL.Image")


def _receipt(tmp_path, score, *, baseline=1, candidate=2, threshold=0.5, source=0):
    def detect(image):
        if image.getpixel((0, 0))[0] in (3, 13):
            return []
        return [dict(label="coffee cup", confidence=0.8, box=[0, 0, 2, 2])]

    detect.detector_hash = digest("fixed detector")
    spec = dict(
        targets=[dict(part="private", label="coffee cup")],
        min_confidence=threshold,
        min_iou=0.4,
    )
    images = {}
    for role, color in zip(
        ("source", "baseline", "candidate"), (source, baseline, candidate)
    ):
        path = tmp_path / f"{color}.png"
        Image.new("RGB", (3, 3), (color, 0, 0)).save(path)
        images[role] = str(path)
        spec[role + "_hash"] = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    plan = lock_visual_semantics(spec, detector=detect)
    report = evaluate_visual_semantics(
        plan, images, detector=detect, expected_protocol_hash=plan["protocol_hash"]
    )
    return {spec["source_hash"]: dict(score=score, protocol=plan, report=report)}


def _wire(op="abs", alias="v"):
    graph = dict(nodes=[dict(id=alias, op=op, args=["x"])], outputs=dict(out=alias))
    return json.dumps(
        dict(
            result=dict(
                hypothesis="Test whether the new mapping preserves the subject.",
                graph=graph,
            )
        )
    )


def _search(*trials, **options):
    steps = iter(trials)
    defaults = dict(
        brief="Improve reconstruction under fixed size.",
        inputs=["x"],
        outputs=["out"],
        arities=dict(abs=1, neg=1, square=1),
        controls=dict.fromkeys(trials[0], 10),
        rounds=len(trials),
        respond=lambda _, req, fmt: _wire(("abs", "neg", "square")[req["round"] - 1]),
        evaluate=lambda plan: next(steps),
    )
    return run_visual_operation_search(**{**defaults, **options})


def test_repair_alias_duplicate_and_keep_semantically_eligible_incumbent(tmp_path):
    requests = []
    proposals = iter([_wire(), _wire(alias="renamed"), _wire("neg"), _wire("square")])

    def respond(_, request, fmt):
        requests.append(request)
        return next(proposals)

    first = _receipt(tmp_path, 12)
    result = _search(
        first,
        _receipt(tmp_path, 15, candidate=3),
        _receipt(tmp_path, 11, candidate=4),
        respond=respond,
    )
    assert result["status"] == "completed"
    assert result["spent"] == result["completed"] == 3
    assert [(r["round"], r["attempt"]) for r in requests] == [
        (1, 1),
        (2, 1),
        (2, 2),
        (3, 1),
    ]
    assert requests[0]["previous"] is requests[0]["incumbent"] is None
    assert requests[1]["correction"] is None and requests[2]["correction"]
    start, failed, last = result["trace"]
    assert requests[-1]["previous"] == failed["diagnosis"]
    assert requests[-1]["incumbent"] == requests[1]["incumbent"] is not None
    assert failed["diagnosis"]["semantics"]["regressions"] == 1
    assert not failed["diagnosis"]["semantics"]["eligible"]
    assert failed["diagnosis"]["reasons"]
    assert last["diagnosis"]["mean_gain_vs_baseline"] == 1
    assert last["diagnosis"]["mean_gain_vs_incumbent"] == -1
    assert result["selected"] == start["plan"]["graph_hash"]
    assert not result["scientific_promotion_allowed"]
    public = json.dumps(requests)
    assert all(
        x not in public
        for x in (next(iter(first)), "private", "coffee cup", str(tmp_path))
    )


def test_keep_matches_recovered_after_the_fixed_baseline(tmp_path):
    # The stable second subject keeps the fixed-baseline gate satisfied.
    first = _receipt(tmp_path, 11, baseline=13) | _receipt(
        tmp_path, 11, source=6, baseline=7, candidate=8
    )
    second = _receipt(tmp_path, 12, baseline=13, candidate=3) | _receipt(
        tmp_path, 12, source=6, baseline=7, candidate=9
    )
    result = _search(first, second)
    assert result["status"] == "completed"
    diagnosis = result["trace"][1]["diagnosis"]
    assert diagnosis["semantics"]["eligible"]
    assert diagnosis["mean_gain_vs_incumbent"] == 1
    assert diagnosis["lost_incumbent_matches"] == 1
    assert "incumbent_match_regression" in diagnosis["reasons"]
    assert result["selected"] == result["trace"][0]["plan"]["graph_hash"]


def test_first_ineligible_graph_cannot_set_the_score_to_beat(tmp_path):
    result = _search(_receipt(tmp_path, 20, candidate=3), _receipt(tmp_path, 11))
    first, second = result["trace"]
    assert first["selected"] is None
    assert "baseline_match_regression" in first["diagnosis"]["reasons"]
    assert second["diagnosis"]["mean_gain_vs_incumbent"] == 1
    assert result["selected"] == second["plan"]["graph_hash"]
    assert result.pop("search_hash") == digest(result)


@pytest.mark.parametrize(
    "change", [dict(baseline=5), dict(threshold=0.6), dict(source=7)]
)
def test_changed_control_or_cohort_stops_search(tmp_path, change):
    result = _search(
        _receipt(tmp_path, 11), _receipt(tmp_path, 13, candidate=4, **change)
    )
    assert result["status"] == "invalid_measurement"
    assert result["completed"] == 1 and result["spent"] == 2
    assert result["selected"] == result["trace"][0]["plan"]["graph_hash"]


@pytest.mark.parametrize(
    "score,minimum,eligible", [(10, 0, False), (9.9, 0.2, False), (9.8, 0.2, True)]
)
def test_minimization_and_strict_gain(tmp_path, score, minimum, eligible):
    result = _search(_receipt(tmp_path, score), direction="minimize", min_gain=minimum)
    assert result["status"] == "completed"
    assert (result["selected"] is not None) is eligible


def test_invalid_proposals_and_failed_callbacks_stop_without_leaking(tmp_path):
    def fail(*args):
        raise RuntimeError("private host failure")

    trial = _receipt(tmp_path, 11)
    denied = _search(trial, respond=lambda *_: _wire("unknown"), evaluate=fail)
    assert denied["status"] == "invalid_proposal" and denied["spent"] == 0
    for callback, expected, spent in [
        ("respond", "proposal_failed", 0),
        ("evaluate", "evaluation_failed", 1),
    ]:
        result = _search(trial, **{callback: fail})
        assert result["status"] == expected and result["spent"] == spent
        assert result["selected"] is None and "private host failure" not in json.dumps(
            result
        )


def test_reject_relabelled_or_corrupt_evidence(tmp_path):
    trial = _receipt(tmp_path, 12)
    key = next(iter(trial))
    replaced = {key: next(iter(_receipt(tmp_path, 12, source=7).values()))}
    assert _search(replaced)["status"] == "invalid_measurement"
    trial[key]["report"]["decision"] = "reject"
    assert _search(trial)["status"] == "invalid_measurement"


def test_preflight_refuses_inert_graph_and_repairs_encoding(tmp_path):
    calls = []
    bad = json.loads(_wire())
    bad["result"]["hypothesis"] = chr(0xD800)
    replies = iter([json.dumps(bad), _wire(), _wire("neg")])

    def probe(plan):
        op = plan["graph"]["nodes"][0]["op"]
        calls.append(op)
        plan.clear()
        return op == "neg"

    trial = _receipt(tmp_path, 11)
    result = _search(trial, feasible=probe, respond=lambda *_: next(replies))
    assert result["spent"] == result["completed"] == 1
    assert calls == ["abs", "neg"]
    assert result["trace"][0]["plan"]["graph"]["nodes"][0]["op"] == "neg"
    assert _search(trial, feasible=lambda _: False)["spent"] == 0
    with pytest.raises(RuntimeError):
        _search(trial, brief=chr(0xDC00))


def test_same_candidate_cannot_change_its_observed_matches(tmp_path):
    trial = _receipt(tmp_path, 11)
    changed = _receipt(tmp_path, 12, candidate=3)
    r = next(iter(changed.values()))
    r["protocol"]["spec"]["candidate_hash"] = next(iter(trial.values()))["protocol"][
        "spec"
    ]["candidate_hash"]
    for obj, key in [(r["protocol"], "protocol_hash"), (r["report"], "report_hash")]:
        obj[key] = digest({k: v for k, v in obj.items() if k != key})
        r["report"]["protocol_hash"] = r["protocol"]["protocol_hash"]
    assert _search(trial, changed)["status"] == "invalid_measurement"


def test_program_mode_repairs_budget_then_reuses_the_best_measured_program(tmp_path):
    requests = []

    def respond(system, request, fmt):
        requests.append(request)
        assert "complete, new operation program" in system
        graph = json.loads(_wire("abs" if request["round"] == 1 else "neg"))["result"][
            "graph"
        ]
        stage = dict(
            graph=graph, repeat=3 if len(requests) == 1 else 2, stop_on_no_gain=True
        )
        return json.dumps(
            dict(
                result=dict(
                    hypothesis="Test residual changes across iterations",
                    program=dict(stages=[stage]),
                )
            )
        )

    result = _search(
        _receipt(tmp_path, 11),
        _receipt(tmp_path, 10, candidate=4),
        respond=respond,
        program_steps=2,
    )
    assert result["completed"] == result["spent"] == 2
    assert requests[1]["correction"]
    plan = result["trace"][0]["plan"]
    assert requests[2]["incumbent"] == plan
    assert requests[2]["recent"][0]["program"] == plan["program"]
    assert result["selected"] == plan["program_hash"]
    assert result["protocol_kind"] == "xscientist.visual-program-search.v1"


@pytest.mark.parametrize("limit", [False, 0, 33, 2.0])
def test_program_search_rejects_invalid_budget(tmp_path, limit):
    with pytest.raises(RuntimeError):
        _search(_receipt(tmp_path, 11), program_steps=limit)
