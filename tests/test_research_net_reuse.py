"""Net objectives, paired delivery measurements and pinned multiround audit."""

from copy import deepcopy
import json

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from tests.test_research_asset_reuse import _repin, _task
from tests.test_research_workflow import _repo
from xscientist.research_asset_reuse import record_reuse_evidence, snapshot_asset_reuse
from xscientist.research_git import ResearchGitError
from xscientist.research_net_reuse import (
    evaluate_net_trajectory,
    lock_net_objective,
    lock_net_trajectory,
    net_reuse_batch,
    net_score,
)


def _objective(**changes):
    values = dict(byte_cap=100, cost_cap=4, context_hash=digest("matched evaluators"))
    return lock_net_objective(**{**values, **changes})


def _delivery(**changes):
    row = dict(
        psnr=20, ssim=0.5, bytes=100, code=0.75, visual=0.75, cost=2, failed=False
    )
    return {**row, **changes}


def test_penalize_failed_attempt_even_when_recovery_matches_the_baseline():
    obj = _objective()
    assert net_score(obj, _delivery()) == 24.45
    assert net_score(obj, _delivery(failed=True, cost=4)) == 24.35
    assert net_score(obj, _delivery(bytes=50)) == 25.45
    assert net_score(obj, _delivery(visual=0.25, code=0.25)) == 23.45
    assert net_score(obj, _delivery(visual=0.35, code=0.15)) == 23.45
    assert net_score(obj, _delivery(ssim=0.49, psnr=20.1)) == 24.45
    weights = dict(obj["weights"], bytes=1)
    alternate = _objective(weights=weights)
    weights["bytes"] = 0
    assert alternate["objective_hash"] != obj["objective_hash"]
    assert net_score(alternate, _delivery()) == 25.45
    alternate["weights"]["ssim"] = 1
    with pytest.raises(ResearchGitError, match="objective hash"):
        net_score(alternate, _delivery())


@pytest.mark.parametrize(
    "changes",
    [
        {"byte_cap": False},
        {"byte_cap": 1.25},
        {"cost_cap": 0},
        {"context_hash": "unbound"},
        {"weights": {"bytes": 1}},
        {"weights": dict(_objective()["weights"], failed=-1)},
        {"weights": dict.fromkeys(_objective()["weights"], 0)},
    ],
)
def test_invalid_objective(changes):
    with pytest.raises(ResearchGitError):
        _objective(**changes)


@pytest.mark.parametrize(
    "changes",
    [
        {"psnr": float("nan")},
        {"ssim": -1.01},
        {"bytes": 101},
        {"bytes": 100.0},
        {"bytes": 0},
        {"failed": 0},
        {"cost": -1},
        {"cost": 4.01},
        {"code": True},
        {"code": 1.1},
        {"visual": -0.1},
        {"raw_score": 25},
    ],
)
def test_invalid_deliveries(changes):
    with pytest.raises(ResearchGitError):
        net_score(_objective(), _delivery(**changes))


def _row(i):
    return dict(
        _task(i),
        outcomes=dict(
            n1=_delivery(),
            # PSNR alone would choose this method despite the override and expense.
            expensive=_delivery(psnr=20.1, cost=4, failed=True),
            compact=_delivery(bytes=75, ssim=0.55),
            better=_delivery(
                bytes=50, psnr=20.2, ssim=0.55, code=0.9, visual=0.85, cost=1
            ),
        ),
    )


@pytest.fixture(scope="module")
def panel(tmp_path_factory):
    obj = _objective()
    repo = _repo(tmp_path_factory.mktemp("learning"))
    examples = [_row(i) for i in range(12)]
    holdouts = [_row(i) for i in range(20, 28)]
    tasks = [_task(i) for i in range(20, 28)]
    snapshots = []
    for j in (1, 2, 3):
        names = list(examples[0]["outcomes"])[: j + 1]
        batch = net_reuse_batch(
            obj,
            baseline="n1",
            programs={m: digest(m) for m in names},
            feature_names=["edge"],
            examples=[
                dict(r, outcomes={m: r["outcomes"][m] for m in names})
                for r in examples[: 4 * j]
            ],
        )
        eid = record_reuse_evidence(repo, batch)["evidence_id"]
        repo.commit(stage="experiment", subject="Record paired delivered outcomes")
        snapshots.append(
            snapshot_asset_reuse(
                repo, evidence_ids=[eid], tasks=tasks, adaptive_risk=True
            )
        )
    pins = [snap["protocol"]["protocol_hash"] for snap in snapshots]
    trajectory = lock_net_trajectory(
        obj, snapshots, examples=examples, tasks=tasks, expected_hashes=pins
    )
    return json.loads(
        json.dumps(
            dict(
                obj=obj,
                snapshots=snapshots,
                examples=examples,
                holdouts=holdouts,
                expected_hashes=pins,
                expected_trajectory_hash=trajectory["trajectory_hash"],
            )
        )
    )


def test_net_scores_drive_committed_adaptive_routes_and_honest_pairing(panel):
    report = evaluate_net_trajectory(**panel)
    assert [r["learning_sources"] for r in report["rounds"]] == [4, 8, 12]
    assert [r["methods"] for r in report["rounds"]] == [2, 3, 4]
    assert [r["means"]["net"] for r in report["rounds"]] == [24.45, 25.45, 26.425]
    assert report["rounds"][1]["vs_previous"]["macro_delta"] == 1
    assert report["vs_first"] == report["vs_baseline"]
    assert report["vs_first"]["macro_delta"] == 1.975
    assert report["vs_first"]["wins"] == report["sources"] == 8
    assert report["components"]["bytes"]["macro_delta"] == 50
    assert report["components"]["cost"]["macro_delta"] == 1
    assert report["components"]["visual"]["wins"] == 8
    assert report["regressions"] == []
    assert report["monotone"] and report["recommendation"] == "candidate_for_review"
    assert report["scientific_promotion_allowed"] is False
    assert report.pop("report_hash") == digest(report)


def test_final_round_is_not_selected_on_holdout_performance(panel):
    data = deepcopy(panel)
    for row in data["holdouts"]:
        row["outcomes"]["compact"]["psnr"] = 30
    report = evaluate_net_trajectory(**data)
    assert not report["monotone"]
    assert report["rounds"][-1]["vs_previous"]["macro_delta"] < 0
    assert report["vs_baseline"]["macro_delta"] == 1.975
    assert report["recommendation"] == "retain_incumbent"


def test_regressed_code_semantics_block_review_despite_favorable_net(panel):
    data = deepcopy(panel)
    for row in data["holdouts"]:
        row["outcomes"]["better"]["code"] = 0.65
    report = evaluate_net_trajectory(**data)
    assert report["vs_baseline"]["wins"] == 8
    assert report["regressions"] == ["code"]
    assert report["recommendation"] == "retain_incumbent"


def test_raw_measurement_commitment_detects_even_equal_net_substitution(panel):
    data = deepcopy(panel)
    data["examples"][0]["outcomes"]["n1"].update(psnr=20.1, ssim=0.49)
    with pytest.raises(ResearchGitError, match="raw trajectory"):
        evaluate_net_trajectory(**data)
    del data["expected_trajectory_hash"]
    report = evaluate_net_trajectory(**data)
    assert not report["trajectory_pinned"]
    assert report["recommendation"] == "retain_incumbent"


@pytest.mark.parametrize(
    "change",
    [
        "feature",
        "task",
        "source_overlap",
        "missing_delivery",
        "over_budget",
        "duplicate",
        "history",
        "example",
        "pin",
        "policy",
        "version",
        "context",
        "invented_route",
        "objective",
        "reorder",
    ],
)
def test_missing_pairs_revised_measurements_or_changed_checkpoints(panel, change):
    data = deepcopy(panel)
    snapshots = data["snapshots"]
    early = snapshots[0]
    row = data["holdouts"][0]
    if change == "feature":
        row["features"] = [1]
    elif change == "task":
        row["domain"] = "other"
    elif change == "source_overlap":
        row["source_hash"] = data["examples"][-1]["source_hash"]
    elif change == "missing_delivery":
        del row["outcomes"]["expensive"]
    elif change == "over_budget":
        row["outcomes"]["expensive"]["bytes"] = 101
    elif change == "duplicate":
        data["examples"].append(data["examples"][-1])
    elif change == "history":
        snapshots[0] = snapshots[1]
    elif change == "example":
        data["examples"][0]["outcomes"]["n1"]["failed"] = True
    elif change == "pin":
        data["expected_hashes"][1] = digest("wrong")
    elif change == "policy":
        early["policy"]["min_gain"] = 1
    elif change == "version":
        early["settings"]["programs"]["n1"] = digest("different baseline")
    elif change == "context":
        data["obj"] = _objective(context_hash=digest("new acceptance"))
    elif change == "invented_route":
        s = row["source_hash"]
        early["decisions"][s]["selected"] = "expensive"
        early["decisions"][s]["guard"]["selected"] = "expensive"
        early["protocol"]["tasks"][0]["selected"] = "expensive"
    elif change == "objective":
        data["obj"] = _objective(cost_cap=5)
    elif change == "reorder":
        data["holdouts"].reverse()
    _repin(snapshots[0])
    data["expected_hashes"][0] = snapshots[0]["protocol"]["protocol_hash"]
    # Even without a separate raw hash, checkpoint replay rejects these edits.
    del data["expected_trajectory_hash"]
    with pytest.raises(ResearchGitError):
        evaluate_net_trajectory(**data)


def test_cli_replays_net_checkpoints_before_scoring(panel, tmp_path, capsys):
    from xscientist.research_cli import main

    def file(name, value):
        path = tmp_path / name
        path.write_text(json.dumps(value))
        return str(path)

    common = [
        "--objective",
        file("objective", panel["obj"]),
        "--examples",
        file("examples", panel["examples"]),
        "--json",
    ]
    for j, snap in enumerate(panel["snapshots"]):
        common += ["--checkpoint", file(str(j), snap), panel["expected_hashes"][j]]
    tasks = [
        {k: v for k, v in row.items() if k != "outcomes"} for row in panel["holdouts"]
    ]
    capsys.readouterr()
    assert main(["methods", "net-lock", *common, "--tasks", file("tasks", tasks)]) == 0
    pin = json.loads(capsys.readouterr().out)["trajectory_hash"]
    assert pin == panel["expected_trajectory_hash"]
    args = [
        "methods",
        "net-audit",
        *common,
        "--holdouts",
        file("holdouts", panel["holdouts"]),
        "--trajectory-hash",
    ]
    assert main(args + [pin]) == 0
    assert json.loads(capsys.readouterr().out) == evaluate_net_trajectory(**panel)
    assert main(args + [digest("substitution")]) == 2
    assert "hash" in capsys.readouterr().err
