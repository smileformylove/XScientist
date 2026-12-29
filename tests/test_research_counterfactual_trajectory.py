"""Pin independently fitted plans and evaluate exactly one final catalog."""

from copy import deepcopy
import json

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from tests.test_research_asset_reuse import _task
from tests.test_research_net_reuse import _objective, _row
from tests.test_research_workflow import _repo
from xscientist.research_asset_reuse import record_reuse_evidence, snapshot_asset_reuse
from xscientist.research_counterfactual_reuse import (
    audit_counterfactual_reuse,
    lock_counterfactual_reuse,
)
from xscientist.research_counterfactual_trajectory import (
    evaluate_counterfactual_trajectory,
    lock_counterfactual_trajectory,
)
from xscientist.research_git import ResearchGitError
from xscientist.research_net_reuse import net_reuse_batch


@pytest.fixture(scope="module")
def panel(tmp_path_factory):
    repo = _repo(tmp_path_factory.mktemp("counterfactual"))
    obj = _objective()
    examples = [_row(i) for i in range(12)]
    tasks = [_task(i) for i in range(20, 28)]
    snapshots, plans, hashes = [], [], []
    for j in (1, 2, 3):
        names = list(examples[0]["outcomes"])[: j + 1]
        development = [
            dict(r, outcomes={m: r["outcomes"][m] for m in names})
            for r in examples[: j * 4]
        ]
        batch = net_reuse_batch(
            obj,
            baseline="n1",
            programs={m: digest(m) for m in names},
            feature_names=["edge"],
            examples=development,
        )
        eid = record_reuse_evidence(repo, batch)["evidence_id"]
        repo.commit(stage="experiment", subject="Record measured paired outcomes")
        snap = snapshot_asset_reuse(
            repo, evidence_ids=[eid], tasks=tasks, adaptive_risk=True
        )
        snapshots.append(snap)
        hashes.append(snap["protocol"]["protocol_hash"])
        plans.append(
            lock_counterfactual_reuse(
                obj, snap, expected_hash=hashes[-1], examples=development, tasks=tasks
            )
        )
    ctx = dict(
        obj=obj,
        snapshots=snapshots,
        expected_hashes=hashes,
        examples=examples[::-1],
        tasks=tasks,
        plans=plans,
        expected_plan_hashes=[p["plan_hash"] for p in plans],
    )
    trajectory = lock_counterfactual_trajectory(**ctx)
    audit = dict(
        obj=obj,
        trajectory=trajectory,
        expected_trajectory_hash=trajectory["trajectory_hash"],
        holdouts=[_row(i) for i in range(20, 28)],
    )
    return json.loads(json.dumps([ctx, audit]))


def test_paired_cli_replays_frozen_plans(panel, tmp_path, capsys):
    from xscientist.research_cli import main

    ctx, audit = panel

    def save(name, value):
        path = tmp_path / (name + ".json")
        path.write_text(json.dumps(value))
        return str(path)

    def run(command, *args, code=0):
        capsys.readouterr()
        actual = main(["methods", command, *args, "--json"])
        result = capsys.readouterr()
        assert actual == code, result.err
        if code == 2:
            assert result.err and not result.out
            return
        return json.loads(result.out)

    common = [
        "--objective",
        save("obj", ctx["obj"]),
        "--examples",
        save("dev", ctx["examples"]),
    ]
    for j, (snapshot, plan) in enumerate(zip(ctx["snapshots"], ctx["plans"])):
        common.extend(
            [
                "--checkpoint",
                save(f"s{j}", snapshot),
                ctx["expected_hashes"][j],
                "--counterfactual-plan",
                save(f"p{j}", plan),
                ctx["expected_plan_hashes"][j],
            ]
        )
    tasks = save("tasks", ctx["tasks"])
    assert run("net-lock", *common, "--tasks", tasks) == audit["trajectory"]
    run("net-lock", *common[:-3], "--tasks", tasks, code=2)
    run("net-lock", *common[:-1], digest("wrong"), "--tasks", tasks, code=2)
    common.extend(
        ["--holdouts", save("holdouts", audit["holdouts"]), "--trajectory-hash"]
    )
    result = run("net-audit", *common, audit["expected_trajectory_hash"])
    assert result == evaluate_counterfactual_trajectory(**audit)
    run(
        "net-audit",
        *common,
        audit["trajectory"]["net_trajectory"]["trajectory_hash"],
        code=2,
    )


def test_common_panel_replays_joint_and_separate_deltas(panel):
    ctx, audit = deepcopy(panel)
    s = evaluate_counterfactual_trajectory(**audit)
    a, b, c = s["rounds"]
    assert s["sources"] == 8 and s["holdouts_hash"] == digest(audit["holdouts"])
    assert [r["learning_sources"] for r in s["rounds"]] == [4, 8, 12]
    assert [r["methods"] for r in s["rounds"]] == [2, 3, 4]
    assert (
        a["vs_previous"]
        is a["joint_vs_previous"]
        is a["components_vs_previous"]
        is None
    )
    assert a["vs_first"]["sign_p_greater"] == 1
    assert a["joint_vs_baseline"] == 0
    assert b["joint_vs_baseline"] == b["joint_vs_previous"] == b["joint_vs_first"] == 8
    assert c["means"]["net"] == 26.425
    assert c["components"]["bytes"]["macro_delta"] == 50
    assert c["components_vs_previous"]["bytes"]["macro_delta"] == 25
    assert c["vs_previous"]["macro_delta"] == 0.975
    assert s["vs_first"]["macro_delta"] == 1.975
    assert s["vs_first"]["sign_p"] == 2 / 256
    assert s["vs_first"]["sign_p_greater"] == 1 / 256
    assert s["monotone"] and s["supported_vs_first"] and s["supported_vs_baseline"]
    assert s["joint_vs_baseline"] == s["joint_vs_first"] == 8
    report = audit_counterfactual_reuse(
        ctx["obj"],
        ctx["plans"][-1],
        expected_plan_hash=ctx["expected_plan_hashes"][-1],
        holdouts=audit["holdouts"],
    )
    assert c["audit_hash"] == report["report_hash"]
    assert c["routing"] == report["routing"]
    assert not s["scientific_promotion_allowed"]
    assert s.pop("report_hash") == digest(s)


def test_holdout_peak_cannot_replace_prespecified_last_round(panel):
    _, audit = deepcopy(panel)
    for row in audit["holdouts"]:
        row["outcomes"]["compact"].update(psnr=30)
        row["outcomes"]["better"].update(code=0.6)
    s = evaluate_counterfactual_trajectory(**audit)
    assert not s["monotone"] and s["supported_vs_first"]
    assert s["vs_baseline"]["wins"] == 8
    assert s["joint_vs_baseline"] == s["joint_vs_first"] == 0
    assert s["rounds"][-1]["vs_previous"]["sign_p_greater"] == 1
    assert s["rounds"][-1]["components_vs_first"]["code"]["losses"] == 8


def test_sign_upper_tail_and_missed_opportunity_with_ties(panel):
    _, audit = deepcopy(panel)
    for i, row in enumerate(audit["holdouts"]):
        if i >= 4:
            row["outcomes"]["better"] = row["outcomes"]["n1"].copy()
        elif i >= 2:
            row["outcomes"]["better"]["psnr"] = 10
    s = evaluate_counterfactual_trajectory(**audit)
    last = s["rounds"][-1]
    assert s["vs_first"]["ties"] == 4
    assert s["vs_first"]["sign_p"] == 1
    assert s["vs_first"]["sign_p_greater"] == 11 / 16
    assert not s["supported_vs_first"]
    assert last["joint_vs_baseline"] == 2
    assert last["routing"]["selected"]["harmful_reuse"] == 2
    assert last["routing"]["selected"]["joint_false_rejections"] == 0


def test_lock_is_detached_and_does_not_refit_trusted_counterfactuals(
    panel, monkeypatch
):
    from xscientist import research_counterfactual_reuse as counterfactual

    def no_refit(*a, **kw):
        raise AssertionError("unexpected counterfactual retraining")

    monkeypatch.setattr(counterfactual, "_calibrate", no_refit)
    ctx, audit = deepcopy(panel)
    ctx["examples"].reverse()
    trajectory = lock_counterfactual_trajectory(**ctx)
    ctx["plans"][0]["calibration"].clear()
    ctx["expected_plan_hashes"].clear()
    assert trajectory == audit["trajectory"]
    assert evaluate_counterfactual_trajectory(**audit)["sources"] == 8


@pytest.mark.parametrize(
    "change",
    ["short", "pin", "plan", "order", "repeated", "equal_score", "trajectory", "task"],
)
def test_reject_mismatched_plan_history_and_original_components(panel, change):
    ctx, _ = deepcopy(panel)
    if change == "short":
        ctx["plans"].pop()
    elif change == "pin":
        ctx["expected_plan_hashes"][0] = digest("other")
    elif change == "plan":
        ctx["plans"][1]["calibration"].clear()
    elif change == "order":
        ctx["plans"].reverse()
        ctx["expected_plan_hashes"].reverse()
    elif change == "repeated":
        for k in ("snapshots", "expected_hashes", "plans", "expected_plan_hashes"):
            ctx[k][1] = ctx[k][0]
    elif change == "equal_score":
        ctx["examples"][-1]["outcomes"]["n1"].update(psnr=20.1, ssim=0.49)
    elif change == "trajectory":
        ctx["snapshots"].reverse()
        ctx["expected_hashes"].reverse()
    elif change == "task":
        ctx["tasks"].reverse()
    with pytest.raises(ResearchGitError):
        lock_counterfactual_trajectory(**ctx)


@pytest.mark.parametrize(
    "field",
    [
        "examples_hash",
        "protocol_hash",
        "objective_hash",
        "tasks_hash",
        "min_gain",
        "settings",
        "incumbent",
    ],
)
def test_independently_pinned_plan_must_describe_exact_snapshot(panel, field):
    ctx, _ = deepcopy(panel)
    p = ctx["plans"][0]
    if field == "min_gain":
        p[field] = 0.4
    elif field == "settings":
        p[field]["feature_names"] = ["other"]
    elif field == "incumbent":
        p["decisions"][digest(20)][field] = "expensive"
    else:
        p[field] = digest("other")
    del p["plan_hash"]
    ctx["expected_plan_hashes"][0] = p["plan_hash"] = digest(p)
    with pytest.raises(ResearchGitError):
        lock_counterfactual_trajectory(**ctx)


@pytest.mark.parametrize(
    "change",
    [
        "objective",
        "pin",
        "plan",
        "task",
        "feature",
        "missing",
        "extra",
        "bytes",
        "order",
    ],
)
def test_unseen_panel_must_be_exact_complete_and_ordered(panel, change):
    _, audit = deepcopy(panel)
    row = audit["holdouts"][0]
    if change == "objective":
        audit["obj"] = _objective(byte_cap=101)
    elif change == "pin":
        audit["expected_trajectory_hash"] = digest("other")
    elif change == "plan":
        audit["trajectory"]["plans"][0]["calibration"].clear()
    elif change == "task":
        row["source_hash"] = digest(0)
    elif change == "feature":
        row["features"] = [1]
    elif change == "missing":
        del row["outcomes"]["expensive"]
    elif change == "extra":
        row["outcomes"]["other"] = row["outcomes"]["n1"]
    elif change == "bytes":
        row["outcomes"]["compact"]["bytes"] = 101
    elif change == "order":
        audit["holdouts"].reverse()
    with pytest.raises(ResearchGitError):
        evaluate_counterfactual_trajectory(**audit)


@pytest.mark.parametrize("key", ["plans", "learning_sources", "plan_hashes"])
def test_incomplete_sequences_even_if_rehashed(panel, key):
    _, audit = deepcopy(panel)
    trajectory = audit["trajectory"]
    trajectory[key].clear()
    del trajectory["trajectory_hash"]
    trajectory["trajectory_hash"] = audit["expected_trajectory_hash"] = digest(
        trajectory
    )
    with pytest.raises(ResearchGitError, match="sequence"):
        evaluate_counterfactual_trajectory(**audit)


def test_boolean_margin_cannot_be_substituted_for_zero(panel):
    ctx, _ = deepcopy(panel)
    p = ctx["plans"][0]
    p["min_gain"] = False
    del p["plan_hash"]
    ctx["expected_plan_hashes"][0] = p["plan_hash"] = digest(p)
    with pytest.raises(ResearchGitError, match="evidence"):
        lock_counterfactual_trajectory(**ctx)
