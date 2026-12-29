"""Cross-task reuse and actual effect from versioned development receipts."""

from copy import deepcopy
import json

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from tests.test_research_workflow import _repo
from xscientist.research_asset_contribution import evaluate_asset_contribution
from xscientist.research_asset_reuse import (
    compare_reuse_growth,
    design_asset_reuse,
    record_reuse_evidence,
    snapshot_asset_reuse,
)
from xscientist.research_git import ResearchGitError


def _task(i, x=0):
    return dict(source_hash=digest(i), domain="unseen", features=[x])


def _spec():
    return {
        "metric": "psnr_db",
        "direction": "maximize",
        "baseline": "control",
        "programs": {k: digest(k) for k in ("control", "general", "expert")},
        "feature_names": ["edge_fraction"],
        "examples": [
            {
                **_task(i, int(i >= 5)),
                "domain": "animals" if i < 5 else "cities",
                "scores": {"control": 21, "general": 22, "expert": 25 if i < 5 else 14},
            }
            for i in range(10)
        ],
    }


def test_cross_task_transfer_and_ablation_against_strong_control():
    spec = _spec()
    result = design_asset_reuse(spec, [_task(20), _task(21, 1)])
    plan = result["protocol"]
    first, second = plan["tasks"]
    assert first["selected"] == "expert" and first["global"] == "general"
    assert first["without"] == {"general": "expert", "expert": "general"}
    assert second["selected"] == "general" and second["without"]["general"] == "control"
    assert all(
        n["cross_domain"] and n["domain"] == "animals"
        for n in result["decisions"][digest(20)]["neighbors"]
    )
    scores = [
        dict(source_hash=digest(i), method=name, score=score)
        for i, values in [(20, [21, 22, 24]), (21, [22, 23, 18])]
        for name, score in zip(["control", "general", "expert"], values)
    ]
    report = evaluate_asset_contribution(
        plan, scores, expected_protocol_hash=plan["protocol_hash"]
    )
    assert report["vs_fixed"]["macro_delta"] == 2
    assert report["vs_global"]["macro_delta"] == 1
    expert = report["assets"]["expert"]
    assert expert["realized"]["macro_delta"] == 1
    assert expert["forced_vs_fixed"]["macro_delta"] == -0.5
    assert plan["context_hash"] == digest(
        {k: v for k, v in result.items() if k != "protocol"}
    )
    spec["examples"].reverse()
    assert design_asset_reuse(spec, [_task(20), _task(21, 1)]) == json.loads(
        json.dumps(result)
    )


def test_query_scaling_and_guard_are_independent_of_other_holdouts():
    spec = _spec()
    first = design_asset_reuse(spec, [_task(22)])
    extended = design_asset_reuse(spec, [_task(22), _task(23, 50)])
    assert first["decisions"][digest(22)] == extended["decisions"][digest(22)]
    row = extended["decisions"][digest(23)]
    assert row["selected"] == "control" and row["neighbors"] == []
    spec["examples"] = spec["examples"][:2]
    result = design_asset_reuse(spec, [_task(22, 1)], min_gain=1)
    assert result["decisions"][digest(22)]["selected"] == "control"
    assert result["global_rows"]["general"]["reason"] == "unstable_gain"
    spec["examples"] = spec["examples"][:1]
    assert (
        design_asset_reuse(spec, [_task(22)])["protocol"]["tasks"][0]["global"]
        == "control"
    )


def test_no_one_outlier_or_repeated_losses_can_establish_reuse():
    spec = _spec()
    for row, value in zip(spec["examples"], [100, 21.1, 21.1, 21.1, 12]):
        row["scores"]["expert"] = value
    local = design_asset_reuse(spec, [_task(22)])["decisions"][digest(22)]
    assert local["rows"]["expert"]["reason"] == "unstable_gain"
    assert local["selected"] == "general"
    for row, value in zip(spec["examples"], [30, 30, 30, 20, 20]):
        row["scores"]["expert"] = value
    local = design_asset_reuse(spec, [_task(22)])["decisions"][digest(22)]
    assert local["rows"]["expert"]["reason"] == "inconsistent_gain"


def test_loss_minimization_and_context_hash_bindings():
    spec = _spec()
    spec.update(metric="mae", direction="minimize")
    result = design_asset_reuse(spec, [_task(21, 1)])
    assert result["decisions"][digest(21)]["selected"] == "expert"
    original = result["protocol"]["protocol_hash"]
    for key in ("feature_names", "programs", "metric"):
        other = deepcopy(spec)
        other[key] = {
            "feature_names": ["texture"],
            "programs": {**spec["programs"], "expert": digest("v2")},
            "metric": "rmse",
        }[key]
        assert (
            design_asset_reuse(other, [_task(21, 1)])["protocol"]["protocol_hash"]
            != original
        )


@pytest.mark.parametrize(
    "bad",
    [
        [],
        [_task(20), _task(20)],
        [_task(3)],
        [dict(_task(20), scores={})],
        [dict(_task(20), features=[1, 2])],
        [_task(20, True)],
        [_task(20, float("nan"))],
        [dict(_task(20), domain="")],
    ],
)
def test_score_leakage_duplicate_sources_and_invalid_features_rejected(bad):
    with pytest.raises(ResearchGitError):
        design_asset_reuse(_spec(), bad)


@pytest.mark.parametrize(
    "kind",
    [
        "duplicate",
        "alias",
        "missing",
        "score",
        "extra",
        "threshold",
        "direction",
        "empty",
    ],
)
def test_invalid_development_batches_rejected(kind):
    spec = _spec()
    example = spec["examples"][0]
    if kind == "duplicate":
        spec["examples"].append(example)
    if kind == "alias":
        spec["programs"]["expert"] = spec["programs"]["general"]
    if kind == "missing":
        example["scores"].pop("expert")
    if kind == "score":
        example["scores"]["expert"] = float("inf")
    if kind == "extra":
        example["scores"]["unbound"] = 9
    if kind == "direction":
        spec["direction"] = "higher"
    if kind == "empty":
        spec["examples"] = []
    with pytest.raises(ResearchGitError):
        design_asset_reuse(
            spec, [_task(20)], min_gain=False if kind == "threshold" else 0
        )


def test_committed_disjoint_versioned_evidence_only(tmp_path):
    repo = _repo(tmp_path)
    first = _spec()
    second = deepcopy(first)
    first["examples"] = first["examples"][:5]
    second["examples"] = second["examples"][5:]
    a, b = [
        record_reuse_evidence(repo, batch)["evidence_id"] for batch in (first, second)
    ]

    def snapshot(*refs, task=20):
        return snapshot_asset_reuse(repo, evidence_ids=list(refs), tasks=[_task(task)])

    with pytest.raises(ResearchGitError, match="committed"):
        snapshot(a, b)
    repo.commit(stage="experiment", subject="Record independent paired trials")
    result = snapshot(a, b)
    assert result["protocol"]["tasks"][0]["selected"] == "expert"
    assert snapshot(b, a) == result
    assert result["provenance"]["head"] == repo.status()["head"]
    assert repo.status()["worktree_clean"]
    with pytest.raises(ResearchGitError, match="distinct evidence"):
        snapshot(a, a)
    with pytest.raises(ResearchGitError, match="previously used"):
        snapshot(a, task=7)
    changed = deepcopy(second)
    changed["programs"]["expert"] = digest("new")
    other = record_reuse_evidence(repo, changed)["evidence_id"]
    repo.commit(stage="experiment", subject="Change code")
    with pytest.raises(ResearchGitError, match="catalog"):
        snapshot(a, other)
    repo.record(
        "evidence",
        {"result": "Correct trial metadata."},
        state="completed",
        relations=[{"type": "supersedes", "target": a}],
    )
    repo.commit(stage="evidence", subject="Supersede trial")
    with pytest.raises(ResearchGitError, match="active committed"):
        snapshot(a)


def test_threshold_is_strict_for_decimal_scores():
    spec = _spec()
    for row in spec["examples"]:
        row["scores"].update(control=21.9, expert=22.1)
    plan = design_asset_reuse(spec, [_task(20)], min_gain=0.2)
    assert plan["decisions"][digest(20)]["selected"] == "control"
    assert plan["global_rows"]["expert"]["min_leave_one_out_gain"] == 0.2


@pytest.fixture(scope="module")
def growth(tmp_path_factory):
    repo = _repo(tmp_path_factory.mktemp("growth"))
    spec = _spec()
    tasks = [_task(i) for i in range(20, 30)]
    batches = [spec["examples"][5:], spec["examples"][:5]]
    refs, snapshots = [], []
    for batch in batches:
        receipt = record_reuse_evidence(repo, dict(spec, examples=batch))
        refs.append(receipt["evidence_id"])
        repo.commit(stage="experiment", subject="Add an independent batch")
        snapshots.append(snapshot_asset_reuse(repo, evidence_ids=refs, tasks=tasks))
    scores = [
        dict(source_hash=t["source_hash"], method=m, score=v)
        for t in tasks
        for m, v in (("control", 20), ("general", 21), ("expert", 23))
    ]
    return (*snapshots, scores)


def _growth(old, new, scores):
    return compare_reuse_growth(
        old,
        new,
        scores,
        earlier_hash=old["protocol"]["protocol_hash"],
        later_hash=new["protocol"]["protocol_hash"],
    )


def test_growth_against_both_controls_and_no_promotion(growth):
    old, new, scores = growth
    result = _growth(*growth)
    assert result == _growth(old, new, scores[::-1])
    assert result["changed_routes"] == 10
    assert (result["earlier_learning_sources"], result["later_learning_sources"]) == (
        5,
        10,
    )
    assert result["vs_earlier"]["macro_delta"] == 3
    assert result["vs_earlier"]["sign_p"] == 2 / 1024
    effects = evaluate_asset_contribution(
        new["protocol"], scores, expected_protocol_hash=result["later_hash"]
    )
    assert result["vs_global"] == effects["vs_global"]
    assert result["scores_hash"] == effects["scores_hash"]
    assert result["recommendation"] == "candidate_for_review"
    assert result["scientific_promotion_allowed"] is False
    assert result.pop("report_hash") == digest(result)


@pytest.mark.parametrize(
    "values",
    [
        [19] * 10,  # regression
        [21] * 10,  # improves over the incumbent but ties global
        [23] * 5 + [21] * 5,  # positive but too few wins against global
        [50] + [22] * 8 + [10],  # one improvement drives the positive average
    ],
)
def test_retain_incumbent_if_either_comparison_fails(growth, values):
    old, new, scores = deepcopy(growth)
    for row, value in zip(scores[2::3], values):
        row["score"] = value
    assert _growth(old, new, scores)["recommendation"] == "retain_incumbent"


def _repin(snapshot):
    plan = snapshot.pop("protocol")
    plan["context_hash"] = digest(snapshot)
    plan.pop("protocol_hash")
    plan["protocol_hash"] = digest(plan)
    snapshot["protocol"] = plan


def test_growth_normalizes_minimized_scores(growth):
    old, new, scores = deepcopy(growth)
    for snapshot in (old, new):
        snapshot["settings"]["direction"] = snapshot["protocol"]["direction"] = (
            "minimize"
        )
        _repin(snapshot)
    for row in scores:
        row["score"] *= -1
    assert _growth(old, new, scores)["vs_earlier"] == _growth(*growth)["vs_earlier"]


def test_growth_requires_two_independent_pins_and_verified_scores(growth):
    old, new, scores = deepcopy(growth)
    with pytest.raises(ResearchGitError, match="pinned"):
        compare_reuse_growth(
            old,
            new,
            scores,
            earlier_hash=digest(1),
            later_hash=new["protocol"]["protocol_hash"],
        )
    with pytest.raises(ResearchGitError, match="one score"):
        _growth(old, new, scores[:-1])
    with pytest.raises(ResearchGitError, match="superset"):
        _growth(new, new, scores)
    old["examples_hash"] = digest("replaced")
    with pytest.raises(ResearchGitError, match="context hash"):
        _growth(old, new, scores)
    new["protocol"]["tasks"][0]["selected"] = "control"
    with pytest.raises(ResearchGitError, match="protocol hash"):
        _growth(growth[0], new, scores)


@pytest.mark.parametrize(
    "change",
    ["program", "features", "policy", "tasks", "source", "learning", "provenance"],
)
def test_growth_rejects_incomparable_but_pinned_snapshots(growth, change):
    old, new, scores = deepcopy(growth)
    if change == "program":
        new["settings"]["programs"]["expert"] = digest("revised")
    if change == "features":
        new["settings"]["feature_names"] = ["other"]
    if change == "policy":
        new["policy"]["min_gain"] = 0.1
    if change == "tasks":
        new["tasks_hash"] = digest("other inputs")
    if change == "source":
        row = new["protocol"]["tasks"][0]
        new["decisions"][digest(70)] = new["decisions"].pop(row["source_hash"])
        row["source_hash"] = digest(70)
    if change == "learning":
        new["protocol"]["learning_sources"].remove(
            old["protocol"]["learning_sources"][0]
        )
    if change == "provenance":
        new["provenance"] = None
    _repin(new)
    with pytest.raises(ResearchGitError):
        _growth(old, new, scores)


def _close_rivals(n=6):
    spec = _spec()
    spec["examples"] = [
        dict(
            _task(i, int(i >= n)),
            scores=dict(control=21, general=24.9, expert=25 if i < n else 14),
        )
        for i in range(2 * n)
    ]
    return spec


def test_guard_optional_and_scores_forbidden():
    args = _spec(), [_task(20), _task(21, 1)]
    default = design_asset_reuse(*args)
    assert default == design_asset_reuse(*args, guard_negative_transfer=False)
    assert (
        default["protocol"]["protocol_hash"]
        == "sha256:c6aaed35226873ecbb01e9ca6b0386b9355eac4c3c95b0a70b7620ce86cad30c"
    )
    with pytest.raises(ResearchGitError, match="boolean"):
        design_asset_reuse(*args, guard_negative_transfer=1)
    with pytest.raises(ResearchGitError):
        design_asset_reuse(
            _spec(), [dict(_task(20), scores={})], guard_negative_transfer=True
        )
    with pytest.raises(ResearchGitError, match="previously used"):
        design_asset_reuse(_spec(), [_task(1)], guard_negative_transfer=True)


@pytest.mark.parametrize("direction", ["maximize", "minimize"])
def test_guard_requires_margin_over_global_and_reruns_every_removal(direction):
    spec = _close_rivals()
    if direction == "minimize":
        spec["direction"] = direction
        for row in spec["examples"]:
            row["scores"] = {k: -v for k, v in row["scores"].items()}

    def run(batch):
        return design_asset_reuse(
            batch, [_task(20)], min_gain=0.1, guard_negative_transfer=True
        )

    guarded = run(spec)
    guard = guarded["decisions"][digest(20)]["guard"]
    assert (
        guard["proposed"] == "expert"
        and guard["selected"] == guard["pooled"] == "general"
    )
    assert guard["reason"] == "vs_global_unstable_gain"
    assert guard["vs_fixed"]["reason"] == "supported"
    assert guard["vs_global"]["min_leave_one_out_gain"] == 0.1
    assert all(
        f["gain_vs_global"] == 0.1 and f["gain_vs_fixed"] == 4 for f in guard["folds"]
    )
    route = guarded["protocol"]["tasks"][0]
    assert route["without"] == {"expert": "general", "general": "expert"}
    for removed, audit in guard["without"].items():
        reduced = deepcopy(spec)
        del reduced["programs"][removed]
        for row in reduced["examples"]:
            del row["scores"][removed]
        rerun = run(reduced)["decisions"][digest(20)]["guard"]
        rerun.pop("without")
        assert rerun == audit and audit["selected"] == route["without"][removed]
    spec["examples"].reverse()
    assert run(spec) == guarded


def test_guard_recomputes_each_vote_without_its_source():
    spec = _close_rivals(5)
    result = design_asset_reuse(
        spec, [_task(20), _task(21, 10)], guard_negative_transfer=True
    )
    guard = result["decisions"][digest(20)]["guard"]
    assert guard["reason"] == "unstable_neighborhood"
    assert guard["vs_global"]["sources"] == 0
    assert guard["selected"] == "general"
    assert result["decisions"][digest(21)]["guard"]["reason"] == "no_local_support"
    for vote in guard["folds"]:
        held = next(
            r for r in spec["examples"] if r["source_hash"] == vote["source_hash"]
        )
        query = {k: v for k, v in held.items() if k != "scores"}
        train = [r for r in spec["examples"] if r is not held]
        fold = design_asset_reuse(dict(spec, examples=train), [query])["protocol"][
            "tasks"
        ][0]
        assert vote["status"] == "different_proposal"
        assert vote["proposed"] == fold["selected"] and vote["pooled"] == fold["global"]
        assert "gain_vs_global" not in vote


def test_guard_growth_must_compare_same_policy(tmp_path):
    repo = _repo(tmp_path)
    spec = _close_rivals()
    refs = []
    for batch in [spec["examples"][6:], spec["examples"][:6]]:
        refs.append(
            record_reuse_evidence(repo, dict(spec, examples=batch))["evidence_id"]
        )
    repo.commit(stage="experiment", subject="Paired scores from two neighborhoods")

    def snapshot(ids, enabled):
        return snapshot_asset_reuse(
            repo, evidence_ids=ids, tasks=[_task(20)], guard_negative_transfer=enabled
        )

    old, new = snapshot(refs[:1], True), snapshot(refs, True)
    assert new["decisions"][digest(20)]["guard"]["reason"] == "supported"
    scores = [
        dict(source_hash=digest(20), method=m, score=v)
        for m, v in dict(control=21, general=23, expert=25).items()
    ]
    result = _growth(old, new, scores)
    assert (
        result["vs_earlier"]["macro_delta"] == 2
        and result["vs_global"]["macro_delta"] == 2
    )
    with pytest.raises(ResearchGitError, match="identical"):
        _growth(snapshot(refs[:1], False), new, scores)
    assert new["policy"]["guard_version"] == "v2"
    legacy = deepcopy(old)
    del legacy["policy"]["guard_version"]
    _repin(legacy)
    with pytest.raises(ResearchGitError, match="identical"):
        _growth(legacy, new, scores)
    new["decisions"][digest(20)]["guard"]["reason"] = "changed"
    with pytest.raises(ResearchGitError, match="context hash"):
        _growth(old, new, scores)


@pytest.mark.parametrize("direction", ["maximize", "minimize"])
def test_guard_vetoes_harmful_global_even_after_removal(direction):
    spec = _spec()
    spec["direction"] = direction
    sign = 1 if direction == "maximize" else -1
    spec["examples"] = [
        dict(
            _task(i, int(i >= 5)),
            scores=dict(
                control=sign * 0.50,
                expert=sign * (0.45 if i < 5 else 0.55),
                general=sign * (0.54 if i < 5 else 0.30),
            ),
        )
        for i in range(16)
    ]

    def route():
        return design_asset_reuse(spec, [_task(20)], guard_negative_transfer=True)

    result = route()
    audit = result["decisions"][digest(20)]["guard"]
    assert audit["proposal_reason"] == "unstable_neighborhood"
    assert audit["reason"] == "harmful_global"
    assert result["protocol"]["tasks"][0]["without"]["general"] == "control"
    del spec["programs"]["general"]
    for row in spec["examples"]:
        del row["scores"]["general"]
    reduced = route()["decisions"][digest(20)]["guard"]
    reduced.pop("without")
    assert reduced == audit["without"]["general"]
    assert reduced["pooled"] == "expert" and reduced["selected"] == "control"
    assert reduced["proposal_reason"] == "no_local_support"
    assert reduced["fixed_vs_global"]["wins"] == 5
    assert reduced["fixed_vs_global"]["min_leave_one_out_gain"] == 0.05


@pytest.mark.parametrize("losses", [[-8], [-1.9, -1.9]])
def test_guard_keeps_boundary_ties_in_query_and_leave_one_out_folds(losses):
    # Five wins sort first by source hash. Later ties change either the
    # original proposal (six sources) or its fold support (seven sources).
    spec = _spec()
    del spec["programs"]["general"]
    near = sorted(
        [_task(i) for i in range(5 + len(losses))], key=lambda r: r["source_hash"]
    )
    far = [_task(i, 1) for i in range(7, 17)]
    spec["examples"] = [
        dict(row, scores=dict(control=0, expert=score))
        for row, score in zip(near + far, [1] * 5 + losses + [-2] * len(far))
    ]
    plain = design_asset_reuse(spec, [_task(20)])["decisions"][digest(20)]
    assert len(plain["neighbors"]) == 5 and plain["selected"] == "expert"
    guarded = design_asset_reuse(spec, [_task(20)], guard_negative_transfer=True)
    decision = guarded["decisions"][digest(20)]
    assert len(decision["neighbors"]) == len(near)
    assert decision["selected"] == "control"
    audit = decision["guard"]
    if len(losses) == 1:
        assert audit["reason"] == "no_local_support"
    else:
        assert audit["proposed"] == "expert"
        assert audit["reason"] == "unstable_neighborhood"
        assert [v["status"] for v in audit["folds"]] == ["different_proposal"] * 5 + [
            "included"
        ] * 2
