"""Four independently pinned ARA routes with shared source-level scores."""

from copy import deepcopy

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from tests.test_research_asset_reuse import _repin, _task
from tests.test_research_workflow import _repo
from xscientist.research_asset_reuse import record_reuse_evidence, snapshot_asset_reuse
from xscientist.research_git import ResearchGitError
from xscientist.research_reuse_evolution import compare_reuse_evolution


def _panel(tmp_path, sign=1):
    repo = _repo(tmp_path)
    # Earlier neighbors sit just outside the added exact matches.
    cases = [
        *[(0.1, 2, 4)] * 5,
        *[(0.9, -1, -2)] * 5,
        *[(0, 2, -12)] * 5,
        *[(1, 3, 10)] * 5,
    ]
    examples = [
        dict(_task(i, x), scores=dict(control=0, old=sign * a, new=sign * b))
        for i, (x, a, b) in enumerate(cases)
    ]
    methods = ["control", "old", "new"]
    ids = {}
    for cell in ("initial", "history", "catalog", "both"):
        names = methods if cell in ("catalog", "both") else methods[:-1]
        rows = examples if cell in ("history", "both") else examples[:10]
        spec = dict(
            metric="score",
            direction="maximize" if sign == 1 else "minimize",
            baseline="control",
            feature_names=["feature"],
            programs={k: digest(k) for k in names},
            examples=[dict(r, scores={m: r["scores"][m] for m in names}) for r in rows],
        )
        ids[cell] = record_reuse_evidence(repo, spec)["evidence_id"]
    repo.commit(
        stage="experiment", subject="Freeze full and restricted evidence panels"
    )
    tasks = [_task(100), _task(101, 1)]
    snapshots = {
        cell: snapshot_asset_reuse(repo, evidence_ids=[eid], tasks=tasks)
        for cell, eid in ids.items()
    }
    scores = [
        dict(source_hash=t["source_hash"], method=m, score=sign * v)
        for t, values in zip(tasks, [(0, 2, 5), (0, 4, 9)])
        for m, v in zip(methods, values)
    ]
    return snapshots, scores, examples


@pytest.fixture(scope="module")
def panel(tmp_path_factory):
    return _panel(tmp_path_factory.mktemp("panel"))


def _pins(snapshots):
    return {k: s["protocol"]["protocol_hash"] for k, s in snapshots.items()}


def _compare(snapshots, scores, examples, pins=None):
    return compare_reuse_evolution(
        snapshots,
        scores,
        examples=examples,
        expected_hashes=_pins(snapshots) if pins is None else pins,
    )


def test_factorial_effects_use_one_paired_holdout_table(panel):
    result = _compare(*panel)
    snapshots, scores, examples = panel
    assert result == _compare(snapshots, scores[::-1], examples[::-1])
    assert result["added_methods"] == ["new"]
    assert result["earlier_learning_sources"] == 10
    assert result["later_learning_sources"] == 20
    assert result["mean_scores"] == dict(initial=1, history=3, catalog=2.5, both=5.5)
    assert result["total"]["macro_delta"] == 4.5
    assert result["total"]["changed_routes"] == 1
    assert result["history_only"]["macro_delta"] == 2
    assert result["catalog_only"]["macro_delta"] == 1.5
    assert result["history_on_new_catalog"]["macro_delta"] == 3
    assert result["catalog_on_new_history"]["macro_delta"] == 2.5
    interaction = result["interaction"]
    assert interaction["macro_delta"] == 1
    assert (
        interaction["sources"],
        interaction["wins"],
        interaction["ties"],
        interaction["losses"],
    ) == (2, 1, 0, 1)
    assert (interaction["loo_min"], interaction["loo_max"]) == (-3, 5)
    assert result["scientific_promotion_allowed"] is False
    assert result.pop("report_hash") == digest(result)


def test_cost_scores_reverse_all_effects_before_pairing(tmp_path, panel):
    benefit = _compare(*panel)
    cost = _compare(*_panel(tmp_path, sign=-1))
    assert cost["mean_scores"]["both"] == -5.5
    for k in (
        "total",
        "history_only",
        "catalog_only",
        "history_on_new_catalog",
        "catalog_on_new_history",
        "interaction",
    ):
        assert cost[k] == benefit[k]


def test_near_ties_and_mixed_precision_do_not_create_extra_votes(panel):
    snapshots, scores, examples = deepcopy(panel)
    for row in scores:
        row["score"] = 1.0e-13 if row["method"] == "new" else 0
    result = _compare(snapshots, scores, examples)
    assert result["interaction"]["ties"] == 2
    assert result["total"]["ties"] == 2


@pytest.mark.parametrize("cell", ["initial", "history", "catalog", "both"])
def test_rejects_even_repinned_revised_measurements(panel, cell):
    snapshots, scores, examples = deepcopy(panel)
    snapshots[cell]["examples_hash"] = digest("different raw data")
    _repin(snapshots[cell])
    with pytest.raises(ResearchGitError, match="projection"):
        _compare(snapshots, scores, examples)


def test_changed_old_evidence_cannot_hide_in_an_expanded_table(panel):
    snapshots, scores, examples = deepcopy(panel)
    examples[0]["scores"]["old"] += 1
    snapshots["both"]["examples_hash"] = digest(
        sorted(examples, key=lambda r: r["source_hash"])
    )
    _repin(snapshots["both"])
    with pytest.raises(ResearchGitError, match="initial projection"):
        _compare(snapshots, scores, examples)


@pytest.mark.parametrize(
    "field",
    [
        "version",
        "policy",
        "domain",
        "tasks",
        "features",
        "source",
        "catalog",
        "history",
    ],
)
def test_held_tasks_and_strict_nested_axes(panel, field):
    snapshots, scores, examples = deepcopy(panel)
    s = snapshots["catalog"]
    if field == "version":
        for k in ("catalog", "both"):
            snapshots[k]["settings"]["programs"]["old"] = digest("new implementation")
            _repin(snapshots[k])
    elif field == "policy":
        s["policy"]["min_gain"] = 1
    elif field == "domain":
        s["decisions"][digest(100)]["domain"] = "other"
    elif field == "tasks":
        s["tasks_hash"] = digest("altered features")
    elif field == "features":
        s["settings"]["feature_names"] = ["another"]
    elif field == "source":
        s["protocol"]["learning_sources"][0] = digest("other")
    elif field == "catalog":
        snapshots["catalog"] = snapshots["initial"]
        snapshots["both"] = snapshots["history"]
    elif field == "history":
        snapshots["history"] = snapshots["initial"]
        snapshots["both"] = snapshots["catalog"]
    _repin(s)
    with pytest.raises(ResearchGitError):
        _compare(snapshots, scores, examples)


def test_shape_pins_and_full_evidence_are_mandatory(panel):
    snapshots, scores, examples = panel
    pins = _pins(snapshots)
    for bad in ({}, dict(pins, extra=digest(1)), dict(pins, history=pins["catalog"])):
        with pytest.raises(ResearchGitError):
            _compare(snapshots, scores, examples, bad)
    with pytest.raises(ResearchGitError):
        _compare(dict(snapshots, extra=snapshots["both"]), scores, examples)
    for bad in (
        scores[:-1],
        scores[:-1] + scores[:1],
        [dict(r, score=True) for r in scores],
    ):
        with pytest.raises(ResearchGitError):
            _compare(snapshots, bad, examples)
    for bad in (
        examples[:-1],
        examples + examples[:1],
        [dict(r, scores={"old": 0}) for r in examples],
    ):
        with pytest.raises(ResearchGitError):
            _compare(snapshots, scores, bad)
