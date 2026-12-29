"""Multi-model visual acceptance under a frozen size and quality comparison."""

import json

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from tests.test_research_local_repair import _fixture
from xscientist.research_git import ResearchGitError
from xscientist.research_visual_consensus import (
    consensus_objects,
    evaluate_visual_consensus,
    lock_visual_consensus,
)

Image = pytest.importorskip("PIL.Image")


def _row(box=(2, 1, 8, 7), label="cat", confidence=0.75):
    return dict(box=list(box), label=label, confidence=confidence)


def _model(name, rows=None):
    def detect(image):
        key = image.getpixel((0, 0))[0]
        return rows(key) if callable(rows) else rows or []

    detect.detector_hash = digest(name)
    return detect


def _plan(args, detectors, **options):
    pins = args["expected_hashes"]
    return lock_visual_consensus(
        source_hash=pins["source"],
        baseline_hash=pins["baseline"],
        detectors=detectors,
        **options,
    )


def _run(args, detectors, *, plan=None, pin=None, candidate_bytes=None, **options):
    plan = plan or _plan(args, detectors, **options)
    r = evaluate_visual_consensus(
        plan,
        args["images"],
        detectors=detectors,
        expected_protocol_hash=pin or plan["protocol_hash"],
        candidate_hash=args["expected_hashes"]["candidate"],
        candidate_bytes=candidate_bytes,
    )
    assert r["selected_hash"] == args["expected_hashes"][r["selected"]]
    assert not r["scientific_promotion_allowed"]
    assert r["report_hash"] == digest(
        {k: v for k, v in r.items() if k != "report_hash"}
    )
    assert args["images"]["source"] not in json.dumps(r)
    return r


def _objects(args, detectors, **options):
    return consensus_objects(
        args["images"]["source"],
        expected_hash=args["expected_hashes"]["source"],
        detectors=detectors,
        **options,
    )


def test_strict_common_source_and_render_objects(tmp_path):
    args = _fixture(tmp_path, candidate=202)
    a = _model("a", [_row(), _row(label="dog")])
    b = _model("b", [_row([1.8, 1.4, 7.8, 7.2], confidence=0.8)])
    r = _run(args, [a, b], require_anchors=True)
    assert not r["reasons"] and r["selected"] == "candidate"
    expected = [_row([1, 1, 8, 8])]
    assert r["objects"] == dict.fromkeys(["source", "candidate", "baseline"], expected)
    assert _objects(args, [b, a]) == expected
    assert [m["semantics"]["baseline_matches"] for m in r["models"]] == [2, 1]
    assert r == _run(args, [a, b], require_anchors=True)


def test_one_detector_can_veto_even_without_shared_objects(tmp_path):
    args = _fixture(tmp_path, candidate=205)
    models = [_model("a"), _model("b"), args["detector"]]
    r = _run(args, models, baseline_bytes=2000, candidate_bytes=100, db_per_kib=2)
    assert r["net_gain_db"] > r["gain_db"] > 0 and not r["pixel_only"]
    assert not r["objects"]["source"]
    assert r["selected"] == "baseline" and r["reasons"] == ["lost_match"]
    assert [len(m["lost"]) for m in r["models"]] == [0, 0, 1]


def test_cross_detector_disagreement_despite_own_anchor_matches(tmp_path):
    # Both candidate boxes still match the source, but not each other.
    args = _fixture(tmp_path, candidate=202)
    a = _model("a", lambda k: [_row([0, 1, 6, 7])] if k == 202 else [_row()])
    b = _model("b", lambda k: [_row([4, 1, 10, 7])] if k == 202 else [_row()])
    r = _run(args, [a, b])
    assert all(m["selected"] == "candidate" for m in r["models"])
    assert r["objects"]["baseline"] == r["lost_consensus"] == [_row()]
    assert r["objects"]["candidate"] == []
    assert r["reasons"] == ["lost_consensus"]


def test_render_cannot_invent_source_metadata(tmp_path):
    args = _fixture(tmp_path, candidate=202)
    models = [_model(i, lambda k: [] if k == 210 else [_row()]) for i in range(2)]
    r = _run(args, models)
    assert r["pixel_only"] and r["selected"] == "candidate"
    assert not any(r["objects"].values())
    assert _run(args, models, require_anchors=True)["reasons"] == ["missing_consensus"]


@pytest.mark.parametrize("policy", ["chain", "ambiguous", "reverse", "weak", "class"])
def test_ambiguous_or_non_transitive_objects_are_omitted(tmp_path, policy):
    args = _fixture(tmp_path)
    center = _model("center", [_row()])
    left = _row([0, 1, 6, 7])
    right = _row([4, 1, 10, 7])
    others = {
        "chain": [_model("l", [left]), _model("r", [right])],
        "ambiguous": [_model("both", [left, right])],
        "reverse": [_model("both", [_row(), _row()])],
        "weak": [_model("weak", [_row(confidence=0.49)])],
        "class": [_model("dog", [_row(label="dog")])],
    }[policy]
    assert _objects(args, [center, *others]) == []
    assert _objects(args, [*others, center]) == []
    assert _run(args, [center, *others])["objects"]["source"] == []


def test_overflow_never_authorizes_pixel_only_promotion(tmp_path):
    args = _fixture(tmp_path, candidate=202)
    models = [_model("a", [_row()] * 33), _model("b")]
    r = _run(args, models)
    assert not r["pixel_only"] and r["reasons"] == ["too_many_anchors"]
    assert not _objects(args, models)


def test_cost_can_break_a_quality_tie_but_cannot_buy_unbounded_loss(tmp_path):
    args = _fixture(tmp_path, candidate=200)
    models = [_model(0), _model(1)]
    opts = dict(baseline_bytes=2048, candidate_bytes=1024, db_per_kib=2)
    assert _run(args, models)["selected"] == "baseline"
    r = _run(args, models, **opts)
    assert r["selected"] == "candidate" and r["net_gain_db"] == 2
    assert _run(args, models, **opts, min_gain_db=2)["selected"] == "baseline"
    worse = _fixture(tmp_path, candidate=199)
    r = _run(worse, models, **opts)
    assert r["gain_db"] < 0 < r["net_gain_db"]
    assert r["reasons"] == ["excessive_loss"]
    assert _run(worse, models, **opts, max_loss_db=1)["selected"] == "candidate"
    better = _fixture(tmp_path, candidate=202)
    r = _run(better, models, **dict(opts, candidate_bytes=4096))
    assert r["gain_db"] > 0 > r["net_gain_db"] and r["selected"] == "baseline"


def test_code_savings_cannot_reward_source_copy(tmp_path):
    args = _fixture(tmp_path)
    args["images"]["candidate"] = args["images"]["source"]
    args["expected_hashes"]["candidate"] = args["expected_hashes"]["source"]
    r = _run(
        args,
        [_model(0), _model(1)],
        baseline_bytes=2048,
        candidate_bytes=64,
        db_per_kib=1,
    )
    assert r["reasons"] == ["source_copy"] and r["net_gain_db"] is None


@pytest.mark.parametrize(
    "options",
    [
        dict(db_per_kib=1),
        dict(db_per_kib=float("nan")),
        dict(min_iou=False),
        dict(baseline_bytes=True),
        dict(candidate_bytes=42),
        dict(baseline_bytes=42),
        dict(baseline_bytes=42, candidate_bytes=0),
        dict(baseline_bytes=10, candidate_bytes=1.0),
        dict(max_loss_db=-0.1),
        dict(require_anchors=1),
    ],
)
def test_invalid_budgets_and_policies(tmp_path, options):
    with pytest.raises(ResearchGitError):
        _run(_fixture(tmp_path), [_model(0), _model(1)], **options)


def test_pins_bind_all_models_and_images(tmp_path):
    args = _fixture(tmp_path, candidate=202)
    a, b = _model("a"), _model("b")
    plan = _plan(args, [a, b])
    for invalid in ([], [a], [a, _model("a")], [b, a], [a, _model("c")]):
        with pytest.raises(ResearchGitError):
            _run(args, invalid, plan=plan)
    with pytest.raises(ResearchGitError):
        _run(args, [a, b], pin=digest("invalid"))
    with pytest.raises(ResearchGitError):
        _objects(args, [a, b], min_confidence=0)
    # Python equality alone considers False equal to a 0.0 margin.
    plan["models"][0]["spec"]["min_gain_db"] = False
    with pytest.raises(ResearchGitError):
        _run(args, [a, b], plan=plan)
    plan["models"][0]["spec"]["min_gain_db"] = 0.0
    plan["models"][0]["spec"]["min_iou"] = 0.8
    with pytest.raises(ResearchGitError):
        _run(args, [a, b], plan=plan)
    args["expected_hashes"]["candidate"] = digest("invalid")
    with pytest.raises(ResearchGitError):
        _run(args, [a, b])


@pytest.mark.parametrize("single_image", [False, True])
@pytest.mark.parametrize("mutation", ["earlier_detector", "image"])
def test_callbacks_cannot_invalidate_measurements(tmp_path, mutation, single_image):
    args = _fixture(tmp_path, candidate=202)
    a = _model("a")

    def mutate(_):
        if mutation == "earlier_detector":
            a.detector_hash = digest("changed")
        else:
            Image.new("RGB", (10, 8)).save(args["images"]["source"])
        return []

    with pytest.raises(ResearchGitError):
        (_objects if single_image else _run)(args, [a, _model("b", mutate)])
