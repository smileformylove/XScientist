import json
from copy import deepcopy

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from xscientist.research_git import ResearchGitError
from xscientist.research_image_representation import (
    execute_representation,
    invent_representation,
    lock_representation,
)
from xscientist.research_semantic_svg import encode_semantic_svg, read_semantic_svg


def _program(points=((0, 0), (16, 0), (16, 16), (0, 16)), name="facet"):
    motif = dict(name=name, points=[dict(x=x, y=y) for x, y in points])
    layer = dict(motif=name, width=4, height=4, turn=0, dx=0, dy=0, priority=1)
    return dict(motifs=[motif], layers=[layer], focus=2)


def _fit(plan, source, draft, budget=1024, interest=None):
    return execute_representation(
        plan,
        source=source,
        draft=draft,
        interest=interest,
        byte_budget=budget,
        expected_representation_hash=plan["representation_hash"],
    )


def test_invention_repairs_grammar_and_rejects_renamed_prior():
    history = [_program()]
    failures = {"missed_diagonals": 7}
    renamed = _program([(16, 16), (16, 0), (0, 0), (0, 16)], "another")
    renamed["layers"][0].update(turn=1, priority=2)
    fresh = _program([(0, 0), (16, 0), (16, 16)])
    fresh["layers"].append(dict(fresh["layers"][0], turn=2, width=8))
    dispatches = []

    def respond(system, request, fmt):
        dispatches.append(digest([system, request, fmt]))
        assert request["prior"] == history and request["failures"] == failures
        assert request["round"] == 2 and fmt["json_schema"]["strict"]
        request["failures"].clear()
        fmt.clear()
        if request["attempt"] == 1:
            return '{"result": {}, "result": {}}'
        assert request["correction"]
        if request["attempt"] == 3:
            assert "new geometry" in request["correction"]
        program = fresh if request["attempt"] == 3 else renamed
        return json.dumps(
            dict(result=dict(hypothesis="Repair diagonals", program=program))
        )

    plan = invent_representation(
        brief="Fit details", failures=failures, prior=history, respond=respond
    )
    assert plan["program"] == fresh
    assert plan["dispatches"] == dispatches
    assert plan["failures_hash"] == digest({"missed_diagonals": 7})
    assert not plan["scientific_promotion_allowed"]
    assert plan["invention_hash"] == digest(
        {k: v for k, v in plan.items() if k != "invention_hash"}
    )
    np = pytest.importorskip("numpy")
    draft = np.zeros((4, 4, 3), dtype=np.uint8)
    out = _fit(plan, draft + 80, draft)
    assert out["count"] == 1 and out["estimated_gain"] > 0


def test_invention_exhaustion_and_preflight():
    def respond(system, request, fmt):
        return json.dumps(dict(result=dict(hypothesis=" ", program=_program())))

    with pytest.raises(ResearchGitError, match="exhausted"):
        invent_representation(
            brief="fit", failures={"miss": 2}, prior=[], respond=respond, attempts=1
        )
    with pytest.raises(ResearchGitError, match="diagnostics"):
        invent_representation(
            brief="fit", failures={"miss": float("inf")}, prior=[], respond=respond
        )


@pytest.mark.parametrize(
    "points",
    [
        [(0, 0), (16, 0), (17, 16)],
        [(0, 0), (16, 0), (0, True)],
        [(0, 0), (1, 0), (16, 16)],  # vertices collapse after scaling
        [(0, 0), (4, 0), (0, 4)],  # single pixel
        [(0, 0), (16, 0), (4, 0), (4, 16)],  # doubles back
        [(0, 0), (16, 16), (0, 16), (8, 0)],  # crossing with nonzero signed area
    ],
)
def test_invalid_polygons(points):
    with pytest.raises(ResearchGitError):
        lock_representation(_program(points))


@pytest.mark.parametrize(
    "changes",
    [
        dict(width=True),
        dict(height=3),
        dict(dx=4),
        dict(turn=4),
        dict(priority=float("nan")),
        dict(motif="unknown"),
        dict(color="red"),
        dict(command="print(1)"),
    ],
)
def test_strict_layer_fields(changes):
    p = _program()
    p["layers"][0].update(changes)
    with pytest.raises(ResearchGitError):
        lock_representation(p)


def test_reject_unused_or_duplicate_layers():
    p = _program()
    p["motifs"].extend(_program(name="tile")["motifs"])
    with pytest.raises(ResearchGitError, match="unused"):
        lock_representation(p)
    p["layers"].append(dict(p["layers"][0], motif="tile", turn=3))
    with pytest.raises(ResearchGitError, match="duplicate"):
        lock_representation(p)


def test_nonoverlap_gains_and_host_roundtrip():
    np = pytest.importorskip("numpy")
    p = _program()
    p["layers"].append(dict(p["layers"][0], width=8, priority=0.1))
    plan = lock_representation(p)
    draft = np.full((4, 8, 3), 16, dtype=np.uint8)
    source = draft.copy()
    source[:, :4] = [120, 18, 30]
    source[:, 4:] = [36, 19, 40]
    out = _fit(plan, source, draft)
    assert out == _fit(plan, source, draft)
    assert out["count"] == 2 and all(row["layer"] == 0 for row in out["selected"])
    assert out["estimated_gain"] == np.square(source.astype(float) - draft).sum()
    assert (
        out["bytes"]
        == len(out["paths"].encode())
        == sum(r["bytes"] for r in out["selected"])
    )
    assert out["report_hash"] == digest(
        {k: v for k, v in out.items() if k != "report_hash"}
    )
    assert not out["scientific_promotion_allowed"]
    assert "#78121e" in out["paths"] and "#241328" in out["paths"]
    assert out["paths"].startswith('<path id="r900000" fill="#78121e"')
    first, second = out["selected"]
    assert first["priority"] == first["gain"] / first["bytes"] > second["priority"]
    assert not _fit(plan, source, draft, first["bytes"] - 1)["paths"]
    assert _fit(plan, source, draft, first["bytes"])["selected"] == [first]
    assert _fit(plan, source, source)["count"] == 0
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="8" height="4" fill-rule="evenodd">'
        + out["paths"]
        + "</svg>"
    )
    obj = dict(label="brick", box=[0, 0, 4, 4], confidence=1)
    emitted = encode_semantic_svg(svg, [obj], byte_cap=512)
    assert read_semantic_svg(emitted)["objects"][0]["box"] == obj["box"]


def test_interest_changes_order_without_inflating_gains():
    np = pytest.importorskip("numpy")
    plan = lock_representation(_program())
    draft = np.zeros((4, 8, 3), dtype=np.uint8)
    source = draft + 120
    source[:, 4:] = 100
    interest = np.zeros((4, 8), dtype=bool)
    interest[:, 4:] = True
    with_interest = _fit(plan, source, draft, 64, interest)
    without = _fit(plan, source, draft, 64)
    assert "#646464" in with_interest["paths"] and "#787878" in without["paths"]
    assert with_interest["estimated_gain"] == 16 * 3 * 100**2
    assert without["estimated_gain"] == 16 * 3 * 120**2
    assert _fit(plan, source, draft, 0, interest)["count"] == 0


def test_pins_and_input_bounds():
    np = pytest.importorskip("numpy")
    draft = np.zeros((8, 8, 3), dtype=np.uint8)
    plan = lock_representation(_program())
    copy = deepcopy(plan)
    copy["program"]["focus"] += 1
    with pytest.raises(ResearchGitError, match="pin"):
        _fit(copy, draft, draft)
    with pytest.raises(ResearchGitError, match="pin"):
        execute_representation(
            plan,
            source=draft,
            draft=draft,
            byte_budget=64,
            expected_representation_hash=copy["geometry_hash"],
        )
    for bad in (draft[1:], draft.astype(float), draft[:, :, :2]):
        with pytest.raises(ResearchGitError):
            _fit(plan, bad, draft)
    for bad in (True, -1, 2**20 + 1):
        with pytest.raises(ResearchGitError):
            _fit(plan, draft, draft, bad)
    for bad in (draft, np.full((8, 8), float("nan")), np.full((8, 8), 2)):
        with pytest.raises(ResearchGitError):
            _fit(plan, draft, draft, interest=bad)
