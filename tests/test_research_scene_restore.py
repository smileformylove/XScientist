"""Known occlusion, ambiguous ownership, integer movement and edit isolation."""

from copy import deepcopy
import io

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from xscientist.research_git import ResearchGitError
from xscientist.research_scene_graph import build_scene_graph
from xscientist.research_scene_restore import (
    resolve_scene_masks,
    prepare_scene_views,
    lock_scene_restore,
    apply_scene_restore,
    _estimate,
)
from xscientist.research_semantic_svg import encode_semantic_svg, read_semantic_svg

np = pytest.importorskip("numpy")
PIN = digest("segmenter")
HEADER = '<svg xmlns="http://www.w3.org/2000/svg" width="28" height="16" fill-rule="evenodd">'
BG = '<path fill="#000" d="M0 0H28V16H0Z"/><path fill="#0f0" d="M0 8H28V16H0Z"/>'
OBJECT = '<path fill="#f00" d="M3 4H11V12H3Z"/>'
BOX = dict(label="box", box=[3, 4, 11, 12], confidence=1)
OTHER = dict(label="marker", box=[14, 5, 17, 9], confidence=1)
SVG = encode_semantic_svg(HEADER + BG + OBJECT + "</svg>", [BOX, OTHER], byte_cap=2048)
A = "box-1"
B = "marker-2"


def raw():
    a = np.zeros((16, 28), bool)
    a[4:12, 3:11] = True
    b = np.zeros_like(a)
    b[5:9, 14:17] = True
    return a, b


def resolve(masks, matches=None):
    return resolve_scene_masks(
        SVG,
        masks,
        assignments={A: 0, B: 1} if matches is None else matches,
        segmenter_hash=PIN,
    )


def test_duplicate_discount_is_local_and_evidence_bound():
    a, b = raw()
    alias = a.copy()
    alias[5, 14] = True
    masks, protect, report = resolve([a, b, alias])
    assert report["aliases"] == {A: [2]}
    np.testing.assert_array_equal(masks[A], a)
    assert not masks[B][5, 14]
    np.testing.assert_array_equal(protect, a | b)
    assert report["report_hash"] == digest(
        {k: v for k, v in report.items() if k != "report_hash"}
    )
    alias[4, 3] = False
    assert resolve([a, b, alias])[-1]["report_hash"] != report["report_hash"]


def test_two_named_detections_are_never_merged_even_with_near_duplicate_evidence():
    a, b = raw()
    a[5, 14] = True
    masks, _, report = resolve([a, a.copy(), a.copy()])
    assert not masks and not report["aliases"]


def test_normal_overlap_stays_protected():
    a, b = raw()
    third = a.copy()
    third[:, 3:9] = False
    masks, _, report = resolve([a, b, third])
    np.testing.assert_array_equal(masks[A], a & ~third)
    assert not report["aliases"]


@pytest.mark.parametrize(
    "matches", [{A: 0, B: 0}, {B: 0}, {A: True}, {A: 2}, {"fake": 1}, None]
)
def test_bad_evidence(matches):
    a, b = raw()
    if matches is None:
        b = b.astype(np.uint8)
    with pytest.raises(ResearchGitError):
        resolve([a, b], matches)


def test_budget_enforces_flat_then_detailed_fit():
    a, _ = raw()
    rgba = np.zeros((16, 28, 4), np.uint8)
    rgba[8:, :, 1] = 255
    sampling = np.zeros_like(a)
    sampling[:, 2] = True
    code, values, _, strips = _estimate(rgba, a, sampling, 2048)
    np.testing.assert_array_equal(values, rgba[a, :3])
    assert strips == 2
    _, _, _, strips = _estimate(rgba, a, sampling, len(code) - 1)
    assert strips == 1
    with pytest.raises(ResearchGitError):
        _estimate(rgba, a, sampling, 10)


@pytest.fixture
def host():
    resvg = pytest.importorskip("resvg_py")
    image = pytest.importorskip("PIL.Image")

    def render(svg):
        png = resvg.svg_to_bytes(svg_string=svg, skip_system_fonts=True)
        return np.array(image.open(io.BytesIO(png)).convert("RGBA"))

    render.renderer_hash = digest("fixture")
    return render


def setup(host):
    masks, protect, proof = resolve(list(raw()))
    scene = build_scene_graph(
        SVG, masks, segmenter_hash=proof["report_hash"], render=host, byte_cap=4096
    )
    return scene, masks, protect


def lock(scene, protect, offset=None):
    return lock_scene_restore(
        scene,
        A,
        offset=offset,
        protected=protect,
        expected_scene_hash=scene["scene_hash"],
    )


def restore(scene, masks, protect, op, host):
    return apply_scene_restore(
        scene,
        op,
        masks=masks,
        render=host,
        protected=protect,
        expected_edit_hash=op["edit_hash"],
    )


@pytest.mark.parametrize("offset", [None, [2, 0], [-3, -3], [16, 1]])
def test_known_underlay_and_full_object_move(host, offset):
    scene, masks, protect = setup(host)
    op = lock(scene, protect, offset)
    out = restore(scene, masks, protect, op, host)
    got = host(out["svg"])
    expected = host(HEADER + BG + "</svg>")
    if offset:
        x, y = offset
        expected[4 + y : 12 + y, 3 + x : 11 + x] = [255, 0, 0, 255]
        assert f'viewBox="{3+x} {4+y} 8 8"' in out["svg"]
    else:
        assert 'id="box-1"' not in out["svg"]
        assert out["restored_pixels"] == 64
    assert 'id="marker-2"' in out["svg"]
    assert len(out["svg"]) <= scene["byte_cap"] and "<image" not in out["svg"]
    assert out["appearance"] == "estimated" and not out["scientific_promotion_allowed"]
    assert out["outside_pixels"] == 0 and out["moved_pixels"] == (64 if offset else 0)
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize(
    "offset", [[0, 0], [1], [0.5, 2], [True, 0], [50, 0], [0, -16], "move"]
)
def test_refuse_bad_offsets(host, offset):
    scene, _, protect = setup(host)
    with pytest.raises(ResearchGitError):
        lock(scene, protect, offset)


@pytest.mark.parametrize("offset", [[5, 0], [-4, 0], [18, 0], [0, -5]])
def test_crossing_another_instance_or_view_boundary_fails(host, offset):
    scene, masks, protect = setup(host)
    with pytest.raises(ResearchGitError):
        restore(scene, masks, protect, lock(scene, protect, offset), host)


@pytest.mark.parametrize(
    "case",
    [
        "source",
        "extra",
        "mask",
        "op",
        "pin",
        "renderer",
        "leak",
        "unfilled",
        "moved",
        "unknown",
    ],
)
def test_evidence_replay_and_render_checks(host, case):
    scene, masks, protect = setup(host)
    if case == "unknown":
        protect[:] = True
    op = lock(scene, protect, [16, 0])

    def draw(svg):
        frame = host(svg)
        if 'id="gap"' in svg:
            if case == "leak":
                frame[0, 0] = 0
            if case == "unfilled":
                frame[5, 4] = 0
            if case == "moved":
                frame[5, 20] = 0
        return frame

    draw.renderer_hash = digest("wrong") if case == "renderer" else host.renderer_hash
    if case == "source":
        scene = deepcopy(scene)
        scene["byte_cap"] += 1
    if case == "extra":
        protect[0, 0] = True
    if case == "mask":
        masks[A][5, 4] = False
    if case == "op":
        op["offset"][0] = 15
    if case == "pin":
        op["edit_hash"] = PIN
    with pytest.raises(ResearchGitError):
        restore(scene, masks, protect, op, draw)


def prepare(**options):
    data = dict(
        svg=encode_semantic_svg(HEADER + BG + OBJECT + "</svg>", [BOX], byte_cap=2048),
        masks=list(raw()),
        predictions=[BOX, OTHER],
        confirmations=[BOX, OTHER],
        assignments={A: 0},
        segmenter_hash=PIN,
        detector_hash=digest("renderer"),
    )
    return prepare_scene_views(**dict(data, **options))


def test_preserve_ids_expand_existing_and_require_second_view_witness(host):
    a, b = raw()
    a[3, 4] = True
    svg, receipt = prepare(masks=[a, b])
    views = read_semantic_svg(svg)["objects"]
    assert [v["view_id"] for v in views] == [A, B]
    assert views[0]["box"] == [3, 3, 11, 12]
    assert receipt["added"] == {B: 1}
    assert receipt["assignments"] == {A: 0, B: 1}
    assert receipt["expanded"] == [A]
    assert receipt["report_hash"] == digest(
        {k: v for k, v in receipt.items() if k != "report_hash"}
    )
    np.testing.assert_array_equal(host(svg), host(SVG))
    _, pins = prepare(masks=[a, b], predictions=[dict(BOX, confidence=0.7), OTHER])
    assert pins["report_hash"] != receipt["report_hash"]


@pytest.mark.parametrize(
    "confirmations",
    [
        [],
        [BOX],
        [BOX, dict(OTHER, label="different")],
        [dict(OTHER, confidence=0.39)],
        [dict(OTHER, box=[0, 0, 1, 1])],
    ],
)
def test_never_extend_unconfirmed_instance(confirmations):
    svg, record = prepare(confirmations=confirmations)
    assert len(read_semantic_svg(svg)["objects"]) == 1
    assert not record["added"]


def test_supplement_honors_whole_file_limit_and_duplicate_suppression():
    svg, report = prepare(byte_cap=len(SVG) - 1)
    assert not report["added"]
    assert len(svg) < len(SVG)
    a, b = raw()
    obj = dict(BOX, label="marker")
    assert (
        prepare(masks=[a, a], predictions=[BOX, obj], confirmations=[obj])[-1]["added"]
        == {}
    )
    assert prepare(masks=[a, b, b], predictions=[BOX, OTHER, OTHER])[-1]["added"] == {
        B: 1
    }


@pytest.mark.parametrize(
    "fields",
    [
        dict(detector_hash="bogus"),
        dict(byte_cap=10),
        dict(predictions=[BOX]),
        dict(predictions=[dict(BOX, label="mismatch"), OTHER]),
        dict(confirmations=[dict(OTHER, label="<unknown>")]),
        dict(confirmations=[dict(OTHER, box=[0, 0, 32, 9])]),
        dict(masks=None),
    ],
)
def test_invalid_view_supplement(fields):
    with pytest.raises(ResearchGitError):
        prepare(**fields)
