"""Exercise scene layering with a single background paint spanning all objects."""

from copy import deepcopy
import io
import json

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from xscientist import research_scene_graph as graph
from xscientist.research_git import ResearchGitError
from xscientist.research_semantic_svg import encode_semantic_svg

np = pytest.importorskip("numpy")
PIN = digest("segmenter")
HEADER = '<svg xmlns="http://www.w3.org/2000/svg" width="24" height="16" fill-rule="evenodd">'
BG = '<path fill="#f00" d="M0 0H24V16H0Z"/>'
L = dict(label="red box", box=[0, 0, 17, 16], confidence=1)
R = dict(label="red box", box=[11, 4, 24, 16], confidence=1)
SVG = encode_semantic_svg(HEADER + BG + "</svg>", [L, R], byte_cap=4096)
A = "red_box-1"
B = "red_box-2"


class Render:
    renderer_hash = digest("stub")
    leak = False
    partial = False
    changed = False

    def __call__(self, svg):
        frame = np.zeros((16, 24, 4), np.uint8)
        frame[:] = [255, 0, 0, 255]
        _, _, paths, changes = graph._parse(svg)
        for name, color in changes.items():
            region = graph._footprint(paths[name], frame.shape[:2])
            frame[region] = [*bytes.fromhex(color[1:]), 255] if color else [0] * 4
            if self.leak:
                frame[0, 23] = 0
            if self.partial:
                frame[2, 3] = [255, 0, 0, 255]
        if self.changed and paths:
            frame[0, 0] = 0
        return frame


@pytest.fixture
def masks():
    a = np.zeros((16, 24), bool)
    a[1:12, 2:10] = True
    a[4:7, 3:8] = False
    a[12:15, 10:13] = True
    a[0, 0] = True
    b = np.zeros_like(a)
    b[5:15, 14:24] = True
    return {A: a, B: b}


def build(masks, render=None, svg=SVG, cap=4096):
    return graph.build_scene_graph(
        svg,
        masks,
        segmenter_hash=PIN,
        source_hash=digest("input"),
        render=render or Render(),
        byte_cap=cap,
    )


def lock(scene, name=A, color="#00ffff"):
    return graph.lock_scene_edit(
        scene, name, expected_scene_hash=scene["scene_hash"], color=color
    )


def apply(scene, op, masks, render=None):
    return graph.apply_scene_edit(
        scene,
        op,
        masks=masks,
        render=render or Render(),
        expected_edit_hash=op["edit_hash"],
    )


@pytest.mark.parametrize("name", [A, B])
@pytest.mark.parametrize("color", [None, "#0099aa"])
def test_two_objects_sharing_a_single_paint_are_independent(masks, name, color):
    scene = json.loads(json.dumps(build(masks)))
    code = scene["svg"]
    assert code.count(BG) == 1 and '<mask id="bg">' in code
    assert all(v["complete"] and v["reason"] == "exact" for v in scene["objects"])
    assert scene["background_pixels"] == 384 - sum(m.sum() for m in masks.values())
    op = lock(scene, name, color)
    edited = apply(scene, op, masks)
    assert edited["outside_pixels"] == 0
    assert edited["changed_pixels"] == edited["layer_pixels"] == masks[name].sum()
    assert edited["layer_coverage"] == edited["coverage"] == 1
    assert edited["scientific_promotion_allowed"] is False
    parsed = graph.read_scene_svg(edited["svg"])
    obj = parsed["objects"][0 if name == A else 1]
    assert obj["hidden"] is (color is None) and obj["color"] == color
    assert scene["svg"] == code and len(edited["svg"]) <= len(code)


def test_overlap_is_protected_and_depth_is_not_inferred(masks):
    masks[B][masks[A]] = True
    scene = build(masks)
    assert scene["objects"][0]["reason"] == "occluded"
    assert scene["objects"][1]["complete"] is False
    assert any(
        r["predicate"] == "ambiguous_overlap" and r["pixels"] == int(masks[A].sum())
        for r in scene["relations"]
    )
    with pytest.raises(ResearchGitError):
        lock(scene)
    assert apply(scene, lock(scene, B), masks)["changed_pixels"] == 100


def test_missing_mask_protects_its_whole_view(masks):
    del masks[B]
    scene = build(masks)
    a, b = scene["objects"]
    assert b["reason"] == "missing_mask" and not b["editable"]
    assert not a["complete"] and a["layer_pixels"] == masks[A].sum() - 6


def test_budget_shortfall_is_explicit(masks):
    scene = build(masks, cap=len(SVG))
    assert scene["svg"] == SVG
    assert all(v["reason"] == "byte_cap" for v in scene["objects"])
    with pytest.raises(ResearchGitError):
        lock(scene)
    with pytest.raises(ResearchGitError):
        build(masks, cap=len(SVG) - 1)
    cap = len(build(masks)["svg"]) - 1
    scene = build(masks, cap=cap)
    assert len(scene["svg"]) <= cap
    assert "simplified" in [o["reason"] for o in scene["objects"]]
    changed = apply(scene, lock(scene), masks)
    assert 0 < changed["coverage"] < 1 and changed["outside_pixels"] == 0


def test_contour_round_trip_and_coarse_cells_only_shrink():
    rng = np.random.default_rng(194)
    for h, w in [(1, 1), (1, 33), (17, 1), (37, 29)]:
        for threshold in [0, 0.1, 0.5]:
            mask = rng.random((h, w)) >= threshold
            mask[0, 0] = True
            for scale in [1, 2, 5, 20]:
                option = graph._contour(mask, scale, 65536)
                if option is None:
                    assert scale != 1
                    continue
                path, count = option
                region = graph._footprint(path, (h, w))
                assert count == int(region.sum()) and not np.any(region & ~mask)
                if scale == 1:
                    np.testing.assert_array_equal(region, mask)


@pytest.mark.parametrize(
    "invalid",
    [
        "M0 0Z",
        "M0 1H33V5H0Z",
        "M0 1H2V4H1Z",
        "M0 1h0v3H0Z",
        "M0 1h2h2v2H0Z",
        "M0 0H3V4H0Zx",
        "M0 1H3V6H0",
        "Z",
    ],
)
def test_unsafe_or_noncanonical_scene_rejected(masks, invalid):
    svg = build(masks)["svg"]
    bad = graph._SHAPE.sub(lambda m: m[0].replace(m[2], invalid), svg, count=1)
    with pytest.raises(ResearchGitError):
        graph.read_scene_svg(bad)
    with pytest.raises(ResearchGitError):
        graph.read_scene_svg(svg.replace('href="#art"', 'href="https://example.org"'))


def test_rejects_tampering_with_graph_mask_and_operation(masks):
    scene = build(masks)
    op = lock(scene)
    modified = deepcopy(scene)
    modified["objects"][0]["coverage"] = 0
    with pytest.raises(ResearchGitError):
        apply(modified, op, masks)
    with pytest.raises(ResearchGitError):
        apply(scene, dict(op, color="#ff0000"), masks)
    with pytest.raises(ResearchGitError):
        apply(scene, lock(scene, color="#ff0000"), masks)
    with pytest.raises(ResearchGitError):
        lock(scene, color="url(#x)")
    with pytest.raises(ResearchGitError):
        graph.apply_scene_edit(
            scene, op, masks=masks, render=Render(), expected_edit_hash=PIN
        )
    masks[A][2, 3] = False
    with pytest.raises(ResearchGitError):
        apply(scene, op, masks)


@pytest.mark.parametrize("flag", ["renderer_hash", "partial", "leak", "changed"])
def test_rejects_renderer_swap_nonlocal_or_partial_edit(masks, flag):
    scene = build(masks)
    host = Render()
    setattr(host, flag, digest("other") if flag == "renderer_hash" else True)
    if flag == "changed":
        with pytest.raises(ResearchGitError):
            build(masks, render=host)
    with pytest.raises(ResearchGitError):
        apply(scene, lock(scene), masks, host)


def test_real_rgba_renderer_preserves_holes_disconnected_instances_and_repair_clip(
    masks,
):
    resvg_py = pytest.importorskip("resvg_py")
    image = pytest.importorskip("PIL.Image")

    def render(s):
        return np.asarray(
            image.open(
                io.BytesIO(resvg_py.svg_to_bytes(svg_string=s, skip_system_fonts=True))
            ).convert("RGBA")
        )

    render.renderer_hash = digest("resvg")
    clips = '<defs><clipPath id="roi"><path d="M0 0H12V16H0Z"/></clipPath></defs>'
    body = (
        HEADER
        + clips
        + BG
        + '<g clip-path="url(#roi)">'
        + BG.replace("#f00", "#0f0")
        + "</g></svg>"
    )
    source = encode_semantic_svg(body, [L, R], byte_cap=4096)
    scene = build(masks, render=render, svg=source)
    np.testing.assert_array_equal(render(scene["svg"]), render(source))
    for name in masks:
        for color in (None, "#332211"):
            result = apply(scene, lock(scene, name, color), masks, render)
            out = render(result["svg"])
            np.testing.assert_array_equal(
                np.any(render(source) != out, axis=2), masks[name]
            )
            assert result["layer_coverage"] == 1
