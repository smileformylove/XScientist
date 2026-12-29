"""Object ownership, pinned edits and rerendering without a renderer dependency."""

import re

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from xscientist.research_git import ResearchGitError
from xscientist.research_object_edit import (
    apply_object_edit,
    build_object_scene,
    lock_object_edit,
    read_object_svg,
)
from xscientist.research_semantic_svg import encode_semantic_svg

np = pytest.importorskip("numpy")

HEAD = '<svg xmlns="http://www.w3.org/2000/svg" width="20" height="12" fill-rule="evenodd">'
BG = '<path fill="#fff" d="M0 0H20V12H0Z"/>'
RED = '<path fill="#f00" d="M1 1H5V4H1Z"/>'
RED2 = '<path fill="#f00" d="M2 6H8V9H2Z"/>'
OVERLAP = '<path fill="#0f0" d="M10 6H11V7H10Z"/>'
BLUE = '<path fill="#00f" d="M13 2H18V6H13Z"/>'
A = dict(label="cat", box=[1, 1, 12, 10], confidence=1)
B = dict(label="cat", box=[9, 2, 19, 9], confidence=1)
SOURCE = digest("source")
MODEL = digest("model")


def drawing(paths):
    return encode_semantic_svg(HEAD + paths + "</svg>", [A, B], byte_cap=1024)


SVG = drawing(BG + RED + RED2 + OVERLAP + BLUE)


class Render:
    """Small host for opaque integer rectangles and one rectangular clip."""

    renderer_hash = digest("renderer")

    def __init__(self):
        self.calls = 0
        self.leak = False

    def __call__(self, svg):
        self.calls += 1
        buf = np.zeros((12, 20, 3), np.uint8)
        for match in re.finditer(
            r'<path fill="([^"]+)" d="M(\d+) (\d+)H(\d+)V(\d+)H\d+Z"/>', svg
        ):
            color = match[1]
            if color == "none":
                continue
            x, y, r, b = map(int, match.groups()[1:])
            if "<g clip-path=" in svg[: match.start()]:
                r = min(r, 3)
            if len(color) == 4:
                color = "#" + "".join(2 * c for c in color[1:])
            buf[y:b, x:r] = list(bytes.fromhex(color[1:]))
        if self.leak and 'fill="#0ff"' in svg:
            buf[2, 14] = 0
        return buf


@pytest.fixture
def masks():
    a = np.zeros((12, 20), bool)
    b = a.copy()
    a[1:10, 1:12] = True
    b[2:9, 9:19] = True
    return {"cat-1": a, "cat-2": b}


def scene(masks, svg=SVG, render=None, cap=1024):
    return build_object_scene(
        svg,
        masks,
        segmenter_hash=MODEL,
        source_hash=SOURCE,
        render=render or Render(),
        byte_cap=cap,
    )


def lock(s, view="cat-1", color="#00ffff"):
    return lock_object_edit(s, view, expected_scene_hash=s["scene_hash"], color=color)


def apply(s, masks, *, op=None, render=None, pin=None):
    op = op or lock(s)
    return apply_object_edit(
        s,
        op,
        masks=masks,
        render=render or Render(),
        expected_edit_hash=pin or op["edit_hash"],
    )


@pytest.mark.parametrize("color", ["#00ffff", "#321abc", None])
def test_recover_and_independently_edit_all_verified_primitives(masks, color):
    host = Render()
    s = scene(masks, render=host)
    assert host.calls == 3
    info = read_object_svg(s["svg"])
    assert info["objects"] == s["objects"]
    assert [v["paths"] for v in info["objects"]] == [[1, 2], [4]]
    before = host(s["svg"])
    out = apply(s, masks, op=lock(s, color=color))
    assert out["changed_pixels"] == 30
    assert out["outside_pixels"] == 0
    assert out["exclusive_pixels"] == 99 - 21
    assert not out["scientific_promotion_allowed"]
    assert read_object_svg(out["svg"])["objects"][0]["hidden"] is (color is None)
    assert BG in out["svg"] and BLUE in out["svg"] and OVERLAP in out["svg"]
    after = host(out["svg"])
    np.testing.assert_array_equal(after[masks["cat-2"]], before[masks["cat-2"]])
    assert apply(s, masks, op=lock(s, "cat-2"))["changed_pixels"] == 20
    assert scene(masks) == s


def test_only_witnessed_paint_including_clipped_layer(masks):
    clip = '<defs><clipPath id="roi"><path d="M0 0H3V12H0Z"/></clipPath></defs>'
    svg = drawing(
        clip + BG + RED + RED + '<g clip-path="url(#roi)">' + RED2 + BLUE + "</g>"
    )
    s = scene(masks, svg)
    assert [v["paths"] for v in s["objects"]] == [[2, 3], []]
    out = apply(s, masks)
    assert out["changed_pixels"] == 15 and clip in out["svg"]


def test_protect_mask_extension_and_interior_holes(masks):
    masks["cat-1"][3, 14] = True
    masks["cat-1"][2, 3] = False
    s = scene(masks)
    assert [v["paths"] for v in s["objects"]] == [[2], []]


def test_missing_mask_is_never_evidence_and_protects_whole_view(masks):
    s = scene({"cat-1": masks["cat-1"]})
    assert [v["paths"] for v in s["objects"]] == [[1, 2], []]
    with pytest.raises(ResearchGitError):
        lock(s, "cat-2")
    with pytest.raises(ResearchGitError):
        lock(scene({}))


def test_metadata_and_complete_edit_fit_budget(masks):
    masks = {"cat-1": masks["cat-1"]}
    s = scene(masks, cap=len(SVG) + len(' data-paths="2"'))
    assert len(s["svg"]) == s["byte_cap"]
    assert [v["paths"] for v in s["objects"]] == [[2], []]
    assert apply(s, masks)["changed_pixels"] == 18
    with pytest.raises(ResearchGitError):
        apply(s, masks, op=lock(s, color="#010203"))
    assert scene(masks, cap=len(SVG))["svg"] == SVG


@pytest.mark.parametrize("value", ["1 1", "2 1", "1 4", "01", "999", "-1", "1  2", ""])
def test_reject_ambiguous_indices(masks, value):
    s = scene(masks)["svg"].replace('data-paths="1 2"', f'data-paths="{value}"')
    with pytest.raises(ResearchGitError):
        read_object_svg(s)


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros((12, 20), bool),
        np.ones((12, 20), np.uint8),
        np.ones((12, 19), bool),
        None,
    ],
)
def test_reject_bad_mask(bad):
    with pytest.raises(ResearchGitError):
        scene({"cat-1": bad})


def test_refuse_noop_leak_and_forged_evidence(masks):
    host = Render()
    s = scene(masks, render=host)
    with pytest.raises(ResearchGitError):
        apply(s, masks, op=lock(s, color="#ff0000"))
    host.leak = True
    with pytest.raises(ResearchGitError):
        apply(s, masks, render=host)
    host.renderer_hash = digest("changed")
    with pytest.raises(ResearchGitError):
        apply(s, masks, render=host)
    masks["cat-2"][5, 14] = False
    with pytest.raises(ResearchGitError):
        apply(s, masks)


def test_scene_operation_and_source_are_pinned(masks):
    s = scene(masks)
    with pytest.raises(ResearchGitError):
        apply(s, masks, pin=digest("wrong"))
    with pytest.raises(ResearchGitError):
        apply(s, masks, op=dict(lock(s), view_id="cat-2"))
    with pytest.raises(ResearchGitError):
        lock(dict(s, source_hash=digest("different")))
    with pytest.raises(ResearchGitError):
        lock(dict(s, svg=s["svg"].replace(RED, BLUE)))
    with pytest.raises(ResearchGitError):
        lock(s, color="url(#x)")


def test_detect_callback_mutation(masks):
    s = scene(masks)
    op = lock(s)

    def mutate(svg):
        op["view_id"] = "cat-2"
        return Render()(svg)

    mutate.renderer_hash = Render.renderer_hash
    with pytest.raises(ResearchGitError):
        apply(s, masks, op=op, render=mutate)
