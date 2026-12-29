"""Editable ring geometry, family-wide fallback and renderer checks."""

from itertools import product
import re

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from xscientist import research_object_compaction as compaction
from xscientist.research_git import ResearchGitError
from xscientist.research_object_compaction import compact_object_variants
from xscientist.research_object_edit import read_object_svg
from xscientist.research_svg_compaction import _points, _shortest

HEADER = '<svg xmlns="http://www.w3.org/2000/svg" width="20" height="12" fill-rule="evenodd">'
CLIP = '<defs><clipPath id="roi"><path d="M0 0H17V12H0Z"/></clipPath></defs>'
VIEWS = (
    "<title>cat, dog</title>"
    '<view id="cat-1" viewBox="1 1 7 9" data-paths="1 2"/>'
    '<view id="dog-2" viewBox="10 1 9 8" data-paths="3"/>'
)
BASE = (
    HEADER
    + VIEWS
    + CLIP
    + '<path fill="#fff" d="M0 0H20V12H0Z"/>'
    + '<path fill="#f00" d="M7 5 1 5 1 1 7 1 7 5ZM5 4 3 4 3 2 5 2Z"/>'
    + '<path fill="#fed" d="M1 6 8 6 8 10 1 10Z"/>'
    + '<g clip-path="url(#roi)"><path fill="#00f" d="M19 9 10 9 10 1 19 1Z"/></g></svg>'
)
RECOLOR = BASE.replace("#f00", "#123456").replace("#fed", "#123456")
HIDDEN = BASE.replace("#00f", "none")
FAMILY = [BASE, RECOLOR, HIDDEN]


class Render:
    """Render the axis-aligned fixture on a shared RGB buffer."""

    renderer_hash = digest("rectangle renderer")

    def __init__(self, corrupt=None):
        self.np = pytest.importorskip("numpy")
        self.buf = self.np.empty((12, 20, 3), dtype=self.np.uint8)
        self.corrupt = corrupt
        self.calls = []

    def __call__(self, svg):
        self.calls.append(svg)
        self.buf.fill(0)
        for m in re.finditer(r'<path fill="#([0-9a-f]+)" d="([^"]+)"/>', svg):
            mask = self.np.zeros((12, 20), dtype=bool)
            for ring in m[2][:-1].split("Z"):
                points = _points(ring)
                xs, ys = points[::2], points[1::2]
                mask[min(ys) : max(ys), min(xs) : max(xs)] ^= True
            if "<g " in svg[: m.start()]:
                mask[:, 17:] = False
            color = m[1] if len(m[1]) == 6 else "".join(c + c for c in m[1])
            self.buf[mask] = list(bytes.fromhex(color))
        if len(self.calls) == self.corrupt:
            self.buf[1, 1, 2] ^= 1
        return self.buf


def test_entire_family_preserves_geometry_order_ownership_and_edits():
    render = Render()
    report = compact_object_variants(FAMILY, render=render)
    assert report["status"] == "compacted"
    assert report["original_pixel_hashes"] == report["candidate_pixel_hashes"]
    assert len(set(report["original_pixel_hashes"])) == 3
    assert report["mismatch_indices"] == []
    assert report["renderer_hash"] == render.renderer_hash
    assert report["report_hash"] == digest(
        {k: v for k, v in report.items() if k != "report_hash"}
    )
    assert not report["scientific_promotion_allowed"]
    assert render.calls[::2] == FAMILY
    assert render.calls[1::2] == report["svgs"]
    assert report == compact_object_variants(FAMILY, render=Render())
    assert len(set(report["saved_bytes"])) == 1 and report["saved_bytes"][0] > 0
    for i, (before, after) in enumerate(zip(FAMILY, report["svgs"])):
        assert after.startswith(HEADER + VIEWS + CLIP)
        assert read_object_svg(after) == dict(read_object_svg(before), bytes=len(after))
        assert report["before_bytes"][i] == len(before)
        assert report["after_bytes"][i] == len(after)
        assert report["saved_bytes"][i] == len(before) - len(after)
    base, red, hide = report["svgs"]
    assert red == base.replace("#f00", "#123456").replace("#fed", "#123456")
    assert hide == base.replace("#00f", "none")
    again = compact_object_variants(report["svgs"], render=Render())
    assert again["status"] == "unchanged" and again["svgs"] == report["svgs"]


@pytest.mark.parametrize("i", range(3))
def test_single_changed_pixel_rolls_back_every_version(i):
    report = compact_object_variants(FAMILY, render=Render(corrupt=2 * i + 2))
    assert report["status"] == "pixel_mismatch"
    assert report["mismatch_indices"] == [i]
    assert report["candidate_bytes"][i] < report["before_bytes"][i]
    assert report["after_bytes"] == report["before_bytes"]
    assert report["svgs"] == FAMILY and report["saved_bytes"] == [0, 0, 0]


def test_minimal_cyclic_cost_and_winding_against_all_start_positions():
    def plain(vertices):
        return "M" + " ".join(f"{x} {y}" for x, y in vertices)

    for ring in product([(0, 0), (17, -1), (17, 0), (1, 0), (-1, -1)], repeat=4):
        text = plain(ring)
        while len(ring) > 1 and ring[-1] == ring[0]:
            ring = ring[:-1]
        rotations = [plain(ring[i:] + ring[:i]) for i in range(len(ring))]
        output = compaction._ring(text)
        assert len(output) == min(len(_shortest(r)) for r in rotations)
        assert _points(output) in [_points(r) for r in rotations]
        assert compaction._ring(output) == output


def test_saves_bytes_even_after_fixed_origin_compaction():
    ring = _shortest("M150 150 151 151 1 1 3 3")
    assert len(compaction._ring(ring)) < len(ring)
    long_ring = "M1 1" + " 2 2 1 1" * 1100
    assert len(_points(compaction._ring(long_ring))) == 4400


@pytest.mark.parametrize(
    "variant",
    [
        BASE,
        BASE.replace("#fff", "#012"),
        BASE.replace("#fed", "#abc"),
        RECOLOR.replace("1 6 8 6", "1 6 7 6"),
        RECOLOR.replace("H17", "H18"),
        RECOLOR.replace("cat", "fox"),
        RECOLOR.replace(' data-paths="1 2"', ""),
        RECOLOR.replace("#00f", "none"),
        RECOLOR.replace("#123456", "#112233"),
        RECOLOR.replace("M1 6 8 6 8 10 1 10Z", "M1 6H8V10H1Z"),
    ],
)
def test_only_direct_whole_object_variants_are_allowed(variant):
    render = Render()
    with pytest.raises(ResearchGitError):
        compact_object_variants([BASE, variant], render=render)
    assert not render.calls


def test_incorrect_vertices_rejected_even_before_render(monkeypatch):
    monkeypatch.setattr(compaction, "_shortest", lambda _: "M0 0")
    render = Render()
    with pytest.raises(ResearchGitError, match="vertices"):
        compact_object_variants(FAMILY, render=render)
    assert not render.calls


@pytest.mark.parametrize(
    "family",
    [
        [],
        [BASE] * 66,
        [HIDDEN],
        [BASE.replace("H20V12", "H20V")],
        [
            BASE.replace('width="20"', 'width="99999"').replace(
                'height="12"', 'height="99999"'
            )
        ],
    ],
)
def test_bounded_visible_supported_input(family):
    render = Render()
    with pytest.raises(ResearchGitError):
        compact_object_variants(family, render=render)
    assert not render.calls


def test_require_stable_renderer_native_rgb_and_family():
    np = pytest.importorskip("numpy")
    family = FAMILY.copy()

    def render(_):
        return np.zeros((12, 20, 2), dtype=np.uint8)

    with pytest.raises(ResearchGitError, match="identified"):
        compact_object_variants(family, render=render)
    render.renderer_hash = Render.renderer_hash
    with pytest.raises(ResearchGitError, match="RGB8"):
        compact_object_variants(family, render=render)

    def mutate(svg):
        family.pop()
        return Render()(svg)

    mutate.renderer_hash = Render.renderer_hash
    with pytest.raises(ResearchGitError, match="changed"):
        compact_object_variants(family, render=mutate)

    def drift(svg):
        drift.renderer_hash = digest("replacement")
        return Render()(svg)

    drift.renderer_hash = Render.renderer_hash
    with pytest.raises(ResearchGitError, match="changed"):
        compact_object_variants(FAMILY, render=drift)


@pytest.mark.parametrize("bad", ["alpha", "channels", "variant", None])
def test_rgba_alpha_and_channel_consistency(bad):
    np = pytest.importorskip("numpy")
    host = Render()

    def render(svg):
        rgb = host(svg)
        if (bad == "channels" and len(host.calls) == 4) or (
            bad == "variant" and len(host.calls) in (3, 4)
        ):
            return rgb
        rgba = np.pad(rgb, ((0, 0), (0, 0), (0, 1)), constant_values=255)
        if bad == "alpha" and len(host.calls) == 4:
            rgba[4, 4, 3] ^= 1
        return rgba

    render.renderer_hash = digest("rgba")
    report = compact_object_variants(FAMILY, render=render)
    assert report["channels"] == 4
    if bad:
        assert report["status"] == "pixel_mismatch"
        assert report["mismatch_indices"] == [1]
        assert report["svgs"] == FAMILY
    else:
        assert report["status"] == "compacted" and not report["mismatch_indices"]
