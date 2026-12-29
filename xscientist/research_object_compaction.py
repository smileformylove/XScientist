"""Shorten a complete family of editable SVGs with a shared pixel check.

Only the starting vertex of each closed ring and its line encoding may
change. Keep every path, ring, paint index and object assignment in order.
A compact file does not inherit the original object's scene or edit pin.
"""

from __future__ import annotations

from array import array
from functools import lru_cache

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest

from .research_git import ResearchGitError
from .research_object_edit import (
    _MAX_PIXELS,
    _PAINT,
    _change,
    _identity,
    _pixels,
    _render,
    _sha,
    read_object_svg,
)
from .research_semantic_svg import _MAX, _PATH
from .research_svg_compaction import (
    _Unsupported,
    _forms,
    _pair,
    _points,
    _shortest,
)

_INF = 1 << 30


def _best_start(points):
    """Find a minimum-cost cyclic encoding with two linear scans per end state.

    Fix the last command at vertex n-1. Cutting at i leaves the suffix
    i+1..n-1 to emit starting in state M and the prefix 0..i-1 to emit
    starting in that fixed state. The omitted edge into i is supplied by Z.
    A continued command can save one separator on a negative argument.
    Only the initial M can supply implicit absolute line coordinates.
    """

    # _forms at offset zero deliberately sees the last vertex as its predecessor.
    # Bound the per-edge cache for unusually long rings. Only the suffix
    # costs need an integer per vertex regardless of command choices.
    @lru_cache(maxsize=2048)
    def options(i):
        return [
            (op, 1 + len(args), 1 + len(args) - args.startswith("-"))
            for op, args in _forms(points, 2 * i).items()
        ]

    n = len(points) // 2
    best = (_INF, 0)
    suffix = array("i", [0]) * n
    for end, _, _ in options(n - 1):
        costs = {end: 0}
        for i in range(n - 1, -1, -1):
            suffix[i] = costs.get("M", _INF)
            if not i:
                break
            explicit = _INF
            repeat = {}
            for op, size, continued in options(i):
                rest = costs.get(op, _INF)
                if op != "M":
                    explicit = min(explicit, size + rest)
                repeat[op] = continued + rest
            costs = {
                prev: min(explicit, repeat.get(prev, _INF))
                for prev, _, _ in options(i - 1)
            }

        costs = {end: 0}
        for i in range(n):
            prefix = min(costs.values())
            following = {}
            for op, size, continued in options(i):
                cost = costs.get(op, _INF) + continued
                if op == "M":
                    best = min(best, (prefix + size + suffix[i], i))
                else:
                    cost = min(cost, prefix + size)
                following[op] = cost
            costs = following
    return 2 * best[1]


def _ring(text):
    points = _points(text.strip())
    # An explicit line back to the first point is redundant immediately
    # before closepath. Interior duplicates and collinear vertices are kept.
    while len(points) > 2 and points[-2:] == points[:2]:
        del points[-2:]
    start = _best_start(points)
    cycle = points[start:] + points[:start]
    absolute = "M" + " ".join(
        _pair(cycle[i], cycle[i + 1]) for i in range(0, len(cycle), 2)
    )
    short = _shortest(absolute)
    if _points(short) != cycle:
        raise ResearchGitError("compaction changed closed path vertices")
    return short if len(short) < len(text) else text


def _compact_path(match):
    try:
        rings = [_ring(ring) for ring in match[2][:-1].split("Z")]
    except _Unsupported:
        raise ResearchGitError("unsupported object path geometry") from None
    return f'<path fill="#{match[1]}" d="{"Z".join(rings)}Z"/>'


def _edit(base, variant, owners):
    """Require an exact one-object recolor or hide, including original geometry."""
    read_object_svg(variant)
    paints = zip(_PAINT.finditer(base), _PAINT.finditer(variant))
    for i, (before, after) in enumerate(paints):
        if before[1] == after[1]:
            continue
        if i in owners:
            fills = dict.fromkeys(owners[i], after[1])
            if _change(base, fills) == variant:
                return fills
        break
    raise ResearchGitError("expected a single whole-object edit of the base SVG")


def compact_object_variants(svgs, *, render):
    """Compact [base, *edits] as a unit, falling back on any pixel mismatch.

    Input must be an unhidden object SVG and zero or more direct recolors
    or hides from that drawing. Supply the identified host renderer returning
    native-size RGB8 or RGBA8, consistent across the family. Compare all
    channels. This checks preservation, not whether the original
    assignments or edits were valid scientific evidence. Keep their receipts.
    """
    renderer = _identity(render)
    if not (
        type(svgs) is list
        and 1 <= len(svgs) <= 65
        and all(type(s) is str and len(s) <= _MAX for s in svgs)
        and sum(map(len, svgs)) <= 8 * _MAX
    ):
        raise ResearchGitError("expected 1..65 drawings totaling at most 8 MiB")
    originals = svgs.copy()
    base = originals[0]
    info = read_object_svg(base)
    shape = (info["height"], info["width"])
    if shape[0] * shape[1] > _MAX_PIXELS or any(o["hidden"] for o in info["objects"]):
        raise ResearchGitError("expected a bounded, visible object base")
    owners = {i: obj["paths"] for obj in info["objects"] for i in obj["paths"]}
    edits = [_edit(base, svg, owners) for svg in originals[1:]]
    compact = _PATH.sub(_compact_path, base)
    if read_object_svg(compact) != dict(info, bytes=len(compact)):
        raise ResearchGitError("compaction changed object metadata")
    proposals = [compact] + [_change(compact, edit) for edit in edits]
    before, attempted = list(map(len, originals)), list(map(len, proposals))
    if any(a > b for a, b in zip(attempted, before)):
        raise ResearchGitError("compaction increased drawing size")

    def verify(svg):
        image = _render(render, svg, shape)
        if renderer != _identity(render) or originals != svgs:
            raise ResearchGitError("renderer or drawing family changed")
        return image

    original_pixels, proposal_pixels, mismatches = [], [], []
    channels = None
    for i, (svg, proposal) in enumerate(zip(originals, proposals)):
        source, target = verify(svg), verify(proposal)
        original_pixels.append(_pixels(source))
        proposal_pixels.append(_pixels(target))
        if channels is None:
            channels = source.shape[2]
        if (
            source.shape[2] != channels
            or target.shape[2] != channels
            or (source != target).any()
        ):
            mismatches.append(i)
    accepted = originals if mismatches else proposals
    after = list(map(len, accepted))
    status = "compacted" if before != after else "unchanged"
    report = dict(
        protocol_kind="xscientist.object-compaction.v1",
        status="pixel_mismatch" if mismatches else status,
        renderer_hash=renderer,
        channels=channels,
        original_hashes=[_sha(svg.encode()) for svg in originals],
        candidate_hashes=[_sha(svg.encode()) for svg in proposals],
        original_pixel_hashes=original_pixels,
        candidate_pixel_hashes=proposal_pixels,
        mismatch_indices=mismatches,
        before_bytes=before,
        candidate_bytes=attempted,
        after_bytes=after,
        saved_bytes=[b - a for b, a in zip(before, after)],
        svgs=accepted,
        scientific_promotion_allowed=False,
    )
    return dict(report, report_hash=digest(report))
