"""Partition a semantic drawing into disjoint, editable vector instance layers.

No raster payloads. A masked background and foreground masks share one copy
of the source drawing. Only visible instance predictions authorize edits.
Overlap stays protected and does not establish depth. Hiding a layer reveals
transparency, without inventing what might be behind the visible object.
"""

from __future__ import annotations

import re

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from .research_git import ResearchGitError
from .research_object_edit import (
    _COLOR,
    _MAX_PIXELS,
    _evidence,
    _identity,
    _np,
    _pixels,
    _render,
    _sha,
)
from .research_semantic_svg import _MAX, read_semantic_svg
from .research_transfer_evaluation import _HASH, _fields, _valid

_GRAPH = "xscientist.scene-graph.v1"
_EDIT = "xscientist.scene-layer-edit.v1"
_START = '<defs><g id="art">'
_KEY = r"([a-z0-9_]+-[1-9][0-9]?)"
_SHAPE = re.compile(r'<path id="m\.' + _KEY + r'" d="([0-9MHVhvZ -]+)"/>')
_CHANGE = re.compile(r'<use id="f\.' + _KEY + r'" fill="(#[a-f0-9]{6})"')
_HIDE = re.compile(r'<g id="f\.' + _KEY + r'"/>')
_STEP = re.compile(r"M(\d{1,5}) (\d{1,5})|([HhVv])(-?\d{1,5})|Z")


def _contour(mask, scale, budget):
    """Pair XOR corners horizontally and vertically, then walk closed rings.

    Across any scanline, crossings toggle membership. Even-odd fill also
    handles holes, disconnected components and diagonal corner contacts.
    Coarse cells are admitted only if all their native pixels belong.
    """
    np = _np()
    h, w = mask.shape
    if scale > 1:
        mask = np.logical_and.reduceat(mask, np.arange(0, h, scale), axis=0)
        mask = np.logical_and.reduceat(mask, np.arange(0, w, scale), axis=1)
    padded = np.pad(mask, 1)
    sides = padded[:, 1:] ^ padded[:, :-1]
    corners = sides[1:] ^ sides[:-1]
    if not corners.any() or 2 * int(corners.sum()) > budget:
        return None
    # Every corner belongs to a horizontal pair and a vertical pair.
    xy = np.flatnonzero(corners)
    stride = corners.shape[1]
    yx = xy[np.argsort(xy % stride, kind="stable")]

    def pairs(a):
        return dict(zip(a.tolist(), a.reshape(-1, 2)[:, ::-1].ravel().tolist()))

    edges = [pairs(xy), pairs(yx)]
    pieces = []
    while edges[0]:
        first = point = next(reversed(edges[0]))
        y, x = divmod(point, stride)
        coords = [min(w, x * scale), min(h, y * scale)]
        pieces.append(f"M{coords[0]} {coords[1]}")
        axis = 0
        while True:
            point = edges[axis].pop(point)
            del edges[axis][point]
            if point == first:
                break
            v = (
                min(h, (point // stride) * scale)
                if axis
                else min(w, (point % stride) * scale)
            )
            cmd = "HV"[axis]
            pieces.append(
                min(cmd + str(v), cmd.lower() + str(v - coords[axis]), key=len)
            )
            coords[axis] = v
            axis ^= 1
        pieces.append("Z")
    d = "".join(pieces)
    if len(d) > budget:
        return None
    count = (
        int(mask.sum())
        if scale == 1
        else int(
            np.diff(np.r_[np.arange(0, h, scale), h])
            @ mask
            @ np.diff(np.r_[np.arange(0, w, scale), w])
        )
    )
    return d, count


def _footprint(d, shape):
    """Recover the exact stencil of an orthogonal path in bounded memory."""
    np = _np()
    h, w = shape
    parity = np.zeros((h + 1, w + 1), np.uint8)
    pos = points = 0
    x = y = 0
    for m in _STEP.finditer(d):
        if m.start() != pos:
            raise ResearchGitError("invalid scene contour")
        pos = m.end()
        if m[1]:
            if points:
                raise ResearchGitError("open scene contour")
            x, y = x0, y0 = int(m[1]), int(m[2])
        elif m[3]:
            axis = m[3]
            if not points or axis.upper() != "VH"[points % 2]:
                raise ResearchGitError("expected alternating orthogonal edges")
            absolute = axis.isupper()
            v = int(m[4])
            if v == ((x if axis == "H" else y) if absolute else 0):
                raise ResearchGitError("empty contour segment")
            if axis.upper() == "H":
                x = v if absolute else x + v
            else:
                y = v if absolute else y + v
        else:
            if points < 4 or points % 2 or x != x0 or y == y0:
                raise ResearchGitError("invalid scene ring")
            points = 0
            continue
        if not (0 <= x <= w and 0 <= y <= h):
            raise ResearchGitError("scene contour outside canvas")
        parity[y, x] ^= 1
        points += 1
    if points or pos != len(d):
        raise ResearchGitError("incomplete scene contour")
    for axis in (0, 1):
        np.bitwise_xor.accumulate(parity, axis=axis, out=parity)
    return parity[:-1, :-1].view(bool)


def _parts(name, d, color):
    geometry = (
        f'<path id="m.{name}" d="{d}"/>'
        f'<mask id="c.{name}"><use href="#m.{name}" fill="white"/></mask>'
    )
    knockout = f'<use href="#m.{name}"/>'
    if color is None:
        paint = f'<g id="f.{name}"/>'
    elif color:
        paint = f'<use id="f.{name}" fill="{color}" href="#m.{name}"/>'
    else:
        paint = f'<use id="f.{name}" mask="url(#c.{name})" href="#art"/>'
    return geometry, knockout, paint


def _compose(svg, info, paths, changes):
    pos = svg.index("<defs>") if "<defs>" in svg else svg.index("<path ")
    header, drawing = svg[:pos], svg[pos:-6]
    layers = [
        _parts(v["view_id"], paths[v["view_id"]], changes.get(v["view_id"], ""))
        for v in info["objects"]
        if v["view_id"] in paths
    ]
    return "".join(
        (
            header,
            _START,
            drawing,
            "</g>",
            *(p[0] for p in layers),
            f'<mask id="bg"><path fill="white" d="M0 0H{info["width"]}V{info["height"]}H0Z"/>',
            *(p[1] for p in layers),
            '</mask></defs><use id="background" mask="url(#bg)" href="#art"/>',
            *(p[2] for p in layers),
            "</svg>",
        )
    )


def _parse(svg):
    if type(svg) is not str or len(svg) > _MAX or not svg.isascii():
        raise ResearchGitError("invalid scene SVG")
    start = svg.find(_START)
    if start < 0:
        return svg, read_semantic_svg(svg), {}, {}
    first = _SHAPE.search(svg)
    if first is None or svg[first.start() - 4 : first.start()] != "</g>":
        raise ResearchGitError("invalid scene layer")
    base = svg[:start] + svg[start + len(_START) : first.start() - 4] + "</svg>"
    info = read_semantic_svg(base)
    paths = dict(_SHAPE.findall(svg))
    changes = dict(_CHANGE.findall(svg))
    changes.update(dict.fromkeys(_HIDE.findall(svg)))
    if not paths or len(changes) > 1 or _compose(base, info, paths, changes) != svg:
        raise ResearchGitError("noncanonical scene SVG")
    return base, info, paths, changes


def read_scene_svg(svg):
    """Read canonical layers, including an optional one-object edit, offline."""
    np = _np()
    _, info, paths, changes = _parse(svg)
    shape = (info["height"], info["width"])
    if shape[0] * shape[1] > _MAX_PIXELS:
        raise ResearchGitError("scene dimensions too large")
    taken = np.zeros(shape, bool)
    for obj in info["objects"]:
        name = obj["view_id"]
        n = 0
        if name in paths:
            region = _footprint(paths[name], shape)
            n = int(region.sum())
            if not n or (taken & region).any():
                raise ResearchGitError("empty or overlapping layers")
            taken |= region
        obj.update(
            editable=bool(n),
            layer_pixels=n,
            hidden=changes.get(name, "") is None,
            color=changes.get(name) or None,
        )
    return dict(info, bytes=len(svg), background_pixels=int(taken.size - taken.sum()))


def _allocate(svg, info, labels, budget):
    """Prefer complete masks. If needed, share space across visible instances."""
    spare = budget - len(_compose(svg, info, {}, {}))
    choices = {}
    if spare <= 0:
        return {}
    for j, obj in enumerate(info["objects"], 1):
        mask = labels == j
        if not mask.any():
            continue
        name = obj["view_id"]
        overhead = sum(map(len, _parts(name, "", "")))
        full = _contour(mask, 1, spare - overhead)
        choices[name] = [(len(full[0]) + overhead, *full)] if full else []
    if all(choices.values()) and sum(v[0][0] for v in choices.values()) <= spare:
        return {name: v[0][1] for name, v in choices.items()}
    for j, obj in enumerate(info["objects"], 1):
        name = obj["view_id"]
        if name not in choices:
            continue
        mask = labels == j
        overhead = sum(map(len, _parts(name, "", "")))
        for step in (2, 3, 4, 6, 8, 12, 16, 24, 32):
            item = _contour(mask, step, spare - overhead)
            if item:
                choices[name].append((len(item[0]) + overhead, *item))
    # Fund each object's shortest version first. Spend remaining bytes
    # on upgrades with the greatest extra visible area per added byte.
    picked = {k: (0, "", 0) for k in choices}
    for name, options in choices.items():
        if options:
            entry = min(options, key=lambda o: (o[0], -o[2]))
            if entry[0] <= spare:
                spare -= entry[0]
                picked[name] = entry
    while True:
        upgrades = []
        for k, options in choices.items():
            cost, _, count = picked[k]
            for option in options:
                delta, gain = option[0] - cost, option[2] - count
                if gain > 0 and delta <= spare:
                    upgrades.append((gain / max(1, delta), k, option, delta))
        if not upgrades:
            break
        _, key, chosen, delta = max(upgrades)
        picked[key] = chosen
        spare -= delta
    return {name: d for name, (_, d, _) in picked.items() if d}


def _rgba(render, svg, shape):
    image = _render(render, svg, shape)
    if image.shape[2] != 4:
        raise ResearchGitError("scene edits require native RGBA8")
    return image


def build_scene_graph(
    svg, masks, *, segmenter_hash, render, byte_cap=65536, source_hash=None
):
    """Bind predicted masks to vector layers without changing the base render.

    Use boolean native-size masks named by view ID. Only pixels in the named
    viewport and outside all competing masks or unassigned views are eligible.
    The code records per-object omissions and partial budget coverage.
    """
    info = read_semantic_svg(svg)
    if not (
        type(byte_cap) is int
        and len(svg) <= byte_cap <= _MAX
        and _valid(segmenter_hash, _HASH)
        and (source_hash is None or _valid(source_hash, _HASH))
    ):
        raise ResearchGitError("invalid scene graph settings")
    renderer = _identity(render)
    labels, pins = _evidence(info, masks)
    before = _pixels(_rgba(render, svg, labels.shape))
    paths = _allocate(svg, info, labels, byte_cap)
    drawing = _compose(svg, info, paths, {}) if paths else svg
    if len(drawing) > byte_cap or (
        paths and _pixels(_rgba(render, drawing, labels.shape)) != before
    ):
        raise ResearchGitError("invalid layered scene rendering")
    graph = read_scene_svg(drawing)
    relations = []
    for j, v in enumerate(graph["objects"], 1):
        name = v["view_id"]
        size = int(masks[name].sum()) if name in masks else 0
        exclusive = int((labels == j).sum())
        n = v["layer_pixels"]
        if n and (_footprint(paths[name], labels.shape) & (labels != j)).any():
            raise ResearchGitError("layer exceeds exclusive evidence")
        reason = (
            "missing_mask"
            if not size
            else (
                "occluded"
                if not exclusive
                else "byte_cap" if not n else "simplified" if n < exclusive else "exact"
            )
        )
        v.update(
            mask_pixels=size,
            exclusive_pixels=exclusive,
            reason=reason,
            coverage=n / size if size else 0.0,
            complete=bool(n and size == n),
        )
        if n:
            relations.append(dict(subject=name, predicate="above", object="background"))
        if size:
            for earlier in graph["objects"][: j - 1]:
                other = earlier["view_id"]
                if other in masks:
                    shared = int((masks[other] & masks[name]).sum())
                    if shared:
                        relations.append(
                            dict(
                                subject=other,
                                predicate="ambiguous_overlap",
                                object=name,
                                pixels=shared,
                            )
                        )
    if _identity(render) != renderer or _evidence(info, masks)[1] != pins:
        raise ResearchGitError("scene graph evidence changed")
    record = dict(
        protocol_kind=_GRAPH,
        svg=drawing,
        objects=graph["objects"],
        relations=relations,
        background_pixels=graph["background_pixels"],
        source_hash=source_hash,
        original_hash=_sha(svg.encode()),
        renderer_hash=renderer,
        segmenter_hash=segmenter_hash,
        mask_hashes=pins,
        pixel_hash=before,
        byte_cap=byte_cap,
    )
    return dict(record, scene_hash=digest(record))


def lock_scene_edit(scene, view_id, *, expected_scene_hash, color):
    """Pin a single layer recolor (#rrggbb) or transparent knockout (None)."""
    if (
        type(scene) is not dict
        or not _valid(expected_scene_hash, _HASH)
        or scene.get("protocol_kind") != _GRAPH
        or scene.get("scene_hash") != expected_scene_hash
    ):
        raise ResearchGitError("expected pinned scene graph")
    try:
        pin = digest({k: v for k, v in scene.items() if k != "scene_hash"})
    except (ValueError, TypeError, RecursionError):
        raise ResearchGitError("invalid graph") from None
    if pin != expected_scene_hash:
        raise ResearchGitError("scene graph pin mismatch")
    if type(view_id) is not str or not any(
        v["view_id"] == view_id and v["editable"] for v in scene["objects"]
    ):
        raise ResearchGitError("no scene layer for instance")
    if color is not None and not _valid(color, _COLOR):
        raise ResearchGitError("expected lowercase #rrggbb or None")
    spec = dict(protocol_kind=_EDIT, scene_hash=pin, view_id=view_id, color=color)
    return dict(spec, edit_hash=digest(spec))


def apply_scene_edit(scene, op, *, masks, render, expected_edit_hash):
    """Replay the pinned scene, check the exact footprint and verify RGBA."""
    np = _np()
    _fields(op, "protocol_kind", "scene_hash", "view_id", "color", "edit_hash")
    edit = lock_scene_edit(
        scene, op["view_id"], expected_scene_hash=op["scene_hash"], color=op["color"]
    )
    if edit != op or edit["edit_hash"] != expected_edit_hash:
        raise ResearchGitError("scene edit pin mismatch")
    base, info, paths, changes = _parse(scene["svg"])
    name = edit["view_id"]
    if changes or name not in paths or _sha(base.encode()) != scene["original_hash"]:
        raise ResearchGitError("invalid source layer")
    labels, pins = _evidence(info, masks)
    if pins != scene["mask_hashes"] or _identity(render) != scene["renderer_hash"]:
        raise ResearchGitError("scene evidence mismatch")
    j = next(i for i, v in enumerate(info["objects"], 1) if v["view_id"] == name)
    region = _footprint(paths[name], labels.shape)
    if not region.any() or np.any(region & (labels != j)):
        raise ResearchGitError("unverified scene layer")
    color = edit["color"]
    svg = _compose(base, info, paths, {name: color})
    if len(svg) > scene["byte_cap"]:
        raise ResearchGitError("scene edit exceeds budget")
    before = _rgba(render, scene["svg"], labels.shape)
    after = _rgba(render, svg, labels.shape)
    if _pixels(before) != scene["pixel_hash"]:
        raise ResearchGitError("scene rendering changed")
    changed = np.any(after != before, axis=2)
    count = int(changed.sum())
    expected = [*bytes.fromhex(color[1:]), 255] if color else [0] * 4
    if not count or np.any(changed & ~region) or not np.all(after[region] == expected):
        raise ResearchGitError("empty, incomplete or nonlocal scene edit")
    lock_scene_edit(scene, name, expected_scene_hash=edit["scene_hash"], color=color)
    if (
        op != edit
        or _identity(render) != scene["renderer_hash"]
        or _evidence(info, masks)[1] != pins
    ):
        raise ResearchGitError("scene evidence changed")
    pixels = int(region.sum())
    outcome = dict(
        protocol_kind="xscientist.scene-layer-result.v1",
        edit_hash=expected_edit_hash,
        view_id=name,
        svg=svg,
        svg_hash=_sha(svg.encode()),
        pixel_hash=_pixels(after),
        outside_pixels=0,
        changed_pixels=count,
        layer_pixels=pixels,
        exclusive_pixels=int((labels == j).sum()),
        coverage=count / int(masks[name].sum()),
        layer_coverage=count / pixels,
        scientific_promotion_allowed=False,
    )
    return dict(outcome, report_hash=digest(outcome))
