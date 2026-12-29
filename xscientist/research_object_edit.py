"""Map detected instances to visible vector primitives and verify local edits.

The host supplies instance masks, the renderer and their identities. A named
viewport alone cannot authorize an edit. The serialized drawing contains
zero-based paint indices so an inspector can recover ownership without the
masks. A trusted scene pin and the original masks are required for verification.
"""

from __future__ import annotations

import hashlib
import re
from itertools import count

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest

from .research_git import ResearchGitError
from .research_semantic_svg import _MAX, _PATH, _VIEW, read_semantic_svg
from .research_svg_compaction import _Unsupported, _points
from .research_transfer_evaluation import _HASH, _fields, _valid

_SCENE = "xscientist.object-scene.v1"
_EDIT = "xscientist.object-edit.v1"
_OWNERSHIP = re.compile(r' data-paths="([0-9 ]+)"/>')
_COLOR = re.compile(r"#[0-9a-f]{6}")
_PAINT = re.compile(r'<path fill="(none|#[0-9a-f]+)"')
_MAX_PIXELS = 2**22


def _sha(data):
    return "sha256:" + hashlib.sha256(data).hexdigest()


def _np():
    try:
        import numpy
    except ImportError:
        raise ResearchGitError("NumPy is required for object editing") from None
    return numpy


def _attach(svg, ownership):
    def attach(m):
        paths = ownership.get(m[1] + "-" + m[2])
        if not paths:
            return m[0]
        ids = " ".join(map(str, paths))
        return m[0][:-2] + f' data-paths="{ids}"/>'

    return _VIEW.sub(attach, svg)


def read_object_svg(svg):
    """Recover named instances, their painted path indices and hidden flags.

    This checks the syntax and exclusivity of claims, not their truth.
    Clip geometry does not participate in the paint index.
    """
    if type(svg) is not str or len(svg) > _MAX:
        raise ResearchGitError("invalid object drawing")
    base = _OWNERSHIP.sub("/>", svg)
    info = read_semantic_svg(base.replace('fill="none"', 'fill="#000"'))
    paints = list(_PAINT.finditer(base))
    hidden = {i for i, m in enumerate(paints) if m[1] == "none"}
    taken = set()
    ownership = {}
    for view in info["objects"]:
        name = view["view_id"]
        match = re.search(
            r'<view id="'
            + re.escape(name)
            + r'" viewBox="[0-9 ]+" data-paths="([0-9 ]+)"/>',
            svg,
        )
        ids = [] if not match else match[1].split()
        if len(ids) > len(paints) or any(len(i) > 6 for i in ids):
            raise ResearchGitError("invalid object path index")
        indices = [int(i) for i in ids]
        assigned = set(indices)
        if (
            indices != sorted(assigned)
            or taken & assigned
            or any(i >= len(paints) for i in indices)
            or (assigned & hidden and not assigned <= hidden)
        ):
            raise ResearchGitError("invalid or overlapping object paths")
        taken.update(assigned)
        ownership[name] = indices
        view.update(paths=indices, hidden=bool(assigned and assigned <= hidden))
    if hidden - taken or _attach(base, ownership) != svg:
        raise ResearchGitError("noncanonical object drawing")
    return dict(info, bytes=len(svg))


def _evidence(info, masks):
    np = _np()
    h, w = info["height"], info["width"]
    views = {obj["view_id"]: obj for obj in info["objects"]}
    if (
        h * w > _MAX_PIXELS
        or type(masks) is not dict
        or not masks.keys() <= views.keys()
    ):
        raise ResearchGitError("invalid instance evidence")
    # Pixels shared with another instance never belong to this instance.
    # Without another object's mask protect its entire named rectangle.
    labels = np.zeros((h, w), dtype=np.int8)
    hashes = {}
    for j, (name, view) in enumerate(views.items(), 1):
        x, y, r, b = view["box"]
        if name not in masks:
            labels[y:b, x:r] = -1
            continue
        mask = masks[name]
        if (
            type(mask) is not np.ndarray
            or mask.shape != (h, w)
            or mask.dtype != np.bool_
        ):
            raise ResearchGitError("expected native boolean instance masks")
        mask = mask.copy()
        if not mask[y:b, x:r].any():
            raise ResearchGitError("empty instance or mask outside named viewport")
        hashes[name] = _sha(np.packbits(mask).tobytes())
        # Keep mask spill outside the named viewport protected too. This
        # must be independent of the order in which evidence is processed.
        free = mask & (labels == 0)
        labels[mask] = -1
        labels[y:b, x:r][free[y:b, x:r]] = j
    return labels, hashes


def _identity(render):
    pin = getattr(render, "renderer_hash", None)
    if not callable(render) or not _valid(pin, _HASH):
        raise ResearchGitError("expected identified renderer")
    return pin


def _render(render, svg, shape):
    np = _np()
    try:
        img = render(svg)
    except Exception:
        raise ResearchGitError("object rendering failed") from None
    if (
        type(img) is not np.ndarray
        or img.dtype != np.uint8
        or img.shape not in (shape + (3,), shape + (4,))
    ):
        raise ResearchGitError("expected same-size RGB8 or RGBA8 render")
    return img.copy()


def _pixels(image):
    return digest([list(image.shape), _sha(image.tobytes())])


def _bounds(data):
    try:
        points = [_points(r.strip()) for r in data[:-1].split("Z")]
    except _Unsupported:
        raise ResearchGitError("unsupported object path geometry") from None
    return (
        min(min(p[::2]) for p in points),
        min(min(p[1::2]) for p in points),
        max(max(p[::2]) for p in points),
        max(max(p[1::2]) for p in points),
    )


def _prefix(array):
    np = _np()
    table = np.zeros((array.shape[0] + 1, array.shape[1] + 1), dtype=np.int32)
    np.cumsum(array, axis=0, out=table[1:, 1:])
    np.cumsum(table, axis=1, out=table)
    return table


def _count(table, x, y, r, b):
    return int(table[b, r]) - int(table[b, x]) - int(table[y, r]) + int(table[y, x])


def _change(svg, fills):
    indices = count()

    def replace(match):
        value = fills.get(next(indices))
        return match[0] if value is None else f'<path fill="{value}"'

    return _PAINT.sub(replace, svg)


def _visible(svg, labels, render, original):
    """Witness a changed pixel exclusive to each candidate in one batch probe."""
    np = _np()
    h, w = labels.shape
    # Separate horizontal and vertical neighbor sums avoid excluding a
    # rectangle solely because a pixel just outside belongs to another object.
    horizontal = _prefix(labels[:, 1:] != labels[:, :-1])
    vertical = _prefix(labels[1:] != labels[:-1])
    coverage = np.zeros((h + 1, w + 1), dtype=np.int32)
    boxes = {}
    for i, m in enumerate(_PATH.finditer(svg)):
        x, y, r, b = _bounds(m[2])
        if not (0 <= x < r <= w and 0 <= y < b <= h) or labels[y, x] <= 0:
            continue
        if _count(horizontal, x, y, r - 1, b) or _count(vertical, x, y, r, b - 1):
            continue
        # If bounds coincide, test the topmost paint alone. Probing both
        # would make an exposed foreground primitive look ambiguous.
        boxes[x, y, r, b] = i, m[1]
    if not boxes:
        return []
    probes = {}
    for (x, y, r, b), (i, color) in boxes.items():
        coverage[y, x] += 1
        coverage[b, r] += 1
        coverage[y, r] -= 1
        coverage[b, x] -= 1
        probes[i] = "#" + "".join(f"{15 - int(c, 16):x}" for c in color)
    probe = _render(render, _change(svg, probes), labels.shape)
    if probe.shape != original.shape:
        raise ResearchGitError("renderer changed channel count")
    changed = np.any(original != probe, axis=2)
    np.cumsum(coverage, axis=0, out=coverage)
    np.cumsum(coverage, axis=1, out=coverage)
    n = coverage[:-1, :-1]
    if np.any(changed & (n == 0)):
        raise ResearchGitError("path probe changed unrelated pixels")
    witnesses = _prefix(changed & (n == 1))
    result = []
    for box, (i, _) in boxes.items():
        count = _count(witnesses, *box)
        if count:
            x, y, _, _ = box
            result.append((-count, i, int(labels[y, x]) - 1))
    return sorted(result)


def build_object_scene(
    svg, masks, *, segmenter_hash, render, byte_cap=65536, source_hash=None
):
    """Attach exclusive path lists for named instances under a hard byte cap.

    Supply a dict of view IDs to native boolean masks in source coordinates.
    Missing masks prevent editing. Fully occluded or ambiguous primitives
    receive no ownership. Only the proven subset is editable.
    render(svg) must return a native-size RGB8/RGBA8 array and expose
    renderer_hash. The host is responsible for the independent segmentation.
    """
    info = read_semantic_svg(svg)
    if (
        not _valid(segmenter_hash, _HASH)
        or type(byte_cap) is not int
        or not len(svg) <= byte_cap <= _MAX
        or (source_hash is not None and not _valid(source_hash, _HASH))
    ):
        raise ResearchGitError("invalid object scene settings")
    renderer = _identity(render)
    labels, pins = _evidence(info, masks)
    original = _render(render, svg, labels.shape)
    owners = {}
    left = byte_cap - len(svg)
    if pins:
        for _, idx, j in _visible(svg, labels, render, original):
            key = info["objects"][j]["view_id"]
            cost = len(str(idx)) + (1 if key in owners else len(' data-paths=""'))
            if cost <= left:
                owners.setdefault(key, []).append(idx)
                left -= cost
    drawing = _attach(svg, {k: sorted(v) for k, v in owners.items()})
    result = read_object_svg(drawing)
    if owners and _pixels(_render(render, drawing, labels.shape)) != _pixels(original):
        raise ResearchGitError("ownership metadata changed drawing")
    if renderer != _identity(render) or pins != _evidence(info, masks)[1]:
        raise ResearchGitError("object evidence changed")
    record = dict(
        protocol_kind=_SCENE,
        svg=drawing,
        objects=result["objects"],
        original_hash=_sha(svg.encode()),
        source_hash=source_hash,
        segmenter_hash=segmenter_hash,
        renderer_hash=renderer,
        mask_hashes=pins,
        byte_cap=byte_cap,
        pixel_hash=_pixels(original),
    )
    return dict(record, scene_hash=digest(record))


def _checked_scene(scene, pin):
    _fields(
        scene,
        "protocol_kind",
        "svg",
        "objects",
        "original_hash",
        "source_hash",
        "segmenter_hash",
        "renderer_hash",
        "mask_hashes",
        "byte_cap",
        "pixel_hash",
        "scene_hash",
    )
    if (
        not _valid(pin, _HASH)
        or scene["scene_hash"] != pin
        or scene["protocol_kind"] != _SCENE
        or digest({k: v for k, v in scene.items() if k != "scene_hash"}) != pin
    ):
        raise ResearchGitError("object scene pin mismatch")
    info = read_object_svg(scene["svg"])
    if (
        info["objects"] != scene["objects"]
        or _sha(_OWNERSHIP.sub("/>", scene["svg"]).encode()) != scene["original_hash"]
    ):
        raise ResearchGitError("object metadata inconsistent with drawing")
    return info


def lock_object_edit(scene, view_id, *, expected_scene_hash, color):
    """Pin one recolor (#rrggbb) or hide (None) of all assigned paths."""
    info = _checked_scene(scene, expected_scene_hash)
    if type(view_id) is not str:
        raise ResearchGitError("expected instance view ID")
    obj = next((v for v in info["objects"] if v["view_id"] == view_id), None)
    if not obj or not obj["paths"]:
        raise ResearchGitError("no verified paths for requested instance")
    if color is not None and not _valid(color, _COLOR):
        raise ResearchGitError("expected lowercase #rrggbb or None")
    spec = dict(
        protocol_kind=_EDIT,
        scene_hash=expected_scene_hash,
        view_id=view_id,
        color=color,
    )
    return dict(spec, edit_hash=digest(spec))


def apply_object_edit(scene, op, *, masks, render, expected_edit_hash):
    """Re-render a pinned edit and reject a no-op or any non-target change."""
    np = _np()
    _fields(op, "protocol_kind", "scene_hash", "view_id", "color", "edit_hash")
    edit = lock_object_edit(
        scene, op["view_id"], expected_scene_hash=op["scene_hash"], color=op["color"]
    )
    if (
        not _valid(expected_edit_hash, _HASH)
        or edit != op
        or expected_edit_hash != edit["edit_hash"]
    ):
        raise ResearchGitError("object edit pin mismatch")
    info = read_object_svg(scene["svg"])
    labels, pins = _evidence(info, masks)
    if pins != scene["mask_hashes"] or _identity(render) != scene["renderer_hash"]:
        raise ResearchGitError("object evidence pin mismatch")
    j = next(
        j for j, v in enumerate(info["objects"], 1) if v["view_id"] == edit["view_id"]
    )
    target = info["objects"][j - 1]
    color = edit["color"] or "none"
    if len(color) == 7 and color[1::2] == color[2::2]:
        color = "#" + color[1::2]
    svg = _change(scene["svg"], dict.fromkeys(target["paths"], color))
    if len(svg) > scene["byte_cap"]:
        raise ResearchGitError("edit exceeds byte cap")
    read_object_svg(svg)
    before = _render(render, scene["svg"], labels.shape)
    if _pixels(before) != scene["pixel_hash"]:
        raise ResearchGitError("base rendering changed")
    after = _render(render, svg, labels.shape)
    if before.shape != after.shape:
        raise ResearchGitError("renderer changed channel count")
    changed = np.any(after != before, axis=2)
    count = int(changed.sum())
    if not count or np.any(changed & (labels != j)):
        raise ResearchGitError("empty or nonlocal object edit")
    _checked_scene(scene, edit["scene_hash"])
    if (
        edit != op
        or _identity(render) != scene["renderer_hash"]
        or _evidence(info, masks)[1] != pins
    ):
        raise ResearchGitError("object evidence changed")
    report = dict(
        protocol_kind="xscientist.object-edit-result.v1",
        edit_hash=expected_edit_hash,
        svg=svg,
        svg_hash=_sha(svg.encode()),
        pixel_hash=_pixels(after),
        view_id=edit["view_id"],
        paths=target["paths"],
        changed_pixels=count,
        outside_pixels=0,
        exclusive_pixels=int((labels == j).sum()),
        scientific_promotion_allowed=False,
    )
    return dict(report, report_hash=digest(report))
