"""Move or remove a visible instance and estimate the exposed background.

The host matches view IDs to predictions. Only a uniquely matched near-copy
of a mask may be discounted as duplicate evidence. Restoration reads colors
from the rendered neighborhood, never from the hidden content. An edit is a
new standalone SVG, independently checked against the pinned original.
"""

from __future__ import annotations

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest

from .research_git import ResearchGitError
from .research_object_edit import _MAX_PIXELS, _evidence, _identity, _np, _pixels, _sha
from .research_scene_graph import _footprint, _parse, _rgba, lock_scene_edit
from .research_semantic_svg import _MAX, _header, _object, _tags, read_semantic_svg
from .research_visual_semantics import _iou
from .research_transfer_evaluation import _HASH, _fields, _valid


def _mask_hash(mask):
    return _sha(_np().packbits(mask).tobytes())


def resolve_scene_masks(svg, masks, *, assignments, segmenter_hash):
    """Resolve repeated detections without suppressing other named instances.

    Supply all native boolean masks in prediction order and a one-to-one
    dict of view ID to prediction index. An unmatched detection overlapping
    exactly one named prediction by >=90% mask IoU is treated as its alias.
    Only their intersection is eligible for this exemption. Unmatched views
    remain protected by build_scene_graph.

    Return (masks_by_view, protected, receipt). Use report_hash as the graph
    segmenter_hash and pass protected to both restore functions, so even
    unassigned detections stay out of sampling and movement destinations.
    """
    np = _np()
    info = read_semantic_svg(svg)
    h, w = info["height"], info["width"]
    views = {v["view_id"]: v["box"] for v in info["objects"]}
    if not (
        type(masks) is list
        and len(masks) <= 128
        and h * w <= _MAX_PIXELS
        and len(masks) * h * w <= 2**27
        and _valid(segmenter_hash, _HASH)
        and type(assignments) is dict
        and assignments.keys() <= views.keys()
        and all(type(k) is int and 0 <= k < len(masks) for k in assignments.values())
        and len(assignments) == len(set(assignments.values()))
    ):
        raise ResearchGitError("invalid segmenter evidence or assignments")
    counts = np.zeros((h, w), np.uint8)
    sizes = []
    for mask in masks:
        if not (
            type(mask) is np.ndarray
            and mask.shape == (h, w)
            and mask.dtype == np.bool_
            and mask.any()
        ):
            raise ResearchGitError("invalid prediction mask")
        counts += mask
        sizes.append(int(mask.sum()))
    protected = counts > 0
    aliases = {}
    for i, mask in enumerate(masks):
        if i in assignments.values():
            continue
        matches = []
        for name, j in assignments.items():
            if 10 * min(sizes[i], sizes[j]) < 9 * max(sizes[i], sizes[j]):
                continue
            shared = int(np.count_nonzero(mask & masks[j]))
            if shared * 10 >= (sizes[i] + sizes[j] - shared) * 9:
                matches.append(name)
        if len(matches) == 1:
            aliases.setdefault(matches[0], []).append(i)
    selected = {}
    for name, k in assignments.items():
        x, y, r, b = views[name]
        if not masks[k][y:b, x:r].any():
            raise ResearchGitError("assigned mask misses view")
        others = counts.copy()
        for j in aliases.get(name, []):
            others -= masks[j]
        pixels = masks[k] & (others == 1)
        if pixels[y:b, x:r].any():
            selected[name] = pixels
    record = dict(
        protocol_kind="xscientist.scene-mask-resolution.v1",
        original_hash=_sha(svg.encode()),
        segmenter_hash=segmenter_hash,
        assignments=assignments.copy(),
        aliases=aliases,
        predictions=[_mask_hash(m) for m in masks],
        selected={k: _mask_hash(m) for k, m in selected.items()},
        protected_hash=_mask_hash(protected),
    )
    return selected, protected, dict(record, report_hash=digest(record))


def prepare_scene_views(
    svg,
    masks,
    *,
    predictions,
    confirmations,
    assignments,
    segmenter_hash,
    detector_hash,
    byte_cap=65536,
):
    """Expand matched views and add corroborated labels to an editing copy.

    Supply integer XYXY boxes in the same format as encode_semantic_svg.
    Predictions follow mask order, confirmations describe the final render.
    Existing IDs and geometry are preserved. New views need independent
    same-class evidence on both images with confidence >=0.4 and IoU >=0.5.
    Confirmations supporting old views cannot justify a second instance.
    This step changes labels for editing only. Score original labels before
    applying it. The host supplies and authenticates detector measurements.

    Return (svg, receipt). Pass receipt["assignments"] and receipt["report_hash"]
    to resolve_scene_masks as assignments and segmenter_hash, respectively.
    """
    np = _np()
    info = read_semantic_svg(svg)
    head, width, height = _header(svg)
    if not (
        type(byte_cap) is int
        and len(svg) <= byte_cap <= _MAX
        and _valid(detector_hash, _HASH)
        and type(masks) is list
        and type(predictions) is list
        and type(confirmations) is list
        and len(predictions) == len(masks) <= 128
        and len(confirmations) <= 128
    ):
        raise ResearchGitError("invalid scene view budget or detections")
    for detection in predictions + confirmations:
        _object(detection, width, height)
    _, _, original = resolve_scene_masks(
        svg, masks, assignments=assignments, segmenter_hash=segmenter_hash
    )
    names = assignments.copy()
    body = svg[svg.index("<defs>") if "<defs>" in svg else svg.index("<path ") :]
    available = byte_cap - len(head) - len(body)
    views = info["objects"]
    tags = []
    expanded = []
    added = {}
    for view in views:
        x, y, r, b = view["box"]
        tags.append((view["label"], (x, y, r - x, b - y)))

    def bounds(i):
        m = masks[i]
        ys = np.flatnonzero(m.any(axis=1))
        xs = np.flatnonzero(m.any(axis=0))
        return int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1

    for j, view in enumerate(views):
        name = view["view_id"]
        if name not in names:
            continue
        i = names[name]
        prediction = predictions[i]
        if (
            prediction["label"] != view["label"]
            or _iou(prediction["box"], view["box"]) < 0.35
        ):
            raise ResearchGitError("inconsistent assignment for expansion")
        x, y, r, b = view["box"]
        l, t, a, c = bounds(i)
        left, top = min(l, x), min(t, y)
        tag = (view["label"], (left, top, max(a, r) - left, max(c, b) - top))
        adjusted = tags.copy()
        adjusted[j] = tag
        if tag not in tags and len(_tags(adjusted)) <= available:
            tags = adjusted
            expanded.append(name)

    def redundant(candidate):
        return any(
            v["label"] == candidate["label"]
            and _iou(v["box"], candidate["box"]) >= 0.35
            for v in views
        )

    # Reserve confirmations of existing views first. Rank remaining pairs
    # deterministically and never reuse a confirmation or prediction.
    candidates = []
    available_confirmations = [
        j
        for j, q in enumerate(confirmations)
        if q["confidence"] >= 0.4 and not redundant(q)
    ]
    duplicates = {i for group in original["aliases"].values() for i in group}
    for i, pred in enumerate(predictions):
        if (
            i in names.values()
            or i in duplicates
            or pred["confidence"] < 0.4
            or redundant(pred)
        ):
            continue
        for j in available_confirmations:
            conf = confirmations[j]
            if pred["label"] != conf["label"]:
                continue
            iou = _iou(pred["box"], conf["box"])
            if iou >= 0.5:
                candidates.append(
                    (-iou * min(pred["confidence"], conf["confidence"]), i, j)
                )
    for _, i, j in sorted(candidates):
        if len(tags) >= 32:
            break
        if i in names.values() or j in added.values():
            continue
        if any(
            np.count_nonzero(masks[i] & masks[k]) * 10
            >= np.count_nonzero(masks[i] | masks[k]) * 9
            for k in names.values()
        ):
            continue
        x, y, r, b = bounds(i)
        if _iou([x, y, r, b], predictions[i]["box"]) < 0.35:
            continue
        label = predictions[i]["label"]
        tag = (label, (x, y, r - x, b - y))
        if tag in tags or len(_tags(tags + [tag])) > available:
            continue
        tags.append(tag)
        name = label.replace(" ", "_") + f"-{len(tags)}"
        names[name], added[name] = i, j
    drawing = head + _tags(tags) + body
    read_semantic_svg(drawing)
    record = dict(
        protocol_kind="xscientist.scene-edit-views.v1",
        source_receipt=original["report_hash"],
        detector_hash=detector_hash,
        predictions_hash=digest(predictions),
        confirmations_hash=digest(confirmations),
        assignments=names,
        added=added,
        expanded=expanded,
        byte_cap=byte_cap,
        svg_hash=_sha(drawing.encode()),
        bytes=len(drawing),
        scientific_promotion_allowed=False,
    )
    return drawing, dict(record, report_hash=digest(record))


def lock_scene_restore(
    scene, view_id, *, expected_scene_hash, offset=None, protected=None
):
    """Pin removal or an integer [dx,dy] translation of the authorized layer.

    An optional native boolean exclusion mask can protect extra objects.
    It restricts sampling and destinations, never grants source ownership.
    """
    np = _np()
    lock_scene_edit(scene, view_id, expected_scene_hash=expected_scene_hash, color=None)
    _, w, h = _header(scene["svg"])
    if offset is not None and not (
        type(offset) is list
        and len(offset) == 2
        and all(type(n) is int for n in offset)
        and any(offset)
        and abs(offset[0]) < w
        and abs(offset[1]) < h
    ):
        raise ResearchGitError("expected nonzero integer offset")
    if protected is not None and not (
        type(protected) is np.ndarray
        and protected.dtype == np.bool_
        and protected.shape == (h, w)
    ):
        raise ResearchGitError("expected native protection mask")
    spec = dict(
        protocol_kind="xscientist.scene-restore.v1",
        scene_hash=expected_scene_hash,
        view_id=view_id,
        offset=offset.copy() if offset is not None else None,
        protected_hash=_mask_hash(protected) if protected is not None else None,
    )
    return dict(spec, edit_hash=digest(spec))


def _samples(target, free):
    """Collect the nearest available ring of visible, unprotected pixels."""
    np = _np()
    reach = target.copy()
    for _ in range(16):
        grown = reach.copy()
        grown[1:] |= reach[:-1]
        grown[:-1] |= reach[1:]
        grown[:, 1:] |= reach[:, :-1]
        grown[:, :-1] |= reach[:, 1:]
        reach = grown
        sample = reach & free
        if sample.any():
            return sample
    raise ResearchGitError("no visible background near instance")


def _strips(coords, colors, start, end):
    """Return summed RGB and mass by coordinate for constant-time range fits."""
    np = _np()
    loc = np.clip(coords - start, 0, end - start - 1)
    stats = np.zeros((end - start + 1, 4))
    for j in range(4):
        stats[1:, j] = np.bincount(
            loc, weights=colors[:, j] if j < 3 else None, minlength=end - start
        )
    return np.cumsum(stats, axis=0)


def _region(sums, l, r):
    """Find the split with maximum reduction in squared prediction error."""
    np = _np()
    total = sums[r] - sums[l]
    rgb = total[:3] / total[3]
    fill = "#" + np.rint(rgb).astype(np.uint8).tobytes().hex()
    inside = np.flatnonzero(np.diff(sums[l : r + 1, 3]) > 0) + l
    if len(inside) < 2:
        return fill, 0, None
    cuts = (inside[1:] + inside[:-1] + 1) // 2
    a = sums[cuts] - sums[l]
    b = total - a
    delta = a[:, :3] / a[:, 3:] - b[:, :3] / b[:, 3:]
    gain = (delta * delta).sum(1) * a[:, 3] * b[:, 3] / total[3]
    best = int(gain.argmax())
    return fill, float(gain[best]), int(cuts[best])


def _estimate(before, region, samples, budget):
    """Continue horizontal or vertical bands under the remaining byte cap."""
    np = _np()
    y, x = np.nonzero(region)
    box = (int(x.min()), int(y.min()), int(x.max() + 1), int(y.max() + 1))
    colors = before[samples, :3]
    sy, sx = np.nonzero(samples)
    options = []
    for axis, coords in enumerate((sx, sy)):
        start, end = box[axis], box[axis + 2]
        stats = _strips(coords, colors, start, end)
        root = _region(stats, 0, end - start)
        options.append((root[1], axis, stats, root))
    _, axis, stats, root = max(options, key=lambda v: v[0])
    start, end = box[axis], box[axis + 2]

    def paint(l, r, node):
        rect = list(box)
        rect[axis], rect[axis + 2] = l + start, r + start
        x, y, a, b = rect
        return f'<path fill="{node[0]}" d="M{x} {y}H{a}V{b}H{x}Z"/>'

    parts = {(0, end - start): root}
    used = len(paint(0, end - start, root))
    if used > budget:
        raise ResearchGitError("restoration exceeds byte cap")
    while len(parts) < 48:
        (l, r), node = max(parts.items(), key=lambda p: p[1][1])
        if node[1] < 1:
            break
        mid = node[2]
        left, right = _region(stats, l, mid), _region(stats, mid, r)
        used += (
            len(paint(l, mid, left))
            + len(paint(mid, r, right))
            - len(paint(l, r, node))
        )
        if used > budget:
            break
        del parts[l, r]
        parts[l, mid], parts[mid, r] = left, right
    expected = np.empty((end - start, 3), np.uint8)
    code = []
    for (l, r), node in sorted(parts.items()):
        code.append(paint(l, r, node))
        expected[l:r] = list(bytes.fromhex(node[0][1:]))
    return "".join(code), expected[(x, y)[axis] - start], root[0], len(parts)


def _wrapper(base, info, name, d, delta):
    """Retain one copy of the artwork and correct the named view metadata."""
    header, _, _ = _header(base)
    pos = base.index("<defs>") if "<defs>" in base else base.index("<path ")
    views = []
    tags = []
    for obj in info["objects"]:
        x, y, r, b = obj["box"]
        if obj["view_id"] == name:
            if delta is None:
                continue
            dx, dy = delta
            if (
                x + dx < 0
                or y + dy < 0
                or r + dx > info["width"]
                or b + dy > info["height"]
            ):
                raise ResearchGitError("moved view outside canvas")
            x, y, r, b = x + dx, y + dy, r + dx, b + dy
        views.append((obj["label"], (x, y, r - x, b - y)))
        tags.append(f'<view id="{obj["view_id"]}" viewBox="{x} {y} {r-x} {b-y}"/>')
    if len(views) != len(set(views)):
        raise ResearchGitError("duplicate view after translation")
    if views:
        title = ", ".join(dict.fromkeys(label for label, _ in views))
        tags.insert(0, f"<title>{title}</title>")
    start = (
        header
        + "".join(tags)
        + '<defs><g id="art">'
        + base[pos:-6]
        + "</g>"
        + f'<mask id="gap"><path fill="white" d="{d}"/></mask></defs>'
        + '<use href="#art"/><g mask="url(#gap)">'
    )
    end = "</g>"
    if delta is not None:
        end += (
            f'<g transform="translate({dx} {dy})">'
            + '<use href="#art" mask="url(#gap)"/></g>'
        )
    return start, end + "</svg>"


def apply_scene_restore(
    scene, op, *, masks, render, expected_edit_hash, protected=None
):
    """Render and verify a new flattened SVG. The source scene stays editable.

    The output verifies unchanged surroundings, opaque estimated background
    and translation fidelity. These checks establish locality, not the true
    appearance of the hidden surface. Inspect layer coverage separately.
    """
    np = _np()
    _fields(
        op,
        "protocol_kind",
        "scene_hash",
        "view_id",
        "offset",
        "protected_hash",
        "edit_hash",
    )
    name = op["view_id"]

    def check():
        value = lock_scene_restore(
            scene,
            name,
            expected_scene_hash=op["scene_hash"],
            offset=op["offset"],
            protected=protected,
        )
        if value != op or value["edit_hash"] != expected_edit_hash:
            raise ResearchGitError("restoration pin mismatch")
        return value

    edit = check()
    base, info, paths, changes = _parse(scene["svg"])
    if changes or name not in paths or _sha(base.encode()) != scene["original_hash"]:
        raise ResearchGitError("invalid source scene")
    labels, pins = _evidence(info, masks)

    def evidence():
        if pins != scene["mask_hashes"] or _identity(render) != scene["renderer_hash"]:
            raise ResearchGitError("restoration evidence mismatch")

    evidence()
    j = next(k for k, v in enumerate(info["objects"], 1) if v["view_id"] == name)
    origin = _footprint(paths[name], labels.shape)
    if not origin.any() or (origin & (labels != j)).any():
        raise ResearchGitError("unverified restoration region")
    free = labels == 0
    if protected is not None:
        free &= ~protected
    target = np.zeros_like(origin)
    delta = edit["offset"]
    if delta is not None:
        y, x = np.nonzero(origin)
        dx, dy = delta
        x, y = x + dx, y + dy
        if (
            x.min() < 0
            or y.min() < 0
            or x.max() >= origin.shape[1]
            or y.max() >= origin.shape[0]
        ):
            raise ResearchGitError("translation outside canvas")
        target[y, x] = True
        if (target & ~(origin | free)).any():
            raise ResearchGitError("destination overlaps protected pixels")
    start, end = _wrapper(base, info, name, paths[name], delta)
    before = _rgba(render, scene["svg"], labels.shape)
    if _pixels(before) != scene["pixel_hash"]:
        raise ResearchGitError("scene rendering changed")
    samples = _samples(masks[name], free & (before[:, :, 3] == 255))
    fill, expected, flat, count = _estimate(
        before, origin, samples, scene["byte_cap"] - len(start) - len(end)
    )
    svg = start + fill + end
    if len(svg) > scene["byte_cap"]:
        raise ResearchGitError("restoration exceeds budget")
    after = _rgba(render, svg, labels.shape)
    changed = np.any(after != before, axis=2)
    gap = origin & ~target
    if (
        not changed.any()
        or (changed & ~(origin | target)).any()
        or (after[gap, 3] != 255).any()
        or not np.array_equal(after[gap, :3], expected[~target[origin]])
        or (delta is not None and not np.array_equal(after[target], before[origin]))
    ):
        raise ResearchGitError("empty, incomplete or nonlocal restoration")
    if check() != edit or _evidence(info, masks)[1] != pins:
        raise ResearchGitError("scene evidence changed")
    evidence()
    result = dict(
        protocol_kind="xscientist.scene-restore-result.v1",
        edit_hash=expected_edit_hash,
        view_id=name,
        offset=delta,
        svg=svg,
        svg_hash=_sha(svg.encode()),
        pixel_hash=_pixels(after),
        outside_pixels=0,
        changed_pixels=int(changed.sum()),
        layer_pixels=int(origin.sum()),
        restored_pixels=int(gap.sum()),
        moved_pixels=int(target.sum()),
        context_pixels=int(samples.sum()),
        context_hash=_mask_hash(samples),
        flat_color=flat,
        strips=count,
        appearance="estimated",
        scientific_promotion_allowed=False,
    )
    return dict(result, report_hash=digest(result))
