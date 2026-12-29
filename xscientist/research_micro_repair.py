"""Try small edits inside lost automatic detections with the original render pinned."""

from __future__ import annotations

import math
from contextlib import ExitStack
from copy import deepcopy

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest

from .research_git import ResearchGitError
from .research_local_repair import _attempt_repair, _prepare_repair
from .research_visual_measurement import _read_rgb
from .research_visual_review import _number


def _area(box):
    x, y, r, b = box
    return (r - x) * (b - y)


def _inside(box):
    x, y, r, b = box
    return (math.ceil(x), math.ceil(y), math.floor(r), math.floor(b))


def _cuts(a, b):
    # Never round a fractional detection outward or emit empty tiles.
    return sorted({a + (b - a) * i // 4 for i in range(5)}) if b > a else []


def _rank(paths, request):
    from PIL import ImageChops, ImageFilter, ImageStat

    def error(first, second, box):
        diff = ImageChops.difference(first.crop(box), second.crop(box))
        return int(sum(ImageStat.Stat(diff).sum2))

    with ExitStack() as stack:

        def load(role):
            image, _ = _read_rgb(
                paths[role],
                expected_hash=request["image_hashes"][role],
                size=tuple(request["size"]),
            )
            return stack.enter_context(image)

        source, baseline, candidate = map(load, ("source", "baseline", "candidate"))
        # Filter before cropping so tile boundaries do not introduce edges.
        edges, ref_edges, current_edges = (
            stack.enter_context(im.convert("L").filter(ImageFilter.FIND_EDGES))
            for im in (source, baseline, candidate)
        )
        ranked = {}
        for target in request["targets"]:
            x, y, r, b = _inside(target["source_box"])
            xs, ys = _cuts(x, r), _cuts(y, b)
            tiles = []
            for top, bottom in zip(ys, ys[1:]):
                for left, right in zip(xs, xs[1:]):
                    box = (left, top, right, bottom)
                    change = error(candidate, baseline, box)
                    if not change:
                        continue
                    gain = error(source, candidate, box) - error(source, baseline, box)
                    edge = error(edges, current_edges, box) - error(
                        edges, ref_edges, box
                    )
                    # A baseline edit may restore a missing feature despite
                    # increasing RGB error. Discount its cost, then verify
                    # the actual host render independently.
                    benefit = change + max(0, gain) + max(0, edge)
                    score = benefit / (_area(box) * (1 + max(0, -gain) / change))
                    tiles.append(
                        dict(
                            target,
                            box=list(box),
                            change_sse=change,
                            rgb_gain_sse=gain,
                            edge_gain_sse=edge,
                            priority=score,
                        )
                    )
            if tiles:
                ranked[target["part"]] = sorted(tiles, key=lambda t: -t["priority"])
        return ranked


def _select(ranked, size, policy, limit):
    """Charge the union once globally and against each overlapping object."""
    from PIL import Image

    w, h = size
    objects = [_inside(rows[0]["source_box"]) for rows in ranked.values()]
    remaining = [_area(box) * policy["max_target_fraction"] for box in objects]
    available = w * h * policy["max_region_fraction"]
    selected = []
    with Image.new("L", size) as covered:
        # Round robin keeps one high-confidence object from consuming the
        # entire allowance before others can propose their first tile.
        for i in range(limit):
            for rows in ranked.values():
                if i >= len(rows):
                    continue
                tile = rows[i]
                x, y, r, b = box = tuple(tile["box"])
                added = covered.crop(box).histogram()[0]
                if added > available:
                    continue
                costs = []
                for left, top, right, bottom in objects:
                    intersection = (
                        max(left, x),
                        max(top, y),
                        min(right, r),
                        min(bottom, b),
                    )
                    a, c, d, e = intersection
                    costs.append(
                        covered.crop(intersection).histogram()[0]
                        if a < d and c < e
                        else 0
                    )
                if any(cost > budget for cost, budget in zip(costs, remaining)):
                    continue
                selected.append(tile)
                available -= added
                remaining = [budget - cost for cost, budget in zip(costs, remaining)]
                covered.paste(255, box)
                if len(selected) == 32:
                    return selected
    return selected


def run_micro_repair(
    images,
    *,
    detector,
    repair,
    expected_hashes,
    min_confidence=0.5,
    min_iou=0.35,
    max_targets=3,
    max_attempts=4,
    max_target_fraction=0.5,
    max_region_fraction=0.25,
    max_psnr_drop_db=0.05,
    byte_budget=98304,
):
    """Try up to four increasingly broad edits. Stop at the first verified recovery.

    Use the same image paths, hashes, detector and receipt as run_local_repair.
    Each repair(request) starts from the original candidate. Multiple half-open
    target boxes may refer to the same part. Write separate files per attempt.
    All pixels outside their union must stay unchanged. The host is responsible
    for rendering the returned artifact and retaining the trial files.
    """
    if not (
        type(max_attempts) is int
        and 1 <= max_attempts <= 4
        and _number(max_target_fraction, 1)
        and 0 < max_target_fraction < 1
        and _number(max_region_fraction, 1)
        and max_region_fraction > 0
    ):
        raise ResearchGitError("invalid micro repair limits")
    # Discover eligible objects before applying the area budget to their
    # interiors. A large detection can still be repaired with a small edit.
    paths, detect, base, before, reasons = _prepare_repair(
        images,
        detector,
        repair,
        expected_hashes,
        min_confidence=min_confidence,
        min_iou=min_iou,
        max_targets=max_targets,
        padding=0,
        max_region_fraction=1.0,
        max_outside_fraction=0.0,
        max_psnr_drop_db=max_psnr_drop_db,
        byte_budget=byte_budget,
    )
    base.update(protocol_kind="xscientist.micro-repair-protocol.v1")
    policy = base["policy"]
    policy.update(
        max_attempts=max_attempts,
        max_target_fraction=max_target_fraction,
        max_region_fraction=max_region_fraction,
    )
    ranked = _rank(paths, base) if base["targets"] else {}

    def attempt(targets, index, previous):
        request = dict(
            base, targets=targets, attempt=index, previous_report_hash=previous
        )
        return _attempt_repair(
            paths,
            detector,
            detect,
            repair,
            request,
            before,
            reasons.copy(),
            kind="xscientist.micro-repair-attempt.v1",
        )

    attempts = []
    seen = set()
    for level in range(max_attempts):
        targets = _select(ranked, base["size"], policy, 2**level) if ranked else []
        key = tuple((t["part"], *t["box"]) for t in targets)
        if not key or key in seen:
            continue
        seen.add(key)
        result = attempt(
            targets,
            len(attempts) + 1,
            attempts[-1]["report_hash"] if attempts else None,
        )
        attempts.append(result)
        if result["accepted"]:
            break
    if not attempts:
        if not reasons:
            reasons.append("region_budget" if ranked else "no_editable_tiles")
        result = attempt([], 0, None)
    report = deepcopy(result)
    report.pop("report_hash")
    report.update(
        protocol_kind="xscientist.micro-repair.v1",
        attempts=attempts,
        selected_attempt=len(attempts) if result["accepted"] else 0,
    )
    return {**report, "report_hash": digest(report)}
