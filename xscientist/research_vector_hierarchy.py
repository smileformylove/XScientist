"""Learn a nested tiling and choose a non-overlapping cut for SVG residuals."""

from __future__ import annotations

from hashlib import sha256

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest

from . import research_image_representation as geometry
from . import research_vector_design as design
from .research_git import ResearchGitError

_SYSTEM = design._SYSTEM + """
Build a hierarchy instead of an unordered bank of scales. Use at least two
distinct cell sizes. From coarsest to finest, each smaller width and height
must divide its predecessor exactly. One dimension may stay constant.
Offsets must be aligned modulo the finer size. An example is 24x16, 12x16,
12x8, 6x4 with all offsets zero. You may propose several competing motifs
at one scale. Each cell can keep a single coarse paint, refine into
independently fitted descendants, or disappear. The host prices complete
paths, selects a cut through that tree, then reallocates against old paints.
Use parent shapes to encode coherent residuals and children for fine edges.
Use the development feedback to change the hierarchy and allocation rule.
"""


def _levels(specs):
    cells = {spec[:4] for spec in specs}
    levels = sorted(cells, reverse=True)
    if len(levels) < 2:
        raise ResearchGitError("expected at least two distinct cell sizes")
    for (w, h, x, y), (u, v, a, b) in zip(levels, levels[1:]):
        if w % u or h % v or (w, h) == (u, v) or x % u != a or y % v != b:
            raise ResearchGitError("cell sizes must divide and offsets must align")
    return levels


def lock_vector_hierarchy(program):
    """Pin the new execution semantics separately from a flat vector design."""
    flat = design.lock_vector_design(program)
    levels = _levels(geometry._compile(program["geometry"]))
    spec = dict(
        protocol_kind="xscientist.vector-hierarchy.v1",
        geometry=flat["geometry"],
        allocation=flat["allocation"],
        levels=[list(level) for level in levels],
    )
    return dict(spec, design_hash=digest(spec))


def invent_vector_hierarchy(*, brief, failures, prior, respond, attempts=3):
    """Request a distinct, validated hierarchy from development feedback."""
    return design._invent(
        lock_vector_hierarchy, _SYSTEM, brief, failures, prior, respond, attempts
    )


def _forest(levels, options):
    # Only cells with paint alternatives need nodes. Empty intermediate
    # levels collapse into a direct edge to the nearest populated ancestor.
    cells = sorted(options)
    number = {cell: j for j, cell in enumerate(cells)}
    parents = []
    for depth, x, y in cells:
        parent = None
        for k in reversed(range(depth)):
            w, h, dx, dy = levels[k]
            key = (k, x - (x - dx) % w, y - (y - dy) % h)
            if key in number:
                parent = number[key]
                break
        parents.append(parent)
    return cells, parents


def _cut(alternatives, parents, cap):
    """Tree dynamic program with a common byte price and a feasible incumbent.

    Price search is approximate for indivisible paths. At each fixed price
    compare the best parent paint with the sum over its children. On ties
    prefer fewer bytes. Every returned cut is feasible.
    """
    if not alternatives or not cap:
        return []

    def choose(price):
        decisions = [None] * len(parents)
        totals = [0.0] * len(parents)
        costs = [0] * len(parents)
        paid = 0
        for j in reversed(range(len(parents))):
            for value, cost, key in alternatives[j]:
                score = value - cost * price
                if score > totals[j] or (score == totals[j] and cost < costs[j]):
                    totals[j], costs[j], decisions[j] = score, cost, key
            parent = parents[j]
            if parent is None:
                paid += costs[j]
            else:
                totals[parent] += totals[j]
                costs[parent] += costs[j]
        return paid, decisions

    used, best = choose(0)
    if used > cap:
        low = 0.0
        high = max(v / c for group in alternatives for v, c, _ in group)
        best = [None] * len(parents)
        for _ in range(32):
            mid = (low + high) / 2
            used, picks = choose(mid)
            if used > cap:
                low = mid
            else:
                high, best = mid, picks
                if used == cap:
                    break
    blocked = [False] * len(best)
    kept = []
    for j, key in enumerate(best):
        p = parents[j]
        if p is not None and blocked[p]:
            blocked[j] = True
        elif key is not None:
            kept.append(key)
            blocked[j] = True
    # Equal-price siblings can all cross the boundary together. Spend
    # slack on disjoint residuals while preserving the cut already found.
    costs = {key: c for group in alternatives for _, c, key in group}
    left = cap - sum(costs[k] for k in kept)
    if left >= min(costs.values()):
        descendants = set()

        def ancestors(j):
            while parents[j] is not None:
                j = parents[j]
                yield j

        for j in range(len(best)):
            if blocked[j]:
                descendants.update(ancestors(j))
        offers = sorted(
            (
                (-v / c, j, index)
                for j, group in enumerate(alternatives)
                if not blocked[j] and j not in descendants
                for index, (v, c, key) in enumerate(group)
                if c <= left and v > 0
            )
        )
        for _, j, i in offers:
            _, c, key = alternatives[j][i]
            if (
                c > left
                or blocked[j]
                or j in descendants
                or any(blocked[a] for a in ancestors(j))
            ):
                continue
            kept.append(key)
            left -= c
            blocked[j] = True
            descendants.update(ancestors(j))
    return kept


def execute_vector_hierarchy(
    plan, *, expected_design_hash, source, draft, byte_budget, interest=None
):
    """Fit a sparse hierarchy against a host draft and return a cut of it.

    Each path in the result is self-contained. The cell and level identify
    its position in the hierarchy, and the ordered selection matches the
    serialized paths. The host must verify the final allocation after
    combining the residuals with old geometry and metadata.
    """
    import numpy as np

    if type(plan) is not dict:
        raise ResearchGitError("expected a hierarchy")
    geom, alloc = plan.get("geometry"), plan.get("allocation")
    if type(geom) is not dict or type(alloc) is not dict:
        raise ResearchGitError("invalid hierarchy components")
    program = dict(geometry=geom.get("program"), allocation=alloc.get("program"))
    locked = lock_vector_hierarchy(program)
    if expected_design_hash != locked["design_hash"] or any(
        plan.get(k) != v for k, v in locked.items()
    ):
        raise ResearchGitError("hierarchy hash mismatch")
    if not (
        type(byte_budget) is int
        and 0 <= byte_budget <= 1048576
        and type(source) is type(draft) is np.ndarray
        and source.dtype == draft.dtype == np.uint8
        and source.shape == draft.shape
        and source.ndim == 3
        and source.shape[2] == 3
        and 0 < source.size <= 3 * 1048576
    ):
        raise ResearchGitError("invalid RGB inputs or byte budget")
    if interest is not None:
        if not (
            type(interest) is np.ndarray
            and interest.shape == source.shape[:2]
            and interest.dtype.kind in "buif"
            and interest.min() >= 0
            and interest.max() <= 1
        ):
            raise ResearchGitError("expected normalized interest")
        interest = interest.astype(float)

    spec = program["geometry"]
    specs = geometry._compile(spec)
    levels = _levels(specs)
    options = {}
    data = {}
    limit = min(1024, byte_budget // 40)
    if limit:
        d = draft.astype(float)
        diff = source - d
        terms = np.concatenate(
            [
                diff,
                2 * (diff * d).sum(axis=2, keepdims=True),
                d,
                (d * d).sum(axis=2, keepdims=True),
            ],
            axis=2,
        )
        for j, tile in enumerate(specs):
            results = geometry._candidates(
                tile, spec["layers"][j], spec["focus"], terms, interest, limit
            )
            if results is None:
                continue
            score, gain, colors, costs, xs, ys, _ = results
            depth = levels.index(tile[:4])
            data[j] = (gain, colors, costs, xs, ys, depth)
            for i in range(len(score)):
                cost = int(costs[i])
                if cost <= byte_budget:
                    cell = (depth, int(xs[i]), int(ys[i]))
                    options.setdefault(cell, []).append(
                        (float(score[i]) * cost, cost, (j, i))
                    )

    cells, parents = _forest(levels, options)
    kept = _cut([options[c] for c in cells], parents, byte_budget)
    paths, selected = [], []
    for j, i in kept:
        gain, colors, costs, xs, ys, depth = data[j]
        x, y = int(xs[i]), int(ys[i])
        points = " ".join(f"{x+a} {y+b}" for a, b in specs[j][4])
        color = colors[i].tobytes().hex()
        path = f'<path id="r{900000+len(paths)}" fill="#{color}" d="M{points}Z"/>'
        if len(path) != costs[i]:
            raise ResearchGitError("invalid serialized path cost")
        paths.append(path)
        selected.append(
            dict(layer=j, level=depth, x=x, y=y, gain=float(gain[i]), bytes=len(path))
        )
    svg = "".join(paths)
    if len(svg) > byte_budget:
        raise ResearchGitError("hierarchical fit exceeded budget")

    def pin(arr):
        return "sha256:" + sha256(arr.tobytes()).hexdigest()

    result = dict(
        protocol_kind="xscientist.vector-hierarchy-fit.v1",
        design_hash=expected_design_hash,
        width=source.shape[1],
        height=source.shape[0],
        source_hash=pin(source),
        draft_hash=pin(draft),
        interest_hash=pin(interest) if interest is not None else None,
        levels=locked["levels"],
        cells=len(cells),
        nested=sum(p is not None for p in parents),
        byte_budget=byte_budget,
        bytes=len(svg),
        paths=svg,
        selected=selected,
        scientific_promotion_allowed=False,
    )
    return dict(result, report_hash=digest(result))
