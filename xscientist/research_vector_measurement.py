"""Measure marginal path values from sparse, host-rendered alpha footprints."""

from __future__ import annotations

from .research_git import ResearchGitError
from .research_transfer_evaluation import _fields


def _color(value):
    if not (
        type(value) in (tuple, list)
        and len(value) == 3
        and all(type(v) is int and 0 <= v <= 255 for v in value)
    ):
        raise ResearchGitError("expected three RGB bytes")
    return value


def _paints(layers, size, np):
    visits = 0
    for layer in layers:
        _fields(layer, "bytes", "indices", "opacity", "rgb")
        cost, loc, alpha = layer["bytes"], layer["indices"], layer["opacity"]
        if not (
            type(cost) is int
            and 0 < cost <= 2**24
            and type(loc) is np.ndarray
            and type(alpha) is np.ndarray
            and loc.ndim == 1
            and loc.dtype.kind in "iu"
            and alpha.shape == loc.shape
            and alpha.dtype.kind in "buif"
        ):
            raise ResearchGitError("expected sparse path footprint and byte cost")
        visits += loc.size
        if visits > 4 * 1048576:
            raise ResearchGitError("too many path samples")
        if loc.size and not (
            0 <= int(loc[0])
            and int(loc[-1]) < size
            and (loc[1:] > loc[:-1]).all()
            and 0 < alpha.min()
            and alpha.max() <= 1
        ):
            raise ResearchGitError(
                "expected sorted unique pixels with opacity in (0,1]"
            )
        yield cost, loc, alpha.astype(np.float64, copy=False), _color(layer["rgb"])


def measure_vector_paths(
    *, source, draft, background, paths, details=None, interest=None, edges=None
):
    """Build one allocation group per existing path, then per proposed detail.

    Supply RGB8 source and full draft, a solid RGB background and the paths
    in paint order. Each path has bytes, rgb (three integers), indices (sorted
    flat pixel indices) and opacity (positive normalized coverage at each
    index). The last two are 1-D NumPy arrays. Optional maps use [0, 1].
    Provide independent additions in details, using the same path format.

    Gains estimate RGB squared error saved over omission under source-over
    compositing. A deletion keeps later paints, an addition sits above the
    full draft. Renderer rounding, refitting and interactions among decisions
    require a separate measurement of the assembled, delivered file.
    """
    try:
        import numpy as np
    except ImportError:
        raise ResearchGitError("NumPy is required for path measurements") from None

    if details is None:
        details = []
    if not (
        type(paths) is list
        and type(details) is list
        and len(paths) + len(details) <= 8192
        and type(source) is np.ndarray
        and type(draft) is np.ndarray
        and source.shape == draft.shape
        and source.dtype == draft.dtype == np.uint8
        and source.ndim == 3
        and source.shape[2] == 3
        and 0 < source.size <= 3 * 1048576
    ):
        raise ResearchGitError("invalid path count or RGB input")
    h, w = source.shape[:2]

    def field(values):
        if values is None:
            return np.zeros(w * h)
        if not (
            type(values) is np.ndarray
            and values.dtype.kind in "buif"
            and values.shape == (h, w)
            and 0 <= values.min()
            and values.max() <= 1
        ):
            raise ResearchGitError("expected normalized image map")
        return values.ravel()

    base = draft.reshape(-1, 3)
    residual = source.reshape(-1, 3).astype(float) - base
    y, x = np.indices((h, w))
    fields = np.column_stack(
        [
            np.square(residual / 255).mean(1),
            field(edges),
            field(interest),
            x.ravel() / w,
            y.ravel() / h,
        ]
    )

    def group(cost, loc, a, gain, hidden, detail):
        error, edge, focus, x, y = fields[loc].mean(0) if loc.size else (0,) * 5
        return [
            dict(
                bytes=cost,
                gain=float(gain),
                area=float(a.sum()),
                error=float(error) ** 0.5,
                edge=float(edge),
                focus=float(focus),
                x=float(x),
                y=float(y),
                hidden=float(np.clip(hidden, 0, 1)) if loc.size else 1.0,
                detail=detail,
                fidelity=1.0,
            )
        ]

    canvas = np.broadcast_to(_color(background), base.shape).astype(float)
    paints = _paints(paths + details, w * h, np)
    changes = []
    for _ in paths:
        cost, loc, a, color = next(paints)
        diff = (color - canvas[loc]) * a[:, None]
        canvas[loc] += diff
        changes.append((cost, loc, a, diff))

    # Dropping an earlier paint changes only the fraction that survives all
    # later paints. A completely hidden path has zero marginal gain.
    visibility = np.ones(w * h)
    groups = []
    for cost, loc, a, diff in reversed(changes):
        weight = visibility[loc]
        delta = diff * weight[:, None]
        gain = np.sum(delta * (delta + 2 * residual[loc]))
        hidden = 1 - (weight @ a) / a.sum() if loc.size else 1
        groups.append(group(cost, loc, a, gain, hidden, 0))
        visibility[loc] *= 1 - a
    groups.reverse()
    for cost, loc, a, color in paints:
        delta = (color - base[loc].astype(float)) * a[:, None]
        gain = np.sum(delta * (2 * residual[loc] - delta))
        groups.append(group(cost, loc, a, gain, 0, 1))
    return groups
