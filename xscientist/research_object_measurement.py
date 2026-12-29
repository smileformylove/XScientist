"""Retrospective localization measurements against held-out object masks."""

from __future__ import annotations

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest

from .research_git import ResearchGitError
from .research_object_edit import (
    _MAX_PIXELS,
    _checked_scene,
    _identity,
    _np,
    _pixels,
    _render,
    _sha,
    apply_object_edit,
)
from .research_transfer_evaluation import _HASH, _valid


def object_reference_hash(source_hash, reference):
    """Bind an independent native boolean instance annotation to a source."""
    np = _np()
    if not (
        _valid(source_hash, _HASH)
        and type(reference) is np.ndarray
        and reference.dtype == np.bool_
        and reference.ndim == 2
        and 0 < reference.size <= _MAX_PIXELS
        and reference.any()
    ):
        raise ResearchGitError(
            "expected source hash and nonempty boolean instance mask"
        )
    return digest(
        dict(
            protocol_kind="xscientist.object-reference.v1",
            source_hash=source_hash,
            shape=list(reference.shape),
            mask_hash=_sha(np.packbits(reference).tobytes()),
        )
    )


def measure_object_edit(
    scene,
    op,
    *,
    masks,
    render,
    expected_report_hash,
    reference,
    expected_reference_hash,
):
    """Replay a successful frozen edit and compare all changed pixels to its reference.

    The caller must independently pin the source/reference pairing and prior
    edit report, and keep annotations out of planning, segmentation and editing.
    Only previously successful edits can be measured here. Retain unmatched
    instances, failed edits and failed replays in the full evaluation denominator.
    Coverage is the fraction of the full reference mask touched by the edit.
    """
    np = _np()
    if not (
        type(op) is dict
        and _valid(op.get("edit_hash"), _HASH)
        and _valid(expected_report_hash, _HASH)
        and _valid(expected_reference_hash, _HASH)
    ):
        raise ResearchGitError("expected pinned edit, report and reference")
    info = _checked_scene(scene, op.get("scene_hash"))
    shape = (info["height"], info["width"])
    source_hash = scene["source_hash"]
    if (
        object_reference_hash(source_hash, reference) != expected_reference_hash
        or reference.shape != shape
        or type(masks) is not dict
        or any(
            type(mask) is np.ndarray and np.may_share_memory(mask, reference)
            for mask in masks.values()
        )
    ):
        raise ResearchGitError("expected independent source-matched reference")
    renderer = _identity(render)
    frames = []

    def replay(svg):
        frame = _render(render, svg, shape)
        if _identity(render) != renderer:
            raise ResearchGitError("renderer changed")
        frames.append(frame)
        return frame

    replay.renderer_hash = renderer
    report = apply_object_edit(
        scene, op, masks=masks, render=replay, expected_edit_hash=op["edit_hash"]
    )
    if (
        report["report_hash"] != expected_report_hash
        or len(frames) != 2
        or _pixels(frames[0]) != scene["pixel_hash"]
        or _pixels(frames[1]) != report["pixel_hash"]
        or _identity(render) != renderer
        or object_reference_hash(source_hash, reference) != expected_reference_hash
    ):
        raise ResearchGitError("edit report, rendering or reference changed")
    changed = np.any(frames[0] != frames[1], axis=2)
    count = int(changed.sum())
    if not count or count != report["changed_pixels"]:
        raise ResearchGitError("inconsistent edit size")
    inside = int((changed & reference).sum())
    size = int(reference.sum())
    result = dict(
        protocol_kind="xscientist.object-measurement.v1",
        source_hash=source_hash,
        scene_hash=scene["scene_hash"],
        view_id=report["view_id"],
        edit_hash=report["edit_hash"],
        edit_report_hash=expected_report_hash,
        renderer_hash=renderer,
        reference_hash=expected_reference_hash,
        changed_pixels=count,
        reference_pixels=size,
        inside=inside,
        outside=count - inside,
        precision=inside / count,
        coverage=inside / size,
        iou=inside / (count + size - inside),
        scientific_promotion_allowed=False,
    )
    return dict(result, measurement_hash=digest(result))
