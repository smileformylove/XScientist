"""Check part evidence before rewarding a better photo reconstruction score.

The host measures PSNR against the same native-resolution RGB8 source and MAE
between the candidate and a single-part edit in the same view. Part presence
and standalone execution require independent inspection. Content hashes bind
these receipts to a comparison. They cannot authenticate the measurements.
"""

from __future__ import annotations

from copy import deepcopy

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest

from .research_git import ResearchGitError
from .research_transfer_evaluation import _HASH, _NAME, _distinct, _fields, _valid

_PROTOCOL = "xscientist.research-visual-review-protocol.v1"
_IMAGES = ("source_hash", "baseline_hash", "candidate_hash")
_PSNR = ("baseline_psnr_db", "candidate_psnr_db")
_EDIT = ("edit_hash", "part_mae", "control_mae")
_BOXES = ("part_box", "control_box")


def _number(value, maximum):
    return type(value) in (int, float) and 0 <= value <= maximum


def _check_boxes(row, size=None):
    """Require equal-area disjoint pixel boxes with exclusive right and bottom."""
    width, height = size or (2**53 - 1, 2**53 - 1)
    for key in _BOXES:
        box = row[key]
        if not (
            type(box) is list
            and len(box) == 4
            and all(type(x) is int for x in box)
            and 0 <= box[0] < box[2] <= width
            and 0 <= box[1] < box[3] <= height
        ):
            raise ResearchGitError("invalid visual region bounds")
    x, y, r, b = row["part_box"]
    u, v, s, t = row["control_box"]
    if (r - x) * (b - y) != (s - u) * (t - v) or (
        max(x, u) < min(r, s) and max(y, v) < min(b, t)
    ):
        raise ResearchGitError("expected disjoint visual regions with equal area")


def lock_visual_review(spec):
    """Pin the source, both renders, required object IDs and edit thresholds."""
    extra = ("regions",) if type(spec) is dict and "regions" in spec else ()
    _fields(spec, *_IMAGES, "required_parts", "min_part_mae", "max_control_mae", *extra)
    images = [spec[k] for k in _IMAGES]
    parts = spec["required_parts"]
    minimum, maximum = spec["min_part_mae"], spec["max_control_mae"]
    if not _distinct(images, _HASH):
        raise ResearchGitError("expected distinct visual source and render hashes")
    if not parts or not _distinct(parts, _NAME):
        raise ResearchGitError("expected distinct required part IDs")
    if not (_number(minimum, 255) and _number(maximum, 255) and maximum < minimum):
        raise ResearchGitError("expected 0 <= max_control_mae < min_part_mae <= 255")
    if extra:
        regions = spec["regions"]
        _fields(regions, *parts)
        for pair in regions.values():
            _fields(pair, *_BOXES)
            _check_boxes(pair)
    protocol = {
        "protocol_kind": _PROTOCOL,
        "spec": {**deepcopy(spec), "required_parts": sorted(parts)},
    }
    return {**protocol, "protocol_hash": digest(protocol)}


def _part_observations(parts, spec):
    if type(parts) is not list:
        raise ResearchGitError("expected visual part observations")
    required = set(spec["required_parts"])
    used = {spec[k] for k in _IMAGES}
    index = {}
    for row in parts:
        if type(row) is not dict or not _valid(row.get("part"), _NAME):
            raise ResearchGitError("invalid visual part")
        name = row["part"]
        if (
            name not in required
            or name in index
            or type(row.get("present")) is not bool
        ):
            raise ResearchGitError("unexpected, duplicate or unverified visual part")
        if row["present"] and len(row) > 2:
            boxes = _BOXES if "regions" in spec or any(k in row for k in _BOXES) else ()
            _fields(row, "part", "present", *_EDIT, *boxes)
            if boxes:
                _check_boxes(row)
                if "regions" in spec and any(
                    spec["regions"][name][k] != row[k] for k in boxes
                ):
                    raise ResearchGitError("visual edit region mismatch")
            edit = row["edit_hash"]
            if not _valid(edit, _HASH) or edit in used:
                raise ResearchGitError("expected an independent edit hash per part")
            if not all(_number(row[k], 255) for k in ("part_mae", "control_mae")):
                raise ResearchGitError("invalid visual edit MAE")
            used.add(edit)
        else:
            _fields(row, "part", "present")
        index[name] = deepcopy(row)
    return index


def _verified_spec(protocol, expected_protocol_hash):
    _fields(protocol, "protocol_kind", "spec", "protocol_hash")
    locked = lock_visual_review(protocol["spec"])
    if (
        not _valid(expected_protocol_hash, _HASH)
        or protocol != locked
        or locked["protocol_hash"] != expected_protocol_hash
    ):
        raise ResearchGitError("visual review protocol hash mismatch")
    return locked["spec"]


def evaluate_visual_review(protocol, observations, *, expected_protocol_hash):
    """Require standalone execution, part presence and localized edit response.

    Supply a row with part and present for each inspected object. For a present
    object supply edit_hash, part_mae, control_mae and, for pinned regions,
    the matching part_box and control_box. Omit uninspected
    objects and use null for unknown standalone status. A missing test is an
    evidence gap. An explicitly absent required part rejects the candidate.
    """
    spec = _verified_spec(protocol, expected_protocol_hash)
    _fields(observations, *_IMAGES, *_PSNR, "standalone", "parts")
    if any(observations[k] != spec[k] for k in _IMAGES):
        raise ResearchGitError("visual source or render mismatch")
    if not all(_number(observations[k], 2**53 - 1) for k in _PSNR):
        raise ResearchGitError("expected finite nonnegative visual PSNR values")
    standalone = observations["standalone"]
    if standalone is not None and type(standalone) is not bool:
        raise ResearchGitError("expected boolean or null standalone status")

    parts = _part_observations(observations["parts"], spec)
    failures, gaps = [], []
    if standalone is None:
        gaps.append("standalone_unverified")
    elif not standalone:
        failures.append("not_standalone")
    for name in spec["required_parts"]:
        part = parts.get(name)
        if part is None:
            gaps.append(f"unverified_part:{name}")
        elif not part["present"]:
            failures.append(f"absent_part:{name}")
        elif "edit_hash" not in part:
            gaps.append(f"unverified_edit:{name}")
        else:
            if part["part_mae"] < spec["min_part_mae"]:
                failures.append(f"insufficient_response:{name}")
            if part["control_mae"] > spec["max_control_mae"]:
                failures.append(f"control_leakage:{name}")

    gain = observations["candidate_psnr_db"] - observations["baseline_psnr_db"]
    if failures:
        decision = "reject"
    elif gaps:
        decision = "needs_evidence"
    elif gain <= 0:
        decision = "retain_baseline"
    else:
        decision = "candidate_for_review"
    report = {
        "protocol_kind": "xscientist.research-visual-review.v1",
        "protocol_hash": expected_protocol_hash,
        "observations": {**observations, "parts": [parts[k] for k in sorted(parts)]},
        "psnr_delta_db": gain,
        "semantic_pass": not failures and not gaps,
        "pixel_semantic_conflict": gain > 0 and bool(failures),
        "reasons": failures + gaps,
        "decision": decision,
    }
    return {**report, "report_hash": digest(report)}
