"""Opt-in rounding correction for float32 detectors at image boundaries."""

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest

from .research_git import ResearchGitError
from .research_transfer_evaluation import _HASH, _valid
from .research_visual_measurement import _MAX_PIXELS
from .research_visual_semantics import _detect


def float32_boundary_detector(detector):
    """Snap x2/y2 overshoots of at most one upward float32 ULP.

    The wrapped detector keeps its own outputs. Pin the adapter's identity
    before evaluating the entire cohort, including controls and references.
    """
    original = getattr(detector, "detector_hash", None)
    if not callable(detector) or not _valid(original, _HASH):
        raise ResearchGitError("expected an identified visual detector")
    identity = digest(["xscientist.float32-boundary-detector.v1", original])

    def check_identity():
        if (
            getattr(detector, "detector_hash", None) != original
            or getattr(adapted, "detector_hash", None) != identity
        ):
            raise ResearchGitError("detector identity changed")

    def adjust(image):
        size = image.size
        if len(size) != 2 or not all(
            type(n) is int and 0 < n <= _MAX_PIXELS for n in size
        ):
            raise ResearchGitError("expected positive integer image dimensions")
        rows = detector(image)
        if image.size != size:
            raise ResearchGitError("detector changed image dimensions")
        if type(rows) is not list or len(rows) > 1000:
            return rows  # Let _detect apply its usual validation.
        result = []
        for row in rows:
            box = row.get("box") if type(row) is dict else None
            if type(box) is list and len(box) == 4:
                box = box.copy()
                for i, edge in enumerate(size, 2):
                    # Binary32 uses 24 significant bits including the leading 1.
                    upper = edge + 2.0 ** (edge.bit_length() - 24)
                    if type(box[i]) in (int, float) and edge < box[i] <= upper:
                        box[i] = edge
                row = dict(row, box=box)
            result.append(row)
        return result

    def adapted(image):
        check_identity()
        rows = _detect(adjust, image)
        check_identity()
        return rows

    adapted.detector_hash = identity
    return adapted
