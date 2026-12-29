"""Exercise detector edge correction without requiring a model or weights."""

import math
from types import SimpleNamespace

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from xscientist.research_detector_adapter import float32_boundary_detector
from xscientist.research_git import ResearchGitError
from xscientist.research_visual_semantics import _detect

IMAGE = SimpleNamespace(size=(500, 512))
RIGHT = 500.0000305175781
BOTTOM = 512.00006103515625


def _detector(rows):
    def detect(image):
        return rows

    detect.detector_hash = digest("fixture")
    return detect


def _hit(x=RIGHT, y=BOTTOM):
    return dict(box=[1, 2, x, y], label="bird", confidence=0.7)


def test_snap_exact_one_ulp_including_power_of_two_and_leave_original_alone():
    cached = [_hit(), _hit(499.99999, 512), _hit(500.000001, 511)]
    original = _detector(cached)
    with pytest.raises(ResearchGitError):
        _detect(original, IMAGE)
    adapted = float32_boundary_detector(original)
    corrected = adapted(IMAGE)
    assert corrected == [_hit(500, 512), _hit(499.99999, 512), _hit(500, 511)]
    assert _detect(adapted, IMAGE) == corrected
    corrected[0]["box"][0] = 20
    corrected[1]["label"] = "other"
    assert cached == [_hit(), _hit(499.99999, 512), _hit(500.000001, 511)]


@pytest.mark.parametrize(
    "hit",
    [
        _hit(math.nextafter(RIGHT, math.inf)),
        _hit(y=math.nextafter(BOTTOM, math.inf)),
        _hit(501),
        _hit(True),
        _hit("500"),
        _hit(math.nan),
        _hit(y=math.inf),
        dict(_hit(), box=[-1e-10, 0, RIGHT, 2]),
        dict(_hit(), box=[0, -1e-10, 2, BOTTOM]),
        dict(_hit(), box=[500, 0, RIGHT, 3]),
        dict(_hit(), box=[2, 0, 1, 4]),
        dict(_hit(), box=[1, 2, RIGHT]),
        dict(_hit(), confidence=1.01),
        dict(_hit(), present=True),
    ],
)
def test_no_relaxation_of_other_detection_rules(hit):
    with pytest.raises(ResearchGitError):
        float32_boundary_detector(_detector([hit]))(IMAGE)


@pytest.mark.parametrize("size", [(True, 512), (500, 512.0), (0, 512), (500, -1)])
def test_require_positive_integer_dimensions(size):
    with pytest.raises(ResearchGitError):
        float32_boundary_detector(_detector([]))(SimpleNamespace(size=size))


def test_bind_policy_and_original_identity_before_and_after_inference():
    with pytest.raises(ResearchGitError):
        float32_boundary_detector(lambda image: [])
    base = _detector([])
    adapted = float32_boundary_detector(base)
    assert adapted.detector_hash != base.detector_hash
    assert adapted.detector_hash == float32_boundary_detector(base).detector_hash
    base.detector_hash = digest("changed")
    assert adapted.detector_hash != float32_boundary_detector(base).detector_hash
    with pytest.raises(ResearchGitError):
        adapted(IMAGE)

    def swap(image):
        swap.detector_hash = digest("replacement")
        return []

    swap.detector_hash = digest("first")
    with pytest.raises(ResearchGitError):
        float32_boundary_detector(swap)(IMAGE)
    wrapped = float32_boundary_detector(base)
    wrapped.detector_hash = base.detector_hash
    with pytest.raises(ResearchGitError):
        wrapped(IMAGE)
