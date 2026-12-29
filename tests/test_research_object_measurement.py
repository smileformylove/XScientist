"""Post-edit measurement retains independent masks and pinned edit evidence."""

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from tests.test_research_object_edit import SOURCE, Render, apply, lock, scene
from xscientist.research_git import ResearchGitError
from xscientist.research_object_measurement import (
    measure_object_edit,
    object_reference_hash,
)

np = pytest.importorskip("numpy")


@pytest.fixture
def case():
    mask = np.zeros((12, 20), bool)
    mask[1:10, 1:12] = True
    masks = {"cat-1": mask}
    s = scene(masks)
    op = lock(s)
    edit = apply(s, masks, op=op)
    ref = np.zeros_like(mask)
    ref[1:5, 1:6] = True
    return (
        s,
        op,
        dict(
            masks=masks,
            render=Render(),
            expected_report_hash=edit["report_hash"],
            reference=ref,
            expected_reference_hash=object_reference_hash(SOURCE, ref),
        ),
    )


def test_independent_measurement_counts_all_pixels(case):
    s, op, args = case
    result = measure_object_edit(s, op, **args)
    assert args["render"].calls == 2
    assert result["inside"] == 12 and result["outside"] == 18
    assert result["changed_pixels"] == 30 and result["reference_pixels"] == 20
    assert result["precision"] == 12 / 30 and result["coverage"] == 12 / 20
    assert result["iou"] == 12 / 38
    assert result["edit_report_hash"] == args["expected_report_hash"]
    assert not result["scientific_promotion_allowed"]
    assert result["measurement_hash"] == digest(
        {k: v for k, v in result.items() if k != "measurement_hash"}
    )
    assert result == measure_object_edit(s, op, **args)


def test_no_overlap_still_reported(case):
    s, op, args = case
    ref = np.zeros_like(args["reference"])
    ref[0, 0] = True
    args.update(
        reference=ref, expected_reference_hash=object_reference_hash(SOURCE, ref)
    )
    out = measure_object_edit(s, op, **args)
    assert out["precision"] == out["coverage"] == out["iou"] == 0
    assert out["outside"] == out["changed_pixels"]


@pytest.mark.parametrize(
    "fault",
    [
        "source",
        "reference",
        "shape",
        "alias",
        "report",
        "edit",
        "renderer",
        "scene",
        "masks",
    ],
)
def test_reject_substitution(case, fault):
    s, op, args = case
    ref = args["reference"]
    if fault == "source":
        args["expected_reference_hash"] = object_reference_hash(digest("other"), ref)
    elif fault == "reference":
        ref[0, 0] = True
    elif fault == "shape":
        args.update(
            reference=ref.T,
            expected_reference_hash=object_reference_hash(SOURCE, ref.T),
        )
    elif fault == "alias":
        alias = args["masks"]["cat-1"].view()
        args.update(
            reference=alias,
            expected_reference_hash=object_reference_hash(SOURCE, alias),
        )
    elif fault == "report":
        args["expected_report_hash"] = digest("other")
    elif fault == "edit":
        op = lock(s, color=None)
    elif fault == "renderer":
        args["render"].renderer_hash = digest("other")
    elif fault == "scene":
        s["source_hash"] = digest("other")
    elif fault == "masks":
        args["masks"]["cat-1"][1, 1] = False
    with pytest.raises(ResearchGitError):
        measure_object_edit(s, op, **args)


@pytest.mark.parametrize("fault", ["reference", "edited", "base", "pin"])
def test_reject_drift_during_replay(case, fault):
    s, op, args = case

    def render(svg):
        image = Render()(svg)
        if fault == "reference":
            args["reference"][0, 0] = True
        if fault == "pin":
            render.renderer_hash = digest("replacement")
        if (fault == "edited" and svg != s["svg"]) or (
            fault == "base" and svg == s["svg"]
        ):
            image[1, 1, 0] ^= 1
        return image

    render.renderer_hash = Render.renderer_hash
    args["render"] = render
    with pytest.raises(ResearchGitError):
        measure_object_edit(s, op, **args)


@pytest.mark.parametrize(
    "bad", [None, np.zeros((3, 4), bool), np.ones(12, bool), np.ones((3, 4), np.uint8)]
)
def test_reference_contract(bad):
    with pytest.raises(ResearchGitError):
        object_reference_hash(SOURCE, bad)


def test_source_and_dimensions_committed():
    a = np.ones((2, 6), bool)
    assert object_reference_hash(SOURCE, a) != object_reference_hash(
        SOURCE, a.reshape((3, 4))
    )
    with pytest.raises(ResearchGitError):
        object_reference_hash(None, a)
