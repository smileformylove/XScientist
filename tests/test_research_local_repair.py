"""Local repair uses measured image evidence and preserves non-target objects."""

import hashlib
import json
from pathlib import Path

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from xscientist.research_git import ResearchGitError
from xscientist.research_local_repair import run_local_repair

Image = pytest.importorskip("PIL.Image")


def _hash(path):
    return "sha256:" + hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _fixture(tmp_path, *, candidate=0, baseline=200, repaired=190, outside=False):
    paths = {}
    for role, value in (
        ("source", 210),
        ("baseline", baseline),
        ("candidate", candidate),
        ("repair", repaired),
    ):
        path = tmp_path / (role + ".png")
        image = Image.new("RGB", (10, 8), (80, 80, 80))
        image.paste((value, 40, 60), (0, 0, 3, 3))
        if role == "source":
            image.putpixel((9, 7), (81, 80, 80))
        if outside and role == "repair":
            image.putpixel((9, 7), (80, 80, 81))
        image.save(path)
        paths[role] = str(path)
    output = paths.pop("repair")
    artifact = tmp_path / "repair.svg"
    artifact.write_bytes(b"<svg/>")

    def detect(image):
        x = image.getpixel((0, 0))[0]
        rows = []
        if x > 50 and x != 205:
            rows.append(dict(label="dog", box=[0.2, 0.1, 2.6, 3], confidence=0.9))
        elif x == 1:
            rows.append(dict(label="dog", box=[6, 1, 9, 4], confidence=0.9))
        if x != 180:
            rows.append(dict(label="cat", box=[5, 3, 9, 7], confidence=0.75))
        return rows

    def repair(request):
        return dict(
            request_hash=request["request_hash"],
            image=output,
            image_hash=_hash(output),
            artifact=str(artifact),
            artifact_hash=_hash(artifact),
        )

    detect.detector_hash = digest("detector")
    return dict(
        images=paths,
        expected_hashes={k: _hash(p) for k, p in paths.items()},
        detector=detect,
        repair=repair,
        padding=0,
    )


@pytest.mark.parametrize("value,status", [(0, "undetected"), (1, "spatial_mismatch")])
def test_measured_recovery_and_pinned_local_request(tmp_path, value, status):
    args = _fixture(tmp_path, candidate=value)
    calls = []

    def host(request):
        calls.append(request)
        receipt = args["repair"](request)
        request["targets"].clear()
        return receipt

    report = run_local_repair(**dict(args, repair=host))
    assert report["accepted"] and report["selected"] == "repair"
    assert report["selected_hash"] == _hash(tmp_path / "repair.png")
    assert report["recovered"] == 1 and report["lost"] == 0
    assert len(calls) == 1 and report["before"]["candidate_matches"] == 1
    assert report["after"]["candidate_matches"] == 2
    assert report["metrics"]["changed_pixels"] == 9
    assert report["metrics"]["outside_pixels"] == 0
    assert report["metrics"]["psnr_delta_db"] > 0
    assert str(tmp_path) not in json.dumps(report)
    assert report.pop("report_hash") == digest(report)
    request = report["request"]
    assert request.pop("request_hash") == digest(request)
    assert request["targets"] == [
        dict(
            part="object0",
            label="dog",
            status=status,
            box=[0, 0, 3, 3],
            source_box=[0.2, 0.1, 2.6, 3],
        )
    ]


@pytest.mark.parametrize(
    "setup,policy,reason",
    [
        (dict(repaired=180), {}, "lost_match"),
        (dict(repaired=20), {}, "incomplete_recovery"),
        (dict(repaired=0), {}, "unchanged_target"),
        (dict(outside=True), {}, "outside_region"),
        (dict(candidate=205, repaired=51), {}, "quality_loss"),
        ({}, dict(byte_budget=3), "byte_budget"),
    ],
)
def test_rejection_preserves_candidate(tmp_path, setup, policy, reason):
    args = _fixture(tmp_path, **setup)
    report = run_local_repair(**args, **policy)
    assert not report["accepted"] and reason in report["reasons"]
    assert report["selected"] == "candidate"
    assert report["selected_hash"] == args["expected_hashes"]["candidate"]


def test_no_target_no_dispatch(tmp_path):
    for setup, policy, reason in [
        (dict(candidate=200), {}, "no_repair_targets"),
        (dict(baseline=0), {}, "no_repair_targets"),
        ({}, dict(min_confidence=0.95), "no_source_anchors"),
        ({}, dict(max_region_fraction=0.1), "region_budget"),
    ]:
        args = _fixture(tmp_path, **setup)
        args["repair"] = lambda _: pytest.fail("unnecessary repair")
        report = run_local_repair(**args, **policy)
        assert report["reasons"] == [reason] and not report["accepted"]


def test_repair_budget_counts_overlapping_regions_once_and_limits_dispatch(tmp_path):
    args = _fixture(tmp_path)
    original = args["detector"]

    def detect(image):
        rows = original(image)
        if image.getpixel((0, 0))[0]:
            rows.append(dict(label="ball", box=[1, 0, 4, 3], confidence=0.85))
        return rows

    detect.detector_hash = digest("two overlapping anchors")
    args.update(detector=detect, max_region_fraction=12 / 80)
    both = run_local_repair(**args)
    assert both["accepted"] and both["recovered"] == 2
    assert [t["label"] for t in both["request"]["targets"]] == ["dog", "ball"]
    one = run_local_repair(**args, max_targets=1)
    assert [t["label"] for t in one["request"]["targets"]] == ["dog"]


def test_reject_copied_photo_and_raster_substitution(tmp_path):
    args = _fixture(tmp_path)

    def copy(request):
        return dict(
            args["repair"](request),
            image=args["images"]["source"],
            image_hash=args["expected_hashes"]["source"],
        )

    def substitute(request):
        receipt = args["repair"](request)
        return dict(
            receipt, artifact=receipt["image"], artifact_hash=receipt["image_hash"]
        )

    assert "source_copy" in run_local_repair(**dict(args, repair=copy))["reasons"]
    result = run_local_repair(**dict(args, repair=substitute))
    assert result["reasons"] == ["invalid_artifact"]


def test_locked_detector_and_no_annotation_input(tmp_path):
    args = _fixture(tmp_path)
    with pytest.raises(ResearchGitError):
        run_local_repair(**dict(args, images=dict(args["images"], targets=[])))

    def changed(request):
        args["detector"].detector_hash = digest("other model")
        return args["repair"](request)

    with pytest.raises(ResearchGitError, match="detector changed"):
        run_local_repair(**dict(args, repair=changed))


@pytest.mark.parametrize(
    "field", ["request_hash", "image_hash", "artifact_hash", "unexpected"]
)
def test_receipt_tampering_or_reported_success_cannot_override_measurement(
    tmp_path, field
):
    args = _fixture(tmp_path)

    def forge(request):
        return {**args["repair"](request), field: digest("other")}

    result = run_local_repair(**dict(args, repair=forge))
    assert not result["accepted"] and result["selected"] == "candidate"


def test_host_failure_and_pinned_inputs(tmp_path):
    args = _fixture(tmp_path)

    def broken(request):
        raise RuntimeError("private")

    report = run_local_repair(**dict(args, repair=broken))
    assert report["reasons"] == ["repair_failed"] and "private" not in json.dumps(
        report
    )

    def swap(request):
        Path(args["images"]["candidate"]).write_bytes(b"bad")
        return None

    with pytest.raises(ResearchGitError):
        run_local_repair(**dict(args, repair=swap))
    with pytest.raises(ResearchGitError):
        run_local_repair(**args)


@pytest.mark.parametrize("role", ["source", "baseline", "candidate"])
@pytest.mark.parametrize("candidate", [202, 0])
def test_detector_cannot_replace_input_on_skip_or_recovery(tmp_path, role, candidate):
    args = _fixture(tmp_path, candidate=candidate)
    detect = args["detector"]

    def replace(image):
        if image.getpixel((0, 0))[0] == (candidate or 190):
            Path(args["images"][role]).write_bytes(b"replacement")
        return detect(image)

    replace.detector_hash = detect.detector_hash
    with pytest.raises(ResearchGitError, match="hash mismatch"):
        run_local_repair(**dict(args, detector=replace))


@pytest.mark.parametrize(
    "key, reason", [("artifact", "invalid_artifact"), ("image", "invalid_receipt")]
)
def test_detector_cannot_rewrite_the_receipt_and_outputs(tmp_path, key, reason):
    args = _fixture(tmp_path)
    receipt = {}

    def repair(request):
        receipt.update(args["repair"](request))
        return receipt

    def replace(image):
        if image.getpixel((0, 0))[0] == 190:
            p = Path(receipt[key])
            if key == "image":
                args_image = Path(args["images"]["candidate"])
                p.write_bytes(args_image.read_bytes())
            else:
                p.write_bytes(b"<replacement/>")
            receipt[key + "_hash"] = _hash(p)
        return args["detector"](image)

    replace.detector_hash = args["detector"].detector_hash
    result = run_local_repair(**dict(args, detector=replace, repair=repair))
    assert result["reasons"] == [reason]
    assert not result["accepted"] and result["selected"] == "candidate"
    assert result["selected_hash"] == args["expected_hashes"]["candidate"]
    assert result["after"] is None and result["metrics"] == {}
    assert not {"artifact_hash", "repair_hash"}.intersection(result)
