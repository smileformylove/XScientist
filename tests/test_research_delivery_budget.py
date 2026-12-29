"""Exercise final delivery using genuine single-model and consensus receipts."""

from copy import deepcopy
from hashlib import sha256
import json

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from tests.test_research_micro_repair import _pin, _trial
from xscientist.research_delivery_budget import lock_delivery_budget, select_delivery
from xscientist.research_git import ResearchGitError
from xscientist.research_micro_repair import run_micro_repair
from xscientist.research_semantic_svg import encode_semantic_svg
from xscientist.research_visual_consensus import (
    evaluate_visual_consensus,
    lock_visual_consensus,
)

Image = pytest.importorskip("PIL.Image")


def _case(tmp_path, *, growth=0, extra=0, drop_label=False, empty=False, failed=False):
    args = _trial(tmp_path, spill=failed)
    pins = args["expected_hashes"]
    images = args["images"]
    # Recoverable lost book on an intentionally imperfect fallback.
    with Image.new("RGB", (24, 20), (200, 180, 230)) as baseline:
        baseline.save(images["baseline"])
    pins["baseline"] = _pin(images["baseline"])
    if empty:

        def no_anchors(image):
            return []

        no_anchors.detector_hash = digest("empty")
        args["detector"] = no_anchors
    micro = run_micro_repair(**args)

    def other(image):
        return args["detector"](image)

    other.detector_hash = digest("secondary")
    detectors = [args["detector"], other]
    policy = lock_delivery_budget(max_repair_growth=growth)

    def lock(size):
        return lock_visual_consensus(
            source_hash=pins["source"],
            baseline_hash=pins["baseline"],
            detectors=detectors,
            db_per_kib=policy["db_per_kib"],
            baseline_bytes=size,
        )

    def gate(protocol, file, size):
        return evaluate_visual_consensus(
            protocol,
            dict(images, candidate=str(file)),
            detectors=detectors,
            expected_protocol_hash=protocol["protocol_hash"],
            candidate_hash=_pin(file),
            candidate_bytes=size,
        )

    def svg(objects, n=1):
        raw = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="24" height="20" fill-rule="evenodd">'
            + '<path fill="#123" d="M0 0H24V20H0Z"/>' * n
            + "</svg>"
        )
        return encode_semantic_svg(raw, objects, byte_cap=65536)

    draft = images["candidate"]
    view = gate(lock(1), draft, 1)["objects"]
    ref = svg(view["baseline"])
    protocol = lock(len(ref))

    def offer(file, labels, n):
        code = svg(labels, n)
        return dict(
            svg=code,
            ssim=0.75,
            image_hash=_pin(file),
            gate=gate(protocol, file, len(code)),
        )

    result = dict(
        policy=policy,
        expected_policy_hash=policy["policy_hash"],
        protocol=protocol,
        expected_protocol_hash=protocol["protocol_hash"],
        micro=micro,
        baseline=dict(svg=ref, ssim=0.7, image_hash=pins["baseline"]),
        draft=offer(draft, view["candidate"], 1),
    )
    if micro["accepted"]:
        file = tmp_path / (str(micro["selected_attempt"]) + ".png")
        labels = gate(protocol, file, 1)["objects"]["candidate"]
        result["repair"] = offer(file, [] if drop_label else labels, 1 + extra)
    return result


def test_valid_repair_replayed_with_same_consensus_protocol(tmp_path):
    args = _case(tmp_path)
    original = deepcopy(args)
    result = select_delivery(**args)
    assert args == original
    assert result == select_delivery(**json.loads(json.dumps(args)))
    assert "lost_match" in result["choices"]["draft"]["reasons"]
    assert result["selected"] == "repair"
    assert result["selected_hash"] == args["micro"]["selected_hash"]
    assert result["bytes"] == len(args["repair"]["svg"].encode("ascii"))
    assert (
        result["svg_hash"]
        == "sha256:" + sha256(args["repair"]["svg"].encode("ascii")).hexdigest()
    )
    assert result["report_hash"] == digest(
        {k: v for k, v in result.items() if k != "report_hash"}
    )
    assert not result["scientific_promotion_allowed"]


def test_final_byte_cap_covers_metadata_overlays_and_repairs(tmp_path):
    args = _case(tmp_path, extra=1)
    assert args["repair"]["gate"]["selected"] == "candidate"
    result = select_delivery(**args)
    assert result["selected"] == "baseline"
    assert result["choices"]["repair"]["reasons"] == ["repair_growth"]
    assert result["repair_cap"] == len(args["baseline"]["svg"])
    changed = lock_delivery_budget(max_repair_growth=100)
    args.update(policy=changed, expected_policy_hash=changed["policy_hash"])
    assert select_delivery(**args)["selected"] == "repair"
    tight = lock_delivery_budget(byte_cap=result["bytes"], max_repair_growth=100)
    args.update(policy=tight, expected_policy_hash=tight["policy_hash"])
    assert select_delivery(**args)["choices"]["repair"]["reasons"] == ["byte_cap"]


def test_labeled_baseline_cannot_lose_views_after_serialization(tmp_path):
    args = _case(tmp_path, drop_label=True)
    assert args["repair"]["gate"]["selected"] == "candidate"
    report = select_delivery(**args)
    assert report["selected"] == "baseline"
    assert "lost_view" in report["choices"]["repair"]["reasons"]


def test_ssim_can_rule_out_an_otherwise_profitable_repair(tmp_path):
    args = _case(tmp_path)
    args["repair"]["ssim"] = -1
    result = select_delivery(**args)
    assert result["selected"] == "baseline"
    assert result["choices"]["repair"]["reasons"] == ["nonpositive_joint_gain"]


def test_original_competes_and_bad_repair_is_not_delivered(tmp_path):
    args = _case(tmp_path, empty=True)
    assert not args["micro"]["accepted"]
    assert select_delivery(**args)["selected"] == "draft"
    args.pop("micro")
    assert select_delivery(**args)["selected"] == "draft"
    args = _case(tmp_path, failed=True)
    assert not args["micro"]["accepted"] and args["micro"]["attempts"]
    assert select_delivery(**args)["selected"] == "baseline"


@pytest.mark.parametrize(
    "field",
    [
        "pin",
        "micro",
        "new_pin",
        "repair",
        "policy",
        "image",
        "svg",
        "nan",
        "extra",
        "gate",
        "source",
        "label",
        "budget",
    ],
)
def test_invalid_or_unbound_inputs_are_rejected(tmp_path, field):
    args = _case(tmp_path)
    if field == "pin":
        args["expected_protocol_hash"] = digest("untrusted")
    elif field == "micro":
        args["micro"]["accepted"] = False
    elif field == "new_pin":
        args["expected_policy_hash"] = digest("other")
    elif field == "repair":
        args.pop("repair")
    elif field == "policy":
        args["policy"]["ssim_weight"] = 0
    elif field == "image":
        args["draft"]["image_hash"] = args["repair"]["image_hash"]
    elif field == "svg":
        args["repair"]["svg"] = args["draft"]["svg"]
    elif field == "nan":
        args["repair"]["ssim"] = float("nan")
    elif field == "extra":
        args["repair"]["truth"] = "cat"
    elif field == "gate":
        g = args["draft"]["gate"]
        g.update(selected="candidate", reasons=[], selected_hash=g["candidate_hash"])
        g.pop("report_hash")
        g["report_hash"] = digest(g)
    elif field == "source":
        args["micro"]["request"]["image_hashes"]["source"] = digest("other")
        args["micro"].pop("report_hash")
        args["micro"]["report_hash"] = digest(args["micro"])
    elif field == "label":
        args["repair"]["svg"] = args["repair"]["svg"].replace("book", "goat")
    else:
        tiny = lock_delivery_budget(byte_cap=10)
        args.update(policy=tiny, expected_policy_hash=tiny["policy_hash"])
    with pytest.raises(ResearchGitError):
        select_delivery(**args)


@pytest.mark.parametrize(
    "opts",
    [
        dict(byte_cap=True),
        dict(byte_cap=2**20 + 1),
        dict(byte_cap=0),
        dict(ssim_weight=-1),
        dict(ssim_weight=float("inf")),
        dict(db_per_kib=False),
        dict(max_repair_growth=-1),
        dict(max_repair_growth=65537),
    ],
)
def test_invalid_budget_parameters(opts):
    with pytest.raises(ResearchGitError):
        lock_delivery_budget(**opts)
