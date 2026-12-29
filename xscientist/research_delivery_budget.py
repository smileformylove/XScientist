"""Select the complete serialized drawing after repair and semantic labeling.

The host renders each final SVG, checks it against its image pin and measures
SSIM on the same native source. Keep those inputs and the consensus reports
for replay. A digest binds the measurements but cannot authenticate a host.
"""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
import math

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest

from .research_git import ResearchGitError
from .research_semantic_svg import read_semantic_svg
from .research_transfer_evaluation import _HASH, _distinct, _fields, _valid
from .research_visual_consensus import _summarize
from .research_visual_review import _number
from .research_visual_semantics import _ROLES


def lock_delivery_budget(
    *, byte_cap=65536, db_per_kib=2 / 64, ssim_weight=10, max_repair_growth=0
):
    """Pin a common size price, SSIM weight and final repair allowance."""
    if not (
        type(byte_cap) is int
        and 0 < byte_cap <= 2**20
        and type(max_repair_growth) is int
        and 0 <= max_repair_growth <= byte_cap
        and _number(db_per_kib, 255)
        and _number(ssim_weight, 255)
    ):
        raise ResearchGitError("invalid delivery budget")
    policy = dict(
        protocol_kind="xscientist.delivery-budget.v1",
        byte_cap=byte_cap,
        db_per_kib=db_per_kib,
        ssim_weight=ssim_weight,
        max_repair_growth=max_repair_growth,
    )
    return dict(**policy, policy_hash=digest(policy))


def _check(row, kind, field="report_hash"):
    if (
        type(row) is not dict
        or row.get("protocol_kind") != "xscientist." + kind + ".v1"
        or row.get(field) != digest({k: v for k, v in row.items() if k != field})
    ):
        raise ResearchGitError("invalid " + kind + " receipt")


def _artifact(entry, *, base=False):
    _fields(entry, "svg", "image_hash", "ssim", *([] if base else ["gate"]))
    value = entry["ssim"]
    if not (
        type(value) in (int, float)
        and -1 <= value <= 1
        and _valid(entry["image_hash"], _HASH)
    ):
        raise ResearchGitError("invalid delivery measurements")
    svg = entry["svg"]
    parsed = read_semantic_svg(svg)
    return dict(
        image_hash=entry["image_hash"],
        svg_hash="sha256:" + sha256(svg.encode("ascii")).hexdigest(),
        bytes=parsed["bytes"],
        size=[parsed["width"], parsed["height"]],
        views=parsed["objects"],
        ssim=value,
        reasons=[],
    )


def _labels(row, detections):
    if any(
        not any(v["label"] == d["label"] and v["box"] == d["box"] for d in detections)
        for v in row["views"]
    ):
        raise ResearchGitError("unverified SVG view")
    return Counter(v["label"] for v in row["views"])


def _gate(protocol, base, row, report):
    """Verify identities, final sizes and vetoes before any utility comparison."""
    _check(report, "visual-consensus")
    spec = protocol["spec"]
    models = report["models"]
    if not (
        report["protocol_hash"] == protocol["protocol_hash"]
        and report["detector_hashes"] == protocol["detector_hashes"]
        and report["candidate_hash"] == row["image_hash"]
        and report["candidate_bytes"] == row["bytes"]
        and report["baseline_bytes"] == base["bytes"]
        and row["size"] == base["size"]
        and len(models) == len(protocol["models"]) == len(protocol["detector_hashes"])
    ):
        raise ResearchGitError("mismatched delivery evidence")
    ref = models[0]["baseline_psnr_db"]
    new = models[0]["candidate_psnr_db"]
    gain = report["gain_db"]
    if not _number(ref, 255) or (
        (new is not None or gain is not None)
        and not (
            _number(new, 255)
            and type(gain) in (float, int)
            and math.isclose(new - ref, gain, abs_tol=1e-10, rel_tol=0)
        )
    ):
        raise ResearchGitError("invalid reconstruction gain")
    vetoes = set()
    anchors = []
    for model, plan, detector in zip(
        models, protocol["models"], protocol["detector_hashes"]
    ):
        _check(model, "visual-fallback")
        if not (
            model["protocol_hash"] == plan["protocol_hash"]
            and plan["detector_hash"] == detector
            and model["candidate_hash"] == row["image_hash"]
            and model["baseline_psnr_db"] == ref
            and model["candidate_psnr_db"] == new
            and model["gain_db"] == gain
            and model["reasons"] is not None
        ):
            raise ResearchGitError("inconsistent detector evidence")
        vetoes.update(set(model["reasons"]) - {"insufficient_gain"})
        if model["lost"]:
            vetoes.add("lost_match")
        anchors.append(
            [
                hit
                for hit in (model["semantics"] or {}).get("rows", [])
                if hit["source"]["status"] == "matched"
            ]
        )
    objects, lost = _summarize(anchors, spec["min_iou"], _ROLES)
    if objects != report["objects"] or lost != report["lost_consensus"]:
        raise ResearchGitError("inconsistent consensus objects")
    if lost:
        vetoes.add("lost_consensus")
    if spec["require_anchors"] and not objects["source"]:
        vetoes.add("missing_consensus")
    net = None
    if gain is None:
        vetoes.add("source_copy")
    else:
        net = gain + (base["bytes"] - row["bytes"]) * spec["db_per_kib"] / 1024
        if net <= spec["min_gain_db"]:
            vetoes.add("insufficient_gain")
        elif gain < -spec["max_loss_db"]:
            vetoes.add("excessive_loss")
    winner = base if vetoes else row
    if not (
        report["net_gain_db"] == net
        and set(report["reasons"]) == vetoes
        and report["selected"] == ("baseline" if vetoes else "candidate")
        and report["selected_hash"] == winner["image_hash"]
        and base.setdefault("psnr_db", ref) == ref
    ):
        raise ResearchGitError("inconsistent consensus decision")
    row.update(psnr_db=new, gain_db=gain, gate_hash=report["report_hash"])
    row["reasons"].extend(report["reasons"])
    if _labels(base, objects["baseline"]) - _labels(row, objects["candidate"]):
        row["reasons"].append("lost_view")
    return net


def _repair(micro, choices, protocol):
    repaired = "repair" in choices
    if micro is None and not repaired:
        return
    _check(micro, "micro-repair")
    request = micro["request"]
    pins = dict(
        source=protocol["spec"]["source_hash"],
        baseline=choices["baseline"]["image_hash"],
        candidate=choices["draft"]["image_hash"],
    )
    if not (
        request["image_hashes"] == pins
        and request["detector_hash"] in protocol["detector_hashes"]
        and request["size"] == choices["baseline"]["size"]
        and micro["accepted"] is repaired
        and bool(micro["reasons"]) != repaired
        and micro["selected_hash"]
        == choices["repair" if repaired else "draft"]["image_hash"]
    ):
        raise ResearchGitError("mismatched micro repair")
    if repaired:
        attempts = micro["attempts"]
        if not (
            1 <= len(attempts) <= 4
            and micro["selected_attempt"] == len(attempts)
            and micro["selected_hash"] == micro["repair_hash"]
            and micro["lost"] == 0
            and micro["recovered"] > 0
            and micro["selected"] == "repair"
            and attempts[-1]["accepted"] is True
            and attempts[-1]["request"] == request
            and attempts[-1]["selected_hash"] == micro["selected_hash"]
        ):
            raise ResearchGitError("unverified repair")
        _check(attempts[-1], "micro-repair-attempt")


def select_delivery(
    policy,
    *,
    expected_policy_hash,
    baseline,
    draft,
    repair=None,
    micro=None,
    protocol,
    expected_protocol_hash,
):
    """Choose a standalone file without reading annotations or rival outputs.

    Supply baseline, draft and optionally the accepted run_micro_repair result
    as dicts with svg, image_hash and ssim. Add gate to draft and repair, each
    an evaluate_visual_consensus report with the same priced protocol. Supply
    the repair report in micro. A failed repair cannot enter the competition.

    The cost of replacing a drawing includes all metadata and clip paths.
    Repairs may grow only within the larger of the two unedited files plus
    max_repair_growth, always subject to byte_cap. Rank allowed offers by
    priced PSNR gain plus weighted SSIM change. Require a strictly positive
    combined gain. Prefer smaller files on ties, then the unrepaired draft.
    """
    _fields(
        policy,
        "protocol_kind",
        "policy_hash",
        "byte_cap",
        "db_per_kib",
        "ssim_weight",
        "max_repair_growth",
    )
    locked = lock_delivery_budget(
        **{k: v for k, v in policy.items() if k not in ("protocol_kind", "policy_hash")}
    )
    if policy != locked or expected_policy_hash != locked["policy_hash"]:
        raise ResearchGitError("delivery budget pin mismatch")
    try:
        _check(protocol, "visual-consensus-protocol", "protocol_hash")
        choices = dict(baseline=_artifact(baseline, base=True), draft=_artifact(draft))
        base = choices["baseline"]
        spec = protocol["spec"]
        if not (
            protocol["protocol_hash"] == expected_protocol_hash
            and _distinct(protocol["detector_hashes"], _HASH)
            and len(protocol["detector_hashes"]) >= 2
            and spec["baseline_hash"] == base["image_hash"]
            and spec["db_per_kib"] == policy["db_per_kib"]
            and spec["baseline_bytes"] == base["bytes"] <= policy["byte_cap"]
        ):
            raise ResearchGitError("invalid baseline or consensus protocol")
        base["score"] = 0.0
        limit = min(
            policy["byte_cap"],
            max(base["bytes"], choices["draft"]["bytes"]) + policy["max_repair_growth"],
        )
        if repair is not None:
            choices["repair"] = _artifact(repair)
        _repair(micro, choices, protocol)
        for role, entry in (("draft", draft), ("repair", repair)):
            if entry is None:
                continue
            row = choices[role]
            net = _gate(protocol, base, row, entry["gate"])
            if row["bytes"] > policy["byte_cap"]:
                row["reasons"].append("byte_cap")
            elif role == "repair" and row["bytes"] > limit:
                row["reasons"].append("repair_growth")
            score = None
            if net is not None:
                score = net + policy["ssim_weight"] * (row["ssim"] - base["ssim"])
                if score <= 0:
                    row["reasons"].append("nonpositive_joint_gain")
            row["score"] = score
    except (
        KeyError,
        TypeError,
        ValueError,
        IndexError,
        AttributeError,
        OverflowError,
        RecursionError,
    ):
        raise ResearchGitError("invalid delivery evidence") from None
    selected = max(
        (role for role, row in choices.items() if not row["reasons"]),
        key=lambda role: (choices[role]["score"], -choices[role]["bytes"]),
    )
    for role, row in choices.items():
        if role != selected and not row["reasons"]:
            row["reasons"].append("lower_utility")
    winner = choices[selected]
    report = dict(
        protocol_kind="xscientist.delivery-selection.v1",
        policy_hash=expected_policy_hash,
        protocol_hash=expected_protocol_hash,
        micro_hash=micro["report_hash"] if micro is not None else None,
        repair_cap=limit,
        choices=choices,
        selected=selected,
        selected_hash=winner["image_hash"],
        svg_hash=winner["svg_hash"],
        bytes=winner["bytes"],
        scientific_promotion_allowed=False,
    )
    return dict(**report, report_hash=digest(report))
