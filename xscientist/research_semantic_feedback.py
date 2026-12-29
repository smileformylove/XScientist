"""Aggregate development evidence from a trusted visual evaluator.

Pass the original locked protocols to verify source membership, thresholds and
the complete expected cohort. A report alone contains only a protocol digest.
Neither input authenticates the detector run or establishes scientific validity.
"""

from __future__ import annotations

from math import fsum

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest

from .research_git import ResearchGitError
from .research_transfer_evaluation import _HASH, _NAME, _fields, _valid
from .research_visual_review import _number
from .research_visual_semantics import (
    _LABEL,
    _ROLES,
    _box,
    _iou,
    lock_visual_semantics,
)

_STATUS = (
    "matched",
    "spatial_mismatch",
    "ambiguous",
    "low_confidence",
    "undetected",
    "unanchored",
)


def _require(ok):
    if not ok:
        raise ResearchGitError("inconsistent semantic feedback evidence")


def _verify_plan(source, plan, report):
    _fields(plan, "protocol_kind", "protocol_hash", "spec", "detector_hash")

    # Reuse the lock's spec validator. No detector or image access is needed.
    def identity_only(_):
        raise AssertionError("locking cannot invoke a detector")

    identity_only.detector_hash = report["detector_hash"]
    spec = plan["spec"]
    _require(plan == lock_visual_semantics(spec, detector=identity_only))
    _require(
        plan["protocol_hash"] == report["protocol_hash"]
        and spec["source_hash"] == source
        and len(spec["targets"]) == len(report["rows"])
    )
    return spec


def _check_hit(row, role, spec, target):
    hit = row[role]
    _require(type(hit) is dict and hit.get("status") in _STATUS)
    status = hit["status"]
    source = row["source"]
    original = role == "source"
    _require(
        (status == "unanchored") == (not original and source["status"] != "matched")
    )
    if "confidence" in hit:
        _require(_number(hit["confidence"], 1))
    if status == "low_confidence" and "confidence" in hit:
        _fields(hit, "status", "confidence")
        _require(spec is None or hit["confidence"] < spec["min_confidence"])
        return
    if status not in ("matched", "spatial_mismatch") and not (
        status == "ambiguous" and "box" in hit
    ):
        _fields(hit, "status")
        return

    boxed = "box" in target if target is not None else "target_iou" in source
    _fields(
        hit,
        "status",
        "label",
        "box",
        "confidence",
        "iou",
        *(["target_iou"] if boxed else []),
    )
    _box(hit["box"])
    _require(hit["label"] == row["label"] and hit["confidence"] > 0)
    if original and not boxed:
        _require(hit["iou"] is None and status != "spatial_mismatch")
    else:
        _require(_number(hit["iou"], 1))
        if not original:
            _require(hit["iou"] == _iou(source["box"], hit["box"]))
    if boxed:
        _require(_number(hit["target_iou"], 1))
        if original:
            _require(hit["iou"] == hit["target_iou"])
        if target is not None:
            _require(hit["target_iou"] == _iou(target["box"], hit["box"]))
    overlaps = [hit[k] for k in ("iou", "target_iou") if hit.get(k) is not None]
    if spec is not None:
        _require(hit["confidence"] >= spec["min_confidence"])
        aligned = all(x >= spec["min_iou"] for x in overlaps)
        _require(aligned == (status != "spatial_mismatch"))
    elif status != "spatial_mismatch":
        _require(all(x > 0 for x in overlaps))


def _verify_report(source, report, protocols):
    _fields(
        report,
        "protocol_kind",
        "protocol_hash",
        "detector_hash",
        "rows",
        "decision",
        "baseline_matches",
        "candidate_matches",
        "scientific_promotion_allowed",
        "report_hash",
    )
    rows = report["rows"]
    _require(
        _valid(source, _HASH)
        and report["protocol_kind"] == "xscientist.visual-semantics.v1"
        and _valid(report["protocol_hash"], _HASH)
        and _valid(report["detector_hash"], _HASH)
        and report["scientific_promotion_allowed"] is False
        and type(rows) is list
        and 1 <= len(rows) <= 32
    )
    spec = (
        _verify_plan(source, protocols[source], report)
        if protocols is not None
        else None
    )
    parts = set()
    assignments = {}
    for i, row in enumerate(rows):
        _fields(row, "part", "label", *_ROLES)
        _require(
            _valid(row["part"], _NAME)
            and row["part"] not in parts
            and _valid(row["label"], _LABEL)
        )
        parts.add(row["part"])
        target = spec["targets"][i] if spec is not None else None
        if target is not None:
            _require(all(row[k] == target[k] for k in ("part", "label")))
            # Identical bytes under the same detector and anchors are a tie.
            # Equal aggregate match counts can conceal a subject swap.
            if spec["baseline_hash"] == spec["candidate_hash"]:
                _require(row["baseline"] == row["candidate"])
        for role in _ROLES:
            _check_hit(row, role, spec, target)
            hit = row[role]
            if hit["status"] in ("matched", "ambiguous") and "box" in hit:
                key = role, hit["label"], *hit["box"]
                assignments.setdefault(key, []).append(hit["status"])
    # The evaluator marks all collisions ambiguous, retaining their boxes.
    for group in assignments.values():
        _require(
            group == ["matched"] or (len(group) > 1 and set(group) == {"ambiguous"})
        )
    for role in ("baseline", "candidate"):
        count = report[role + "_matches"]
        _require(
            type(count) is int
            and count == sum(r[role]["status"] == "matched" for r in rows)
        )
    statuses = {r["candidate"]["status"] for r in rows}
    decision = "needs_evidence"
    if statuses == {"matched"}:
        decision = "matched"
    elif "spatial_mismatch" in statuses:
        decision = "reject"
    _require(report["decision"] == decision)
    _require(
        report["report_hash"]
        == digest({k: v for k, v in report.items() if k != "report_hash"})
    )
    return spec


def _ratio(n, d):
    return n / d if d else None


def summarize_semantic_failures(reports, *, protocols=None):
    """Return target-level feedback without IDs, labels or individual measurements.

    reports maps each development source hash to evaluate_visual_semantics output.
    protocols optionally supplies the same keys and their pinned plans. Eligibility
    is one necessary development gate. A lost match blocks selection even when
    detector uncertainty precludes inferring an absent object. Recoveries cannot
    compensate. Confidence and overlap changes use only jointly matched targets.
    """
    if type(reports) is not dict or not reports:
        raise ResearchGitError("expected nonempty semantic reports by source")
    if protocols is not None and (
        type(protocols) is not dict or protocols.keys() != reports.keys()
    ):
        raise ResearchGitError("incomplete semantic feedback cohort")

    counts = {role: dict.fromkeys(_STATUS, 0) for role in _ROLES}
    plans, policies = set(), set()
    confidence, overlap, target_overlap = [], [], []
    anchored_sources = regressed_sources = spatial_regressions = 0
    for source, report in reports.items():
        spec = _verify_report(source, report, protocols)
        if report["protocol_hash"] in plans:
            raise ResearchGitError("duplicate semantic protocol")
        plans.add(report["protocol_hash"])
        policy = (report["detector_hash"],)
        if spec is not None:
            policy += (spec["min_confidence"], spec["min_iou"])
        policies.add(policy)
        if len(policies) > 1:
            raise ResearchGitError("mixed semantic detectors or thresholds")
        anchored = regressed = False
        for row in report["rows"]:
            for role in _ROLES:
                counts[role][row[role]["status"]] += 1
            if row["source"]["status"] != "matched":
                continue
            anchored = True
            base, candidate = row["baseline"], row["candidate"]
            if base["status"] != "matched":
                continue
            if candidate["status"] != "matched":
                regressed = True
                spatial_regressions += candidate["status"] == "spatial_mismatch"
                continue
            confidence.append(candidate["confidence"] - base["confidence"])
            overlap.append(candidate["iou"] - base["iou"])
            if "target_iou" in candidate:
                target_overlap.append(candidate["target_iou"] - base["target_iou"])
        anchored_sources += anchored
        regressed_sources += regressed

    targets = sum(counts["source"].values())
    anchors = counts["source"]["matched"]
    current = counts["candidate"]
    baseline = counts["baseline"]["matched"]
    retained = len(confidence)
    regressions = baseline - retained
    reasons, suggestions = [], []
    if not anchors:
        reasons.append("no_source_anchors")
    elif not current["matched"]:
        reasons.append("no_candidate_matches")
    if regressions:
        reasons.append("baseline_match_regression")
        suggestions.append(
            "Test whether the next change retains every baseline match. Report recoveries separately."
        )
    if current["spatial_mismatch"]:
        reasons.append("candidate_spatial_mismatch")
    if anchors < targets:
        suggestions.append(
            "Report unanchored targets as an evidence gap. Check reference coverage independently."
        )
    if current["ambiguous"]:
        suggestions.append(
            "Check whether competing detections resolve to a unique match under the same anchors."
        )
    if current["low_confidence"] or current["undetected"]:
        suggestions.append(
            "Repeat paired inspection for weak or missing detections before inferring absence."
        )
    if current["spatial_mismatch"] or any(x < 0 for x in overlap + target_overlap):
        suggestions.append(
            "Test localization against the original anchors separately from confidence."
        )
    if any(x < 0 for x in confidence):
        suggestions.append(
            "Compare confidence on retained matches under the fixed detector and thresholds."
        )
    if not suggestions:
        suggestions.append(
            "Replicate retention on independent sources before attributing an improvement."
        )

    return dict(
        protocol_kind="xscientist.semantic-feedback.v1",
        cohort_verified=protocols is not None,
        sources=len(reports),
        anchored_sources=anchored_sources,
        regressed_sources=regressed_sources,
        targets=targets,
        anchored=anchors,
        unanchored=targets - anchors,
        baseline_matches=baseline,
        candidate_matches=current["matched"],
        baseline_match_rate=_ratio(baseline, anchors),
        candidate_match_rate=_ratio(current["matched"], anchors),
        retained=retained,
        retention_rate=_ratio(retained, baseline),
        regressions=regressions,
        recoveries=current["matched"] - retained,
        spatial_regressions=spatial_regressions,
        uncertain_regressions=regressions - spatial_regressions,
        paired_matches=retained,
        mean_confidence_delta=_ratio(fsum(confidence), retained),
        mean_iou_delta=_ratio(fsum(overlap), retained),
        paired_target_matches=len(target_overlap),
        mean_target_iou_delta=_ratio(fsum(target_overlap), len(target_overlap)),
        status_counts=counts,
        eligible=not reasons,
        reasons=reasons,
        suggestions=suggestions,
        scientific_promotion_allowed=False,
    )
