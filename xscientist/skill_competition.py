"""Offline, paired cross-domain comparison of candidate audit revisions."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import defaultdict
from collections.abc import Sequence
from contextlib import ExitStack

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from ai_scientist.utils.principal_identity import canonical_principal

from .research_git import (
    ResearchGitError,
    _repository_common_git_dir,
    _repository_read_lock,
)
from .skill_audit_rounds import _check_rounds, review
from .skill_causal import _require

PROTOCOL = "xscientist.skill-audit-competition.v1"


def _roster(repo, entries, minimum):
    _require(
        isinstance(entries, Sequence) and 2 <= len(entries) <= 64,
        "provide up to 64 pinned comparisons",
    )
    groups = defaultdict(list)
    labels = {}
    for entry in entries:
        _require(
            isinstance(entry, (tuple, list)) and len(entry) == 5, "invalid audit entry"
        )
        version, domain, study, receipt, pin = entry
        _require(
            isinstance(version, str)
            and isinstance(pin, str)
            and isinstance(domain, str)
            and len(domain) <= 64
            and re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", domain),
            "provide a candidate, domain slug, study and pinned receipt",
        )
        _require(pin not in labels, "duplicate holdout receipt")
        labels[pin] = domain
        groups[version].append((study, receipt, pin))
    _require(len(groups) <= 4, "compare at most four candidates")
    roots = {}
    for version, rounds in groups.items():
        for path in _check_rounds(repo, version, rounds, minimum):
            stat = _repository_common_git_dir(path).stat()
            roots[stat.st_dev, stat.st_ino] = path
        _require(
            len({labels[pin] for _, _, pin in rounds}) >= 2,
            "provide at least two study domains for each candidate",
        )
        rounds.sort(key=lambda row: (labels[row[2]], row[2]))
    return groups, labels, [roots[key] for key in sorted(roots)]


def _binding(study, plan, domain, reviewer, training_model_hash):
    """Resolve the same verified experiment and preregistration as _verified_pair."""
    attempt = study.get(plan["attempt_ref"])
    payload = attempt["payload"]
    _require(
        canonical_principal(payload["producer_id"]) != reviewer,
        "audit responder must be independent of the experiment producer",
    )
    (protocol,) = [
        edge["target"]
        for edge in attempt["relations"]
        if edge["type"] == "depends_on" and edge.get("role") == "protocol"
    ]
    (dataset,) = [
        task["dataset"]
        for task in study.get(protocol)["payload"]["outcomes"]
        if task["task_id"] == payload["task_id"]
    ]
    normalized = " ".join(unicodedata.normalize("NFKC", dataset).casefold().split())
    _require(normalized, "expected a registered dataset")
    item = {
        "training_model_hash": training_model_hash,
        "domain": domain,
        "dataset_hash": digest(normalized),
        "task_hash": digest([normalized, payload["task_id"]]),
        "protocol_ref": protocol,
        "holdout_checkpoint": plan["holdout_checkpoint"],
        "attempt_ref": plan["attempt_ref"],
        "comparison_hash": plan["comparison_hash"],
        "assignment_hash": digest(plan["assignment"]),
        "control_inputs_hash": digest(
            [call for call in plan["calls"] if call["arm"] == "control"]
        ),
    }
    return {**item, "binding_hash": digest(item)}


def _scores(report, bindings):
    scores = defaultdict(list)
    for row, item in zip(report["rounds"], bindings, strict=True):
        scores[item["domain"]].append(row)
    keys = ("parent_accuracy", "candidate_accuracy", "accuracy_delta")
    domains = [
        {
            "domain": domain,
            "round_count": len(rows),
            **{key: math.fsum(row[key] for row in rows) / len(rows) for key in keys},
        }
        for domain, rows in sorted(scores.items())
    ]
    return {
        "domains": domains,
        "domain_macro": {
            key: math.fsum(row[key] for row in domains) / len(domains) for key in keys
        },
        "bindings": bindings,
        "matched_design_hash": digest(
            sorted(item["binding_hash"] for item in bindings)
        ),
        "audit": report,
        "version_ref": report["version_ref"],
    }


def _rank(candidates):
    if len(candidates) == 1:
        return [], None, "single_candidate"
    if len({item["matched_design_hash"] for item in candidates}) != 1:
        return [], None, "unpaired_rounds"
    ordered = sorted(
        candidates,
        key=lambda item: (
            -item["domain_macro"]["candidate_accuracy"],
            item["version_ref"],
        ),
    )
    ranking = [item["version_ref"] for item in ordered]
    first, second = ordered[:2]
    if math.isclose(
        first["domain_macro"]["candidate_accuracy"],
        second["domain_macro"]["candidate_accuracy"],
    ):
        return ranking, None, "tied_accuracy"
    if first["audit"]["decision"] != "review_candidate":
        return ranking, None, "inconsistent_improvement"
    return ranking, first["version_ref"], "review_winner"


def compete(repo, training_receipt, responder_id, entries, minimum):
    """Rebuild all candidate and study bindings under one ordered read lease."""
    try:
        _require(
            isinstance(responder_id, str), "provide the declared holdout responder"
        )
        reviewer = canonical_principal(responder_id)
        groups, labels, roots = _roster(repo, entries, minimum)
        candidates = []
        lineage = None
        domains = {}
        with ExitStack() as stack:
            for path in roots:
                stack.enter_context(_repository_read_lock(path))
            for version, rounds in sorted(groups.items()):
                bindings = []

                def bind(study, plan, training_model_hash):
                    _require(
                        plan["model_hash"] == digest(responder_id),
                        "unexpected holdout responder",
                    )
                    pin = rounds[len(bindings)][2]
                    item = _binding(
                        study, plan, labels[pin], reviewer, training_model_hash
                    )
                    for key in ("holdout_checkpoint", "dataset_hash", "task_hash"):
                        _require(
                            domains.setdefault((key, item[key]), item["domain"])
                            == item["domain"],
                            "a study or registered dataset cannot change domains",
                        )
                    _require(
                        all(old["task_hash"] != item["task_hash"] for old in bindings),
                        "duplicate task in candidate review",
                    )
                    bindings.append(item)

                report = review(
                    repo, version, training_receipt, rounds, minimum, bind=bind
                )
                family = {
                    key: report[key]
                    for key in (
                        "checkpoint_commit",
                        "parent_ref",
                        "parent_artifact_hash",
                        "selection_ref",
                        "training_receipt_hash",
                        "training_comparison_hash",
                        "model_hash",
                        "metric",
                        "direction",
                    )
                }
                family["training_model_hash"] = bindings[0]["training_model_hash"]
                family["same_training_model"] = (
                    family["training_model_hash"] == family["model_hash"]
                )
                _require(
                    lineage is None or lineage == family,
                    "expected sibling candidates from one training audit",
                )
                lineage = family
                training = repo.get(version)["payload"]["improvement"]["attempt_ref"]
                for ref in (version, report["parent_ref"], training):
                    _require(
                        canonical_principal(repo.get(ref)["payload"]["producer_id"])
                        != reviewer,
                        "audit responder must be independent of the Skill and training producers",
                    )
                candidates.append(_scores(report, bindings))
        ranking, winner, reason = _rank(candidates)
        output = {
            "protocol_kind": PROTOCOL,
            "status": "completed",
            **lineage,
            "candidates": candidates,
            "comparable": bool(ranking),
            "ranking": ranking,
            "winner_ref": winner,
            "reason_code": reason,
            "automatic_promotion_allowed": False,
            "limitations": (
                "Domain labels are declarations tied to registered datasets. Equal weight per domain. "
                "Identity checks use declared producers and model names. They cannot establish actual "
                "operator independence, detect renamed samples or guarantee complete reporting. "
                "A review winner does not imply significance or allow automatic selection."
            ),
        }
        return {**output, "report_hash": digest(output)}
    except (KeyError, OSError, TypeError, ValueError, ArithmeticError, RecursionError):
        raise ResearchGitError("invalid audit competition") from None
