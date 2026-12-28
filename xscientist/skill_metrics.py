"""Recompute a locked, paired test result without selecting a historical winner.

Repeating the same frozen comparison under a new record ID, attempt summary
or evidence alias is still one measurement. It does not establish causality.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from ai_scientist.protocol.hashing import content_hash
from ai_scientist.utils.research_integrity import (
    _record_comparison,
    _validate_empirical_snapshot,
    validate_empirical_data_manifest,
    validate_preregistration,
)
from ai_scientist.utils.safe_files import read_bounded_regular_file
from ai_scientist.utils.trajectory_binding import (
    TRAJECTORY_BINDING_PROTOCOL,
    attempt_registry_contract_errors,
)

from .research_dag import _json_blob_at_commit, _sha256_bytes, _strict_json_bytes
from .research_git import (
    ResearchGitError,
    _has_symlink_component,
    _head,
    _pointer_store_path,
    _validate_pointer_payload,
)
from .research_lifecycle import ResearchLifecycle
from .research_vcs import ResearchRepository

_VERSION = "xscientist.paired-predictions.v1"
_DIRECTION = {
    "accuracy": "higher_is_better",
    "mae": "lower_is_better",
    "mse": "lower_is_better",
    "rmse": "lower_is_better",
}
_MAX_BYTES = 8 * 1024**2


class _Unverified(ValueError):
    """Fixed, non-sensitive attribution reason."""


def _require(ok, reason):
    if not ok:
        raise _Unverified(reason)


def _committed(graph, item):
    path = f".xscientist/objects/{item['kind']}/{item['object_id']}.json"
    ref = item["object_id"]
    recorded = graph.objects.get(ref)
    _require(
        recorded is not None and digest(recorded) == digest(item), "not_at_checkpoint"
    )
    _require(ref not in graph.inactive, "superseded_source")
    return path


def _read(path, expected):
    raw = read_bounded_regular_file(path, maximum=_MAX_BYTES, label="paired_data")
    _require(_sha256_bytes(raw) == expected, "artifact_mismatch")
    data = _strict_json_bytes(raw)
    _require(isinstance(data, dict), "invalid_artifact")
    return data


def _numbers(values, metric):
    _require(
        isinstance(values, list) and 1 <= len(values) <= 100_000, "invalid_sample_count"
    )
    for value in values:
        if metric.casefold() == "accuracy":
            _require(type(value) is int and abs(value) < 2**53, "invalid_class_label")
        else:
            _require(
                type(value) in (int, float) and math.isfinite(value),
                "invalid_measurement",
            )


def _split(repo, head, payload, metric, *, historical=False):
    manifest_path = "00_config/data_manifest.json"
    manifest = _json_blob_at_commit(
        repo.path, head, manifest_path, required=True, maximum=16 * 1024**2
    )
    check = (
        _validate_empirical_snapshot(repo.path, manifest)
        if historical
        else validate_empirical_data_manifest(repo.path)
    )
    _require(
        check["ok"]
        and check["project_root"] == str(repo.path.resolve())
        and check["snapshot_id"]
        == payload["data_snapshot_id"]
        == manifest["snapshot_id"]
        and check["manifest_hash"]
        == payload["data_manifest_hash"]
        == manifest["manifest_hash"]
        and digest({k: v for k, v in manifest.items() if k != "manifest_hash"})
        == check["manifest_hash"],
        "snapshot_mismatch",
    )
    files = [
        f for f in manifest["files"] if f["sha256"] == payload["dataset_split_hash"]
    ]
    _require(len(files) == 1, "unbound_test_split")
    relative = f".ara-store/datasets/{check['snapshot_id'][7:]}/{files[0]['path']}"
    _require(not _has_symlink_component(repo.path, relative), "snapshot_mismatch")
    split = _read(repo.path / relative, payload["dataset_split_hash"])
    ids, labels = split["sample_ids"], split["y_true"]
    _numbers(labels, metric)
    _require(
        isinstance(ids, list)
        and len(ids) == len(labels)
        and all(isinstance(key, str) and key.strip() and len(key) <= 128 for key in ids)
        and len(set(ids)) == len(ids),
        "ambiguous_samples",
    )
    return ids, labels


def _score(labels, predictions, metric):
    metric = metric.casefold()
    _numbers(predictions, metric)
    _require(len(predictions) == len(labels), "sample_mismatch")
    pairs = zip(labels, predictions, strict=True)
    if metric == "accuracy":
        return sum(a == b for a, b in pairs) / len(labels)
    if metric == "mae":
        return math.fsum(abs(a - b) for a, b in pairs) / len(labels)
    mse = math.fsum((a - b) ** 2 for a, b in pairs) / len(labels)
    return math.sqrt(mse) if metric == "rmse" else mse


def _prediction_values(repo, head, payload, role, version, metric, seed, ids, labels):
    attachment = payload["result_artifacts"][role]
    path = attachment["pointer_path"]
    pointer = _validate_pointer_payload(
        _json_blob_at_commit(repo.path, head, path, required=True, maximum=1024**2),
        pointer_path=path,
    )
    _require(
        pointer["object_hash"] == attachment["content_hash"]
        and pointer["logical_path"] == attachment["logical_path"]
        and not _has_symlink_component(repo.path, pointer["store_relpath"]),
        "artifact_mismatch",
    )
    output = _read(_pointer_store_path(repo.path, pointer), pointer["object_hash"])
    _require(
        output["task_id"] == payload["task_id"]
        and output["metric"] == metric
        and output["dataset_split_hash"] == payload["dataset_split_hash"]
        and output["version"] == version
        and type(output["seed"]) is int
        and output["seed"] == seed
        and output["sample_ids"] == ids
        and ("y_true" not in output or digest(output["y_true"]) == digest(labels)),
        "incomparable_predictions",
    )
    values = output["y_pred"]
    _numbers(values, metric)
    _require(len(values) == len(labels), "sample_mismatch")
    return values


def _matches(value, actual):
    return (
        type(value) in (int, float)
        and math.isfinite(value)
        and math.isclose(value, actual, rel_tol=1e-12, abs_tol=0)
    )


def _direction(outcome):
    metric = outcome["metric"]
    _require(
        isinstance(metric, str)
        and metric.isascii()
        and metric.casefold() in _DIRECTION,
        "unsupported_metric",
    )
    direction = _DIRECTION[metric.casefold()]
    _require(outcome["direction"] == direction, "invalid_direction")
    return direction


def _pair(repo, graph, attempt, *, historical=False):
    # Bulk retrospective assessments cache only the summary, never sample arrays.
    summary, _, _ = _verified_pair(repo, graph, attempt, historical=historical)
    return summary


def _verified_pair(repo, graph, attempt, *, historical=False):
    """Return verified local scoring inputs alongside the non-sensitive summary."""
    from .skill_reflection import _bound_row

    head = graph.head
    payload = attempt["payload"]
    _require(
        attempt["state"] == "completed"
        and payload.get("status") in ("completed", "success")
        and payload.get("study_phase") == "confirmatory"
        and not payload.get("quarantined")
        and not payload.get("failure_class"),
        "not_confirmatory",
    )
    path = _committed(graph, attempt)
    protocols = [
        edge["target"]
        for edge in attempt["relations"]
        if edge["type"] == "depends_on" and edge.get("role") == "protocol"
    ]
    _require(len(protocols) == 1, "protocol_unverified")
    protocol = repo.get(protocols[0])
    _committed(graph, protocol)
    locked = protocol["payload"]
    _require(
        protocol["kind"] == "preregistration"
        and protocol["state"] == "locked"
        and validate_preregistration(locked, require_locked=True)["ok"],
        "protocol_unverified",
    )
    bindings = [
        gate
        for gate in graph.objects.values()
        if gate["kind"] == "gate_decision"
        and gate["payload"].get("protocol_kind") == TRAJECTORY_BINDING_PROTOCOL
        and gate["payload"].get("attempt_id") == attempt["object_id"]
    ]
    _require(
        len(bindings) == 1 and bindings[0]["state"] == "verified", "binding_unverified"
    )
    gate = bindings[0]
    gate_path = _committed(graph, repo.get(gate["object_id"]))
    host = ResearchLifecycle(repo)
    origin = repo.blame(gate["object_id"], commit=head)["origin"]["commit"]
    host._validate_confirmatory_gate_path(
        gate_path, commit=origin, current_head=head, preregistration_id=protocols[0]
    )
    host._validate_confirmatory_attempt_path(
        path,
        commit=gate["payload"]["attempt_origin_commit"],
        current_head=head,
        preregistration_id=protocols[0],
        preregistration=locked,
        adaptive_freeze=locked["adaptive_state_freeze"],
    )
    row = _bound_row(repo, head, origin, gate, historical=historical)
    _require(
        not attempt_registry_contract_errors(
            row, attempt, registration_object_id=protocols[0]
        ),
        "registry_mismatch",
    )
    (outcome,) = [x for x in locked["outcomes"] if x["task_id"] == payload["task_id"]]
    metric = outcome["metric"]
    direction = _direction(outcome)
    config = payload["configuration"]
    candidate = config["candidate_version"]
    baseline = outcome["baseline"]
    seed = row["seed"]
    _require(
        row["metric"] == metric
        and row["dataset"] == outcome["dataset"]
        and row["baseline_ref"] == baseline
        and isinstance(baseline, str)
        and baseline.strip() == baseline
        and baseline
        and isinstance(candidate, str)
        and candidate.strip() == candidate
        and candidate
        and candidate.casefold() != baseline.strip().casefold()
        and payload["configuration_hash"] == digest(config) == digest(row["config"])
        and type(seed) is int
        and type(config["seed"]) is int
        and config["seed"] == seed
        and digest(payload["seeds"])
        == digest(attempt["provenance"]["seeds"])
        == digest([seed])
        and not row.get("error_type"),
        "incompatible_scope",
    )
    hashes = payload.get("result_artifact_hashes", {})
    _require(
        {"baseline", "candidate"} <= set(hashes)
        and hashes["baseline"] != hashes["candidate"]
        and hashes == row["artifacts"]["artifact_hashes"]
        and payload.get("result_artifacts"),
        "unbound_predictions",
    )
    if not historical:
        host._validate_result_artifact_bindings(payload)
    else:
        # A later HEAD may have other pointers. Use the original, validated set.
        from .research_git import _pointer_records_at_commit

        pointers = _pointer_records_at_commit(repo.path, head, strict=True)
        attachments = payload["result_artifacts"]
        _require(
            set(attachments) == set(hashes)
            and all(
                attachment["content_hash"] == hashes[role]
                and attachment["logical_name"] == role
                and any(
                    item["pointer_path"] == attachment["pointer_path"]
                    and item["logical_path"] == attachment["logical_path"]
                    for item in pointers.get(hashes[role], [])
                )
                for role, attachment in attachments.items()
            ),
            "artifact_mismatch",
        )
    ids, labels = _split(repo, head, payload, metric, historical=historical)
    predictions = {
        role: _prediction_values(
            repo, head, payload, role, version, metric, seed, ids, labels
        )
        for role, version in (("candidate", candidate), ("baseline", baseline))
    }
    trial = _score(labels, predictions["candidate"], metric)
    control = _score(labels, predictions["baseline"], metric)
    difference = trial - control
    reported, reference, change, _ = _record_comparison(row)
    _require(
        _matches(reported, trial)
        and _matches(reference, control)
        and _matches(change, difference)
        and (
            not payload.get("metrics")
            or (
                isinstance(payload["metrics"], dict)
                and _matches(payload["metrics"].get(metric), trial)
            )
        ),
        "measurement_mismatch",
    )
    delta = difference if direction == "higher_is_better" else -difference
    summary = (
        {
            "status": (
                "improved" if delta > 0 else "regressed" if delta < 0 else "unchanged"
            ),
            "delta": delta or 0.0,
            "metric": metric.casefold(),
            "metric_hash": digest(metric),
            "comparison_hash": digest(
                [
                    _VERSION,
                    payload["dataset_split_hash"],
                    metric.casefold(),
                    payload["task_id"],
                    baseline,
                    candidate,
                    seed,
                ]
            ),
            "comparison_scope_hash": digest(
                [
                    outcome["dataset"],
                    payload["dataset_split_hash"],
                    metric,
                    direction,
                    baseline,
                ]
            ),
            "direction": direction,
            "reason_code": "paired_predictions_recomputed",
            "sample_count": len(ids),
        },
        {protocols[0], gate["object_id"]},
        metric,
        trial,
    )
    return summary, labels, predictions


def _measurement(graph, item, metric, score):
    _committed(graph, item)
    payload = item["payload"]
    body = {"metrics": payload.get("metrics"), "result": payload.get("result")}
    _require(
        item["state"] in {"completed", "verified", "promoted"}
        and isinstance(body["result"], str)
        and body["result"].strip()
        and isinstance(body["metrics"], dict)
        and payload.get("measurement_hash") == content_hash(body)
        and _matches(body["metrics"].get(metric), score),
        "evidence_mismatch",
    )


def measure_skill_metrics(
    repo: ResearchRepository,
    *,
    head: str,
    target_refs: Sequence[str],
) -> list[dict]:
    """Measure direct experimental targets at HEAD under the caller's read lock.

    The frozen test split contains sample_ids and y_true. Both result artifacts
    (candidate and baseline) must name the same task, metric, split and seed. Each
    supplies a version and ordered y_pred. Never execute experiment code.
    """
    if (
        isinstance(target_refs, (str, bytes))
        or not isinstance(target_refs, Sequence)
        or any(
            not isinstance(ref, str) or not re.fullmatch("rso-[a-f0-9]{16}", ref)
            for ref in target_refs
        )
    ):
        raise ResearchGitError("expected exact skill metric target references")
    if not target_refs or not head:
        return []
    if (
        _head(repo.path) != head
        or repo.show(head).get("checkpoint_hash_valid") is not True
    ):
        raise ResearchGitError("skill metrics require the current research checkpoint")
    return _measure_at_checkpoint(repo, head, target_refs, historical=False)


def _measure_at_checkpoint(repo, head, target_refs, *, historical):
    """Internal replay on an already authenticated and pinned checkpoint."""
    rows = []
    cache = {}
    graph = None
    for subject in sorted(set(target_refs)):
        sources = {subject}
        identity = subject
        comparison = None
        report = {
            "status": "unverified",
            "reason_code": "source_unverified",
            "delta": None,
            "metric_hash": None,
        }
        try:
            item = repo.get(subject)
            if item["kind"] == "evidence":
                if str(item["payload"].get("protocol_kind", "")).startswith(
                    "xscientist.video-"
                ):
                    continue
                parents = [
                    edge["target"]
                    for edge in item["relations"]
                    if edge["type"] == "derived_from"
                ]
                if not parents and "measurement_hash" not in item["payload"]:
                    continue
                _require(len(parents) == 1, "ambiguous_attempt")
                attempt = repo.get(parents[0])
                _require(attempt["kind"] == "experiment_attempt", "ambiguous_attempt")
            elif item["kind"] == "experiment_attempt":
                attempt = item
            else:
                continue
            identity = attempt["object_id"]
            sources.add(identity)
            if graph is None:
                from .skill_evidence import _Committed

                graph = _Committed(repo, head)
            if identity not in cache:
                # Invalid aliases can be numerous too. Keep only a safe reason,
                # never an exception (which may carry paths or private values).
                cache[identity] = "source_unverified"
                try:
                    cache[identity] = _pair(repo, graph, attempt, historical=historical)
                except _Unverified as exc:
                    cache[identity] = str(exc)
            if isinstance(cache[identity], str):
                raise _Unverified(cache[identity])
            checked, refs, metric, score = cache[identity]
            # Keep an inconsistent alias attached to the same scientific unit
            # so a contradictory measurement cannot be hidden via re-registration.
            comparison = checked["comparison_hash"]
            if item["kind"] == "evidence":
                _measurement(graph, item, metric, score)
            sources.update(refs)
            report = checked
        except _Unverified as exc:
            report["reason_code"] = str(exc)
        except (
            ResearchGitError,
            ValueError,
            KeyError,
            TypeError,
            RecursionError,
            OverflowError,
            OSError,
        ):
            pass
        rows.append(
            {
                **report,
                "subject_ref": subject,
                "source_refs": sorted(sources),
                "comparison_hash": comparison
                or digest({"protocol_kind": _VERSION, "attempt_ref": identity}),
            }
        )
    return rows
