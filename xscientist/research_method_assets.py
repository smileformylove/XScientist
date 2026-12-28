"""Commit-bound ARA inputs to method selection and sampled visual observations.

The signed gains are recomputed from the same native measurement in two
records. Replication and quality are reported by the experiment producer.
They do not establish evaluation independence or confer scientific approval.
"""

from __future__ import annotations

import math
import re

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from ai_scientist.protocol.hashing import content_hash

from .research_closure import _effective_superseded_ids
from .research_git import (
    ResearchGitError,
    _git_paths,
    _repository_lock,
    _repository_read_lock,
    research_object_introduction_order,
)
from .video_action_calibration import SEARCH, _hash
from .research_task_profile import validate_task_profile
from .workflow_comparison import _number, _project

_OUTCOME = "xscientist.research-method-outcome.v1"
_ACTION = "xscientist.research-action-evidence.v1"
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/+-]{0,95}")
_REF = re.compile(r"rso-[0-9a-f]{16}")


def _valid(value, pattern):
    return isinstance(value, str) and pattern.fullmatch(value) is not None


def _check(ok, detail="inconsistent research method measurement"):
    if not ok:
        raise ResearchGitError(detail)


class _Graph:
    """Read one committed frontier under the caller's repository lease."""

    def __init__(self, repo):
        # A single diff guards the bulk read against edits and deletions. Only
        # paths introduced on this branch can contribute, even if additions
        # have already been staged. Clock timestamps never determine recency.
        _check(
            not _git_paths(
                repo.path,
                [
                    "diff",
                    "--no-renames",
                    "--name-only",
                    "--diff-filter=DMT",
                    "-z",
                    "HEAD",
                    "--",
                    ".xscientist/objects",
                ],
            ),
            "restore modified or deleted research objects before method reuse",
        )
        self.order = research_object_introduction_order(repo.path)
        self.objects = {}
        self.pending = []
        for item in repo.objects():
            ref = item["object_id"]
            if ref in self.order:
                _check(ref not in self.objects, "duplicate committed research ID")
                self.objects[ref] = item
            elif item["payload"].get("protocol_kind") == _OUTCOME:
                # Pending results cannot inform selection. A second record in
                # the same batch must still agree before the batch is committed.
                self.pending.append(item)
        _check(
            self.order.keys() == self.objects.keys(),
            "incomplete committed research graph",
        )
        self.inactive = _effective_superseded_ids(self.objects)

    def active(self, ref, kind):
        _check(_valid(ref, _REF), "expected an exact research object ID")
        obj = self.objects.get(ref)
        _check(
            obj
            and obj["kind"] == kind
            and obj["state"] in {"completed", "verified"}
            and ref not in self.inactive,
            f"expected active committed {kind}",
        )
        return obj


def _visual_input(graph, visual, source):
    data = visual["payload"]
    asset = graph.active(data.get("asset_id"), "source_snapshot")
    frames = {}
    for link in visual["relations"]:
        if link["type"] == "derived_from":
            ref = link["target"]
            evidence = graph.active(ref, "evidence")["payload"]
            _check(
                evidence.get("source_id") == asset["object_id"],
                "unrelated video samples",
            )
            frames[ref] = evidence.get("frames", [])
    samples = data.get("samples")
    _check(
        data.get("protocol_kind") == _ACTION
        and data.get("source_content_hash")
        == source
        == asset["payload"].get("content_hash")
        and data.get("verification_status") == "unverified_observation"
        and {"type": "depends_on", "target": asset["object_id"]} in visual["relations"]
        and all(
            _hash(data.get(k))
            for k in (
                "search_hash",
                "request_hash",
                "event_hash",
                "query_hash",
                "policy_hash",
            )
        )
        and isinstance(samples, list)
        and 4 <= len(samples) <= 32,
        "visual input must cite the same source",
    )
    for sample in samples:
        frame = sample.get("frame_ref") if isinstance(sample, dict) else None
        _check(
            isinstance(frame, dict)
            and _valid(frame.get("evidence_id"), _REF)
            and {k: v for k, v in frame.items() if k != "evidence_id"}
            in frames.get(frame["evidence_id"], []),
            "unbound visual sample",
        )


def _outcome(graph, evidence_id):
    evidence = graph.active(evidence_id, "evidence")
    data = evidence["payload"]
    refs = [r["target"] for r in evidence["relations"] if r["type"] == "derived_from"]
    _check(
        len(refs) == 1 and data.get("protocol_kind") != _ACTION,
        "method outcomes require evidence from one measured experiment",
    )
    attempt = graph.active(refs[0], "experiment_attempt")
    metrics = data.get("metrics")
    result = data.get("result")
    _check(
        isinstance(metrics, dict)
        and isinstance(result, str)
        and result.strip()
        and data.get("measurement_hash")
        == content_hash({"result": result, "metrics": metrics})
        and attempt["state"] == "completed"
        and attempt["payload"].get("status") == "completed"
        and digest(attempt["payload"].get("metrics")) == digest(metrics)
    )
    source = metrics.get("source_hash")
    datasets = attempt["provenance"].get("dataset_hashes")
    _check(
        _hash(source) and isinstance(datasets, list) and source in datasets,
        "measurement source must be an experiment dataset hash",
    )
    _check(
        all(_valid(metrics.get(k), _NAME) for k in ("method", "domain"))
        and _number(metrics.get("quality"))
    )
    names = ("candidate_accuracy", "baseline_accuracy")
    _project(metrics, names, "paired_test" in metrics)
    repeat = {
        k.removeprefix("replication_"): v
        for k, v in metrics.items()
        if k.startswith("replication_")
    }
    _project(repeat, names, "paired_test" in repeat)
    values = {
        "method": metrics["method"],
        "domain": metrics["domain"],
        "source_hash": source,
        "evidence_id": evidence_id,
        "quality": float(metrics["quality"]),
        "gain": metrics[names[0]] - metrics[names[1]],
        "replication_gain": repeat[names[0]] - repeat[names[1]],
    }
    payload = {
        "protocol_kind": _OUTCOME,
        "metrics": values,
        "summary": f"Reported accuracy gains for {values['method']} ({values['domain']}) {values['gain']:+.6g}, replication {values['replication_gain']:+.6g}.",
        "measurement_hash": data["measurement_hash"],
        "evidence_hash": evidence["content_hash"],
        "attempt_hash": attempt["content_hash"],
    }
    relations = [{"type": "derived_from", "target": evidence_id}]
    if "task_profile" in metrics:
        profile = validate_task_profile(metrics["task_profile"], source_hash=source)
        _check(
            profile["baseline"] != values["method"],
            "a baseline cannot be its own challenger",
        )
        payload["profile_hash"] = profile["profile_hash"]
    if "visual_evidence_id" in metrics:
        visual = graph.active(metrics["visual_evidence_id"], "evidence")
        _visual_input(graph, visual, source)
        payload["visual_evidence_hash"] = visual["content_hash"]
        relations.append({"type": "cites", "target": visual["object_id"]})
    return payload, relations


def _observations(graph, *, include_pending=False):
    for ref in sorted(graph.order, key=lambda r: (graph.order[r], r)):
        item = graph.objects[ref]
        if (
            ref not in graph.inactive
            and item["payload"].get("protocol_kind") == _OUTCOME
        ):
            yield item
    if include_pending:
        yield from graph.pending


def _replay(graph, item):
    """Return all datasets for an active, reproducible observation."""
    payload = item["payload"]
    row = payload.get("metrics")
    _check(
        item["kind"] == "observation"
        and item["state"] == "completed"
        and isinstance(row, dict),
        "invalid method observation",
    )
    if any(r["target"] in graph.inactive for r in item["relations"]):
        return None
    evidence = graph.active(row.get("evidence_id"), "evidence")
    if any(
        r["target"] in graph.inactive and r["type"] == "derived_from"
        for r in evidence["relations"]
    ):
        return None
    if any(
        rel["target"] in graph.inactive
        for link in item["relations"]
        if link["type"] == "cites"
        for rel in graph.active(link["target"], "evidence")["relations"]
    ):
        return None
    expected, links = _outcome(graph, evidence["object_id"])
    _check(
        digest(expected) == digest(payload)
        and sorted(links, key=digest) == sorted(item["relations"], key=digest),
        "method observation failed evidence replay",
    )
    attempt = next(
        r["target"] for r in evidence["relations"] if r["type"] == "derived_from"
    )
    return graph.objects[attempt]["provenance"]["dataset_hashes"]


def _agree(first, row):
    _check(
        all(first[k] == v for k, v in row.items() if k != "evidence_id"),
        "conflicting method outcomes for this source",
    )


def _check_repeat(graph, method, source_hash, *, recording=None):
    """Apply one method/source identity across trials, imports and domains."""
    for item in _observations(graph, include_pending=recording is not None):
        row = item["payload"].get("metrics")
        _check(isinstance(row, dict), "invalid method observation")
        if (row.get("method"), row.get("source_hash")) != (method, source_hash):
            continue
        if _replay(graph, item) is None:
            continue
        _check(recording is not None, "method trial already reviewed on this source")
        _agree(row, recording["metrics"])
        _check(
            item["payload"].get("profile_hash") == recording.get("profile_hash"),
            "conflicting profiles for this source and method",
        )


def _require_fresh_trial(repo, method, source_hash):
    """Check imports as well as earlier trial runs under the trial write lease."""
    _check_repeat(_Graph(repo), method, source_hash)


def record_method_outcome(
    repo, *, method, domain, source_hash, gain, replication_gain, quality, evidence_id
):
    """Record an observation in the working study. Commit it before reuse."""
    with _repository_lock(repo.path):
        graph = _Graph(repo)
        payload, relations = _outcome(graph, evidence_id)
        values = payload["metrics"]
        _check(
            (method, domain, source_hash)
            == (values["method"], values["domain"], values["source_hash"])
            and _number(quality)
            and quality == values["quality"]
            and all(
                _number(v, -1) and math.isclose(v, values[k], rel_tol=0, abs_tol=1e-12)
                for k, v in (("gain", gain), ("replication_gain", replication_gain))
            ),
            "outcome differs from committed measurements",
        )
        _check_repeat(graph, method, source_hash, recording=payload)
        return repo.record(
            "observation", payload, state="completed", relations=relations
        )


def method_history(
    repo,
    *,
    domain,
    source_hash,
    methods,
    include_other_domains=False,
    include_profiles=False,
):
    """Replay committed rows. Legacy measurements have no training profile."""
    _check(
        _valid(domain, _NAME)
        and _hash(source_hash)
        and isinstance(methods, (tuple, list))
        and methods
        and all(_valid(m, _NAME) for m in methods)
        and len(methods) == len(set(methods))
        and type(include_other_domains) is bool
        and type(include_profiles) is bool,
        "invalid method history selectors",
    )
    with _repository_read_lock(repo.path):
        graph = _Graph(repo)
        unique = {}
        identities = {}
        for item in _observations(graph):
            row = item["payload"].get("metrics")
            _check(isinstance(row, dict), "invalid method observation")
            if (
                row.get("method") not in methods
                or row.get("source_hash") == source_hash
            ):
                continue
            if not include_other_domains and row.get("domain") != domain:
                continue
            sources = _replay(graph, item)
            if sources is None or source_hash in sources:
                continue
            key = (row["method"], row["source_hash"])
            pin = item["payload"].get("profile_hash")
            _check(
                identities.setdefault(key, pin) == pin,
                "conflicting profiles for this source and method",
            )
            if include_profiles:
                evidence = graph.active(row["evidence_id"], "evidence")
                profile = evidence["payload"]["metrics"].get("task_profile")
                row = {**row, "profile": profile}
            _agree(unique.setdefault(key, row), row)
        return list(unique.values())


def _pinned(record, key, trusted_hash, protocol):
    _check(
        isinstance(record, dict)
        and record.get("protocol_kind") == protocol
        and _hash(trusted_hash)
        and record.get(key) == trusted_hash
        and digest({k: v for k, v in record.items() if k != key}) == trusted_hash,
        "invalid or untrusted video action receipt",
    )


def _confirmation(search, event, record, pin):
    if record is None and pin is None:
        return "unreviewed"
    _pinned(record, "confirmation_hash", pin, "xscientist.video-action-confirmation.v1")
    counts = event["step_sample_counts"]
    votes = record.get("step_support")
    _check(
        record.get("search_hash") == search["search_hash"]
        and record.get("event_hash") == event["event_hash"]
        and record.get("request_hash") == search["request_hash"]
        and _hash(record.get("review_hash"))
        and record["review_hash"] != search.get("review_hash")
        and record.get("step_sample_counts") == counts
        and isinstance(votes, list)
        and len(votes) == 2
        and all(type(v) is int and 0 <= v <= n for v, n in zip(votes, counts)),
        "confirmation must refer to a separate reading of this event",
    )
    decision = (
        "supported"
        if all(2 * v > n for v, n in zip(votes, counts))
        else "insufficient_support"
    )
    _check(record.get("decision") == decision, "confirmation conflicts with its votes")
    return decision


def _proposal(repo, asset_id, steps, search, pin):
    from .video_actions import action_request
    from .video_events import _gap

    _pinned(search, "search_hash", pin, SEARCH)
    _check(
        search["decision"] == "candidate"
        and isinstance(search["results"], list)
        and len(search["results"]) == 1,
        "expected one video action proposal",
    )
    request = action_request(
        repo.path,
        asset_id,
        steps=steps,
        start_seconds=search["selector"]["start_seconds"],
        end_seconds=search["selector"]["end_seconds"],
        max_gap_seconds=search["max_gap_seconds"],
    )
    _check(
        all(search[k] == v for k, v in request.items() if k != "protocol_kind")
        and search["query_hash"] == digest(list(steps))
        and search["policy_hash"] == digest(search["policy"]),
        "video search does not match the current window or ordered query",
    )
    event = search["results"][0]
    refs = request["frame_refs"]
    lo, cut, last = (event[k] for k in ("first", "split", "last"))
    _check(
        all(type(i) is int for i in (lo, cut, last))
        and 0 <= lo <= cut - 2
        and cut + 1 <= last < len(refs)
    )
    times = [f["timestamp_seconds"] for f in refs]
    timestamps = {
        "start_seconds": times[lo],
        "last_before_seconds": times[cut - 1],
        "first_after_seconds": times[cut],
        "end_seconds": times[last],
    }
    samples = [
        {"frame_ref": refs[i], "step_index": int(i >= cut)} for i in range(lo, last + 1)
    ]
    _check(
        event["event_hash"]
        == digest(
            [
                request["request_hash"],
                search["query_hash"],
                search["policy_hash"],
                {k: v for k, v in event.items() if k != "event_hash"},
            ]
        )
        and _number(event["score"])
        and event["score"] == search["candidate_score"]
        and _number(search["exclusive_threshold"])
        and event["score"] > search["exclusive_threshold"]
        and all(event[k] == v for k, v in timestamps.items())
        and event["step_sample_counts"] == [cut - lo, last + 1 - cut]
        and digest(event["samples"]) == digest(samples)
        and all(
            _gap(times[i - 1], times[i]) <= request["max_gap_seconds"]
            for i in range(lo + 1, last + 1)
        ),
        "video proposal disagrees with its samples or acceptance rule",
    )
    return request, event, timestamps


def record_action_evidence(
    repo,
    *,
    asset_id,
    steps,
    search,
    search_hash,
    confirmation=None,
    confirmation_hash=None,
):
    """Bind a trusted action search to committed ARA samples without promoting it.

    Hash pins come from the trusted scoring host. This operation checks evidence
    and receipt consistency. It cannot attest to a reviewer's identity.
    """
    with _repository_lock(repo.path):
        try:
            request, event, timestamps = _proposal(
                repo, asset_id, steps, search, search_hash
            )
            decision = _confirmation(search, event, confirmation, confirmation_hash)
        except (
            KeyError,
            TypeError,
            ValueError,
            AttributeError,
            OverflowError,
            RecursionError,
        ):
            raise ResearchGitError("invalid video action receipt") from None
        graph = _Graph(repo)
        graph.active(asset_id, "source_snapshot")
        frame_ids = sorted({r["evidence_id"] for r in request["frame_refs"]})
        for ref in frame_ids:
            graph.active(ref, "evidence")
        payload = {
            "protocol_kind": _ACTION,
            "result": f"Unverified visual transition between {timestamps['last_before_seconds']}s and {timestamps['first_after_seconds']}s. Second reading {decision}. Sampled observations only.",
            "verification_status": "unverified_observation",
            "asset_id": asset_id,
            "source_content_hash": request["source_content_hash"],
            "stream_index": request["stream_index"],
            "time_origin": request["time_origin"],
            "request_hash": request["request_hash"],
            "query_hash": search["query_hash"],
            "search_hash": search_hash,
            "policy_hash": search["policy_hash"],
            "event_hash": event["event_hash"],
            "confirmation_hash": confirmation_hash,
            "confirmation": decision,
            "samples": event["samples"],
            "step_sample_counts": event["step_sample_counts"],
            "audio_inspected": False,
            "continuous_coverage_established": False,
            **timestamps,
        }
        return repo.record(
            "evidence",
            payload,
            state="completed",
            relations=[
                {"type": "depends_on", "target": asset_id},
                *({"type": "derived_from", "target": ref} for ref in frame_ids),
            ],
        )
