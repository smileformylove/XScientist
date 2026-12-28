"""Evidence-bound searches for a single two-phase action in a sampled interval."""

from __future__ import annotations

import math
import re
from contextlib import ExitStack
from statistics import mean, median

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest

from .research_git import ResearchGitError, _repository_read_lock
from .research_vcs import ResearchRepository
from .video_action_calibration import SEARCH, calibration_threshold, _hash, _require
from .video_deep import _normal
from .video_evidence import TIME_ORIGIN, _VideoArtifacts, _number
from .video_events import _gap, _queries
from .video_region import _decode, normalize_roi
from .video_vectors import _collect, _ids

REQUEST = "xscientist.video-action-request.v1"
REVIEW = "xscientist.video-action-review.v1"
STRATEGY = "ordered_clip_contrast_v1"


def _window(repo, asset_id, steps, start, end, gap, stack=None):
    ids = _ids([asset_id], required=True)
    labels, _ = _queries(None, steps, True)
    _require(
        len(labels) == 2
        and labels[0].strip().casefold() != labels[1].strip().casefold(),
        "an action requires two distinct steps",
    )
    start = _number(start, "start_seconds")
    gap = _number(gap, "max_gap_seconds", positive=True)
    repository = ResearchRepository(repo)
    with _repository_read_lock(repository.path):
        artifacts = _VideoArtifacts(repository)
        manifest, states = _collect(repository, ids, artifacts)
        source = manifest["assets"][asset_id]
        duration = source["duration_seconds"]
        end = duration if end is None else _number(end, "end_seconds")
        _require(start < end <= duration, "action interval must fall within the source")
        refs = {}
        for row in states[asset_id].frames:
            frame = row["frame_ref"]
            t = frame["timestamp_seconds"]
            if row["region"] is None and start <= t < end:
                refs.setdefault(t, frame)
        _require(
            1 <= len(refs) <= 32,
            "choose a window with 1-32 distinct full-frame samples",
        )
        frames = [refs[t] for t in sorted(refs)]
        images = []
        if stack is not None:
            for frame in frames:
                image = stack.enter_context(
                    _decode(artifacts.frame_bytes(frame["artifact_hash"]))
                )
                image.info.clear()
                images.append(image)
    # Sorting by hash hides query direction. A reverse query can reuse exactly
    # the same observations. No human annotations or unobserved frames enter.
    request = {
        "protocol_kind": REQUEST,
        "asset_id": asset_id,
        "source_content_hash": source["source_content_hash"],
        "stream_index": source["stream_index"],
        "time_origin": TIME_ORIGIN,
        "selector": {"start_seconds": start, "end_seconds": end},
        "max_gap_seconds": gap,
        "frame_refs": frames,
        "label_hashes": sorted(map(digest, labels)),
        "states": {
            "A": "first label hash",
            "B": "second label hash",
            "?": "unknown, both or neither",
        },
    }
    return {**request, "request_hash": digest(request)}, images


def action_request(
    repo, asset_id, *, steps, start_seconds=0, end_seconds=None, max_gap_seconds=2.0
):
    """Prepare a direction-blind manifest. The host decides which pixels may leave."""
    return _window(repo, asset_id, steps, start_seconds, end_seconds, max_gap_seconds)[
        0
    ]


def _review_states(review, pin, request, steps):
    try:
        valid = (
            isinstance(review, dict)
            and set(review) == {"protocol_kind", "request_hash", "reviewer", "states"}
            and review["protocol_kind"] == REVIEW
            and review["request_hash"] == request["request_hash"]
            and isinstance(review["reviewer"], str)
            and re.fullmatch("[A-Za-z0-9][A-Za-z0-9._/-]{0,95}", review["reviewer"])
            and isinstance(review["states"], str)
            and len(review["states"]) == len(request["frame_refs"])
            and set(review["states"]) <= set("AB?")
            and _hash(pin)
            and digest(review) == pin
        )
    except (TypeError, ValueError, RecursionError):
        valid = False
    _require(valid, "expected a pinned, complete review of this exact action request")
    order = request["label_hashes"]
    return [
        0 if s == "?" else 1 if order["AB".index(s)] == digest(steps[0]) else -1
        for s in review["states"]
    ]


def _space(encoder):
    try:
        model, pre, name, dims = (
            encoder.model_hash,
            encoder.preprocessing_hash,
            encoder.vector_space,
            encoder.dimensions,
        )
        if not (
            _hash(model)
            and _hash(pre)
            and isinstance(name, str)
            and 0 < len(name) <= 128
            and type(dims) is int
            and 2 <= dims <= 4096
            and callable(encoder.encode_clip)
            and callable(encoder.encode_text)
        ):
            raise ValueError
        return digest([model, pre, name, dims])
    except Exception:
        raise ResearchGitError("invalid native video encoder metadata") from None


def _clip_scores(images, encoder, steps, width):
    try:
        text = [
            _normal(encoder.encode_text(label), encoder.dimensions) for label in steps
        ]
        scores = []
        for i in range(len(images) - width + 1):
            vector = _normal(
                encoder.encode_clip(images[i : i + width]), encoder.dimensions
            )
            scores.append(
                [
                    round(
                        math.fsum(a * b for a, b in zip(vector, label, strict=True)), 10
                    )
                    for label in text
                ]
            )
        return scores
    except Exception:
        raise ResearchGitError(
            "cannot score the ordered video clips in the selected space"
        ) from None


def _contrast(scores, cut, width):
    # Each joint clip lies wholly on one side. Overlapping clips crossing
    # the candidate split would contaminate both phase means.
    left = scores[: cut - width + 1]
    right = scores[cut:]
    a = [x - y for x, y in left]
    b = [y - x for x, y in right]
    delta = mean(a) + mean(b)
    local = a[-1] + b[0]
    if min(delta, local, median(a) + median(b)) <= 0:
        return 0.0
    if mean(x for x, y in left) <= 0 or mean(y for x, y in right) <= 0:
        return 0.0
    # Compare to the counterfactual reversed order on exactly these clips.
    # A fixed prompt preference cancels. Discordant pairs reduce the score.
    support = mean(int(x + y > 0) for x in a for y in b)
    return max(0.0, min(delta, local) * max(0, 2 * support - 1) / 4)


def _agreement(states, cut):
    a, b = states[:cut], states[cut:]
    if (
        a[-1] != 1
        or b[0] != -1
        or a.count(1) < 2
        or b.count(-1) < 2
        or a.count(-1) > len(a) // 5
        or b.count(1) > len(b) // 5
    ):
        return 0.0
    first = a.count(1) / len(a)
    second = b.count(-1) / len(b)
    return min(first, second) if min(first, second) >= 0.6 else 0.0


def _track_support(track, index, explicit):
    if track is None:
        return 1.0
    frames = track["frames"]
    before, after = frames[index - 1 : index + 1]
    reliable = (
        after["status"] == "tracked"
        and not after["break_before"]
        and before["track_id"] is not None
        and before["track_id"] == after["track_id"]
        and after["confidence"] >= 0.5
        and after["relative_motion"] is not None
    )
    if explicit and (not reliable or after["track_id"] != frames[0]["track_id"]):
        return 0.0
    if not reliable:
        return 1.0
    # Motion can only break a close semantic tie. Pan compensation is
    # provided by the tracker. Unavailable tracks have no motion vote.
    return 1 + 0.12 * min(1, after["relative_motion"] / 0.03) * after["confidence"]


def _propose(images, times, steps, encoder, states, track, explicit, gap):
    best, trace = None, []
    starts = (
        [0]
        + [i for i in range(1, len(times)) if _gap(times[i - 1], times[i]) > gap]
        + [len(times)]
    )
    for lo, hi in zip(starts, starts[1:]):
        n = hi - lo
        if n < 4:
            continue
        width = 3 if encoder is not None and n >= 8 else 2
        clips = (
            _clip_scores(images[lo:hi], encoder, steps, width)
            if encoder is not None
            else None
        )
        votes = states[lo:hi] if states is not None else None
        trace.append(
            {
                "first": lo,
                "last": hi - 1,
                "clip_width": width if clips else None,
                "cosines": clips,
            }
        )
        for k in range(width, n - width + 1):
            raw = _contrast(clips, k, width) if clips else None
            agreement = _agreement(votes, k) if votes is not None else None
            strength = (
                raw
                if agreement is None
                else agreement if raw is None else raw * agreement
            )
            weight = _track_support(track, lo + k, explicit)
            score = round(min(1.0, strength * weight), 10)
            if score > 0 and (best is None or score > best["score"]):
                best = {
                    "first": lo,
                    "split": lo + k,
                    "last": hi - 1,
                    "score": score,
                    "clip_contrast": raw,
                    "review_agreement": agreement,
                    "tracking_weight": weight,
                }
    return best, trace


def search_video_actions(
    repo,
    asset_id,
    *,
    steps,
    start_seconds=0,
    end_seconds=None,
    max_gap_seconds=2.0,
    model_dir=None,
    encoder=None,
    tracking=False,
    box=None,
    review=None,
    review_hash=None,
    calibration=None,
    calibration_hash=None,
):
    """Score one two-phase interval. Uncalibrated output is for screening."""
    _require(
        type(tracking) is bool and (box is None or tracking),
        "target box requires tracking",
    )
    _require(
        not (model_dir is not None and encoder is not None),
        "provide one temporal encoder",
    )
    if box is not None:
        box = normalize_roi(box)
    if model_dir is not None:
        from .video_native import LocalVideoEncoder

        encoder = LocalVideoEncoder(model_dir)
    _require(
        encoder is not None or review is not None,
        "provide a clip encoder or a pinned visual review",
    )
    space = _space(encoder) if encoder is not None else None
    with ExitStack() as stack:
        req, images = _window(
            repo, asset_id, steps, start_seconds, end_seconds, max_gap_seconds, stack
        )
        refs = req["frame_refs"]
        times = [r["timestamp_seconds"] for r in refs]
        votes = None
        if review is not None or review_hash is not None:
            votes = _review_states(review, review_hash, req, steps)
        track = None
        if tracking and len(times) > 1:
            _require(
                all(
                    _gap(a, b) <= req["max_gap_seconds"]
                    for a, b in zip(times, times[1:])
                ),
                "track one contiguous window within max_gap_seconds",
            )
            from .video_tracking import track_video_target

            track = track_video_target(images, times, box=box)
        policy = {
            "strategy": STRATEGY,
            "space_hash": space,
            "reviewer_hash": digest(review["reviewer"]) if review else None,
            "tracking": "explicit" if box else "auto" if tracking else "disabled",
        }
        if track:
            policy["tracker"] = {
                k: track[k] for k in ("strategy", "opencv_version", "numpy_version")
            }
        policy_hash = digest(policy)
        threshold = calibration_threshold(
            calibration, calibration_hash, policy_hash, req["source_content_hash"]
        )
        best, trace = _propose(
            images,
            times,
            steps,
            encoder,
            votes,
            track,
            box is not None,
            req["max_gap_seconds"],
        )
        if encoder is not None:
            _require(
                space == _space(encoder), "temporal encoder changed during the search"
            )
    strength = best["score"] if best else 0.0
    accepted = strength > threshold
    results = []
    if accepted:
        lo, cut, last = best["first"], best["split"], best["last"]
        event = {
            **best,
            "start_seconds": times[lo],
            "end_seconds": times[last],
            "last_before_seconds": times[cut - 1],
            "first_after_seconds": times[cut],
            "step_sample_counts": [cut - lo, last + 1 - cut],
            "samples": [
                {"step_index": int(i >= cut), "frame_ref": refs[i]}
                for i in range(lo, last + 1)
            ],
        }
        results.append(
            {
                **event,
                "event_hash": digest(
                    [req["request_hash"], digest(list(steps)), policy_hash, event]
                ),
            }
        )
    report = {
        **req,
        "protocol_kind": SEARCH,
        "query_hash": digest(list(steps)),
        "policy": policy,
        "policy_hash": policy_hash,
        "review_hash": review_hash,
        "track": track,
        "box": box,
        "calibration_hash": calibration_hash,
        "exclusive_threshold": threshold,
        "candidate_score": strength,
        "trace": trace,
        "decision": (
            "candidate"
            if accepted
            else "below_threshold" if best else "insufficient_support"
        ),
        "results": results,
        "continuous_coverage_established": False,
        "audio_inspected": False,
        "limitations": "At most one proposed transition per window. Sparse sampled bounds are not action duration. Tracking and reviewer labels are fallible. Calibrate before comparing scores across tasks.",
    }
    return {**report, "search_hash": digest(report)}


def confirm_video_action(
    repo, asset_id, *, steps, search, search_hash, review, review_hash
):
    """Check one pinned proposal with a separate reading at its original split."""
    labels, query_hash = _queries(None, steps, True)
    try:
        if (
            not isinstance(search, dict)
            or not _hash(search_hash)
            or search["protocol_kind"] != SEARCH
            or search["search_hash"] != search_hash
            or digest({k: v for k, v in search.items() if k != "search_hash"})
            != search_hash
            or search["query_hash"] != query_hash
            or search["decision"] != "candidate"
            or not isinstance(search["results"], list)
            or len(search["results"]) != 1
        ):
            raise ValueError
        request = action_request(
            repo,
            asset_id,
            steps=labels,
            start_seconds=search["selector"]["start_seconds"],
            end_seconds=search["selector"]["end_seconds"],
            max_gap_seconds=search["max_gap_seconds"],
        )
        # Rebind to the current evidence before accepting any phase votes.
        event = search["results"][0]
        lo, cut, last = (event[k] for k in ("first", "split", "last"))
        identity = [
            request["request_hash"],
            query_hash,
            digest(search["policy"]),
            {k: v for k, v in event.items() if k != "event_hash"},
        ]
        if (
            any(
                search[k] != value
                for k, value in request.items()
                if k != "protocol_kind"
            )
            or search["policy_hash"] != identity[2]
            or event["event_hash"] != digest(identity)
            or any(type(i) is not int for i in (lo, cut, last))
            or not (0 <= lo <= cut - 2 and cut + 1 <= last < len(request["frame_refs"]))
        ):
            raise ValueError
        original_reviewer = search["policy"]["reviewer_hash"]
    except (
        KeyError,
        TypeError,
        ValueError,
        AttributeError,
        RecursionError,
        OverflowError,
    ):
        raise ResearchGitError(
            "expected one pinned action candidate on the current window"
        ) from None

    votes = _review_states(review, review_hash, request, labels)
    _require(
        review_hash != search.get("review_hash")
        and digest(review["reviewer"]) != original_reviewer,
        "provide a separate review with a distinct reviewer or protocol identifier",
    )
    # Unknowns count in the denominator. Never move a switch to fit a review.
    support = [votes[lo:cut].count(1), votes[cut : last + 1].count(-1)]
    counts = [cut - lo, last + 1 - cut]
    accepted = all(2 * yes > n for yes, n in zip(support, counts))
    record = {
        "protocol_kind": "xscientist.video-action-confirmation.v1",
        "search_hash": search_hash,
        "event_hash": event["event_hash"],
        "request_hash": request["request_hash"],
        "review_hash": review_hash,
        "step_sample_counts": counts,
        "step_support": support,
        "decision": "supported" if accepted else "insufficient_support",
        "limitations": "The host must verify review independence. Votes concern sampled frames only.",
    }
    return {**record, "confirmation_hash": digest(record)}
