"""Find ordered runs of sparse, verified frame locators across video assets.

Only the search index and the live repository supply samples. A hit is a
retrieval hint. The interval between two sampled PTS is never observed here.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import replace
from decimal import Decimal
from functools import partial
from math import dist
from pathlib import Path
from typing import Any

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from ai_scientist.utils.semantic_memory import estimate_text_tokens

from .research_git import ResearchGitError, _repository_read_lock
from .research_vcs import ResearchRepository
from .video_evidence import TIME_ORIGIN, _VideoArtifacts, _number
from .video_semantic import (
    _MAX_FRAMES,
    _cited,
    _features,
    _point,
    _sample_key,
    _score,
    _terms,
    _timed_text,
    _visual,
)
from .video_vectors import _ids, _load


def _queries(query, steps, deep):
    if (
        isinstance(steps, (str, bytes))
        or not isinstance(steps, Sequence)
        or (query is None and not 2 <= len(steps) <= 6)
        or (query is not None and steps)
    ):
        raise ResearchGitError("provide one text query or 2-6 ordered event steps")
    values = [query] if query is not None else list(steps)
    if any(not isinstance(v, str) or not v.strip() or len(v) > 512 for v in values):
        raise ResearchGitError("each event query must contain 1-512 characters")
    try:
        commitment = digest(query if query is not None else values)
    except ValueError:
        raise ResearchGitError("invalid text in video event query") from None
    labels = values if deep else [tuple(_features(_terms(v))) for v in values]
    if not all(labels):
        raise ResearchGitError("each event step needs at least one searchable term")
    if any(a == b for a, b in zip(labels, labels[1:])):
        raise ResearchGitError("use min_samples for adjacent identical event steps")
    return labels, commitment


def _gap(first, second):
    # Respect inclusive decimal thresholds at boundaries such as 0.3 -> 0.4.
    return float(Decimal(str(second)) - Decimal(str(first)))


def _visuals(state, frames, gap):
    previous, visuals = {}, {}
    for row in frames:
        frame = row["frame_ref"]
        key = _sample_key(frame, row["region"])
        if key in visuals:
            continue
        timestamp, roi = key
        prior = previous.get(roi)
        before = None
        if prior and _gap(prior["timestamp_seconds"], timestamp) <= gap:
            before = state.rgb[prior["artifact_hash"]]
        visual = _visual(state.rgb[frame["artifact_hash"]], before)
        if "change" in visual["tags"]:
            visual["previous_frame_ref"] = prior
        visuals[key] = visual
        previous[roi] = frame
    return visuals


def _localized_cues(state, query, frames):
    # Limit *after* spatial filtering. Two high-scoring global captions
    # must not displace a crop's own timestamped OCR match.
    full = [row for row in frames if not row["region"]]
    cropped = [row for row in frames if row["region"]]
    if full:
        yield from _timed_text(state, query, full)
    if cropped:
        ocr = [cue for cue in state.segments if cue["ocr_evidence_id"]]
        yield from _timed_text(replace(state, segments=ocr), query, cropped)


def _text_hits(state, frames, visuals, terms, start, end, minimum):
    """Keep exact locators only. Multi-frame prose does not localize a step."""
    query = set(terms)
    citations = _cited(state, query, start, end)
    for row, cues in _localized_cues(state, query, frames):
        frame = row["frame_ref"]
        visual = visuals[_sample_key(frame, row["region"])]
        score = _score(query, _features(set(visual["tags"])))
        sources = {}
        if score >= minimum:
            tags = [
                tag for tag in visual["tags"] if query.intersection(_features({tag}))
            ]
            sources["visual"] = {"score": score, "tags": tags}
            if {"flash", "change"}.intersection(tags):
                sources["visual"]["previous_frame_ref"] = visual["previous_frame_ref"]
        for cue in cues:
            if cue["score"] >= minimum:
                sources["text"] = {
                    key: cue[key]
                    for key in ("index_ref", "segment_index", "text_kind", "score")
                }
                break
        findings = (
            hit for hit in citations[_point(frame)] if len(hit["frame_refs"]) == 1
        )
        best = max(findings, key=lambda hit: hit["score"], default=None)
        if best and best["score"] >= minimum:
            sources["observation"] = {
                key: best[key] for key in ("observation_ref", "finding_index", "score")
            }
        if sources:
            yield row, sources


def _deep_hits(frames, scores, minimum):
    for row in frames:
        score = scores[row["frame_ref"]["artifact_hash"]]
        if score >= minimum:
            yield row, {"embedding": {"score": score}}


def _margin_hit(winners, choices, embeddings, margin, rejected):
    """Compare against *every* different step, including subthreshold rivals."""
    if not choices:
        rejected["score"] += 1
        return None
    if len(winners) == 1:
        label, hit = winners[0]
        key = hit["frame_ref"]["artifact_hash"]
        runner = max(
            scores[key] for step, scores in embeddings.items() if step != label
        )
        separation = float(Decimal(str(hit["score"])) - Decimal(str(runner)))
        if separation >= margin:
            hit["sources"]["embedding"].update(
                runner_up_score=runner, margin=separation
            )
            return winners[0]
    rejected["margin"] += 1
    return None


def _timelines(
    state,
    labels,
    embeddings,
    start,
    end,
    gap,
    minimum,
    margin,
    rejected,
    *,
    temporal=False,
):
    """Resolve all steps at every PTS before applying any event limit."""
    frames = [
        row
        for row in state.frames
        if start <= row["frame_ref"]["timestamp_seconds"] < end
    ]
    visuals = {} if embeddings else _visuals(state, frames, gap)
    # Duplicated samples may carry different citations. Prefer the strongest
    # supported locator for each step, retaining separate times and regions.
    candidates = defaultdict(dict)
    for label in dict.fromkeys(labels):
        matches = (
            _deep_hits(frames, embeddings[label], minimum)
            if embeddings
            else _text_hits(state, frames, visuals, label, start, end, minimum)
        )
        for row, sources in matches:
            frame = row["frame_ref"]
            options = candidates[_sample_key(frame, row["region"])]
            strength = max(source["score"] for source in sources.values())
            rank = (strength, len(sources))
            if label not in options or rank > options[label][0]:
                options[label] = (
                    rank,
                    {"frame_ref": frame, "score": strength, "sources": sources},
                )

    # Keep *misses* too. A sampled negative is a boundary even within max_gap.
    timelines = defaultdict(dict)
    for row in frames:
        key = _sample_key(row["frame_ref"], row["region"])
        timestamp, roi = key
        if timestamp in timelines[roi]:
            continue
        choices = candidates[key]
        best = max((rank for rank, hit in choices.values()), default=None)
        winners = [
            (label, hit) for label, (rank, hit) in choices.items() if rank == best
        ]
        # A single ambiguous cue such as "red and blue" cannot establish order.
        if margin or temporal:
            # Keep strict winners until both sides of a transition are known.
            timelines[roi][timestamp] = _margin_hit(
                winners, choices, embeddings, 0 if temporal else margin, rejected
            )
        else:
            timelines[roi][timestamp] = winners[0] if len(winners) == 1 else None
    return timelines


def _filter_peaks(timeline, gap, drop, rejected):
    """Compare strict winners of the same step in one sampled time block.

    The timeline already represents one scoped stream and ROI. Misses still
    split events, but only a sampling gap starts a fresh comparison block.
    """
    blocks = []
    previous = None
    for stamp, hit in timeline.items():
        if previous is None or _gap(previous, stamp) > gap:
            blocks.append([])
        if hit:
            blocks[-1].append((stamp, *hit))
        previous = stamp
    for block in blocks:
        peaks = {}
        for _, label, sample in block:
            if label not in peaks or sample["score"] > peaks[label]["score"]:
                peaks[label] = sample
        for stamp, label, sample in block:
            peak = peaks[label]
            distance = _gap(sample["score"], peak["score"])
            if distance > drop:
                timeline[stamp] = None
                rejected["peak"] += 1
            else:
                sample["sources"]["embedding"].update(
                    peak_score=peak["score"],
                    peak_frame_ref=peak["frame_ref"],
                    peak_drop=distance,
                )


def _transition_margins(groups):
    # Give both phases the same weight even when one was sampled more often.
    leads = [
        sum(Decimal(str(s["sources"]["embedding"]["margin"])) for s in group)
        / len(group)
        for group in groups
    ]
    return {
        "step_margins": list(map(float, leads)),
        "transition_margins": [float((a + b) / 2) for a, b in zip(leads, leads[1:])],
    }


def _step_contrasts(groups, *, labels, embeddings, minimum):
    """Require each prompt to peak in its own phase, in both time directions."""
    baselines, lifts = [], []
    for i, label in enumerate(labels):
        scores = embeddings[label]

        def mean(group):
            return sum(
                Decimal(str(scores[s["frame_ref"]["artifact_hash"]])) for s in group
            ) / len(group)

        baseline = max(
            [Decimal(str(minimum))]
            + [mean(groups[j]) for j in (i - 1, i + 1) if 0 <= j < len(groups)]
        )
        baselines.append(float(baseline))
        lifts.append(float(mean(groups[i]) - baseline))
    return {"step_baselines": baselines, "step_lifts": lifts}


def _visual_split(left, right, *, vectors, drift, rejected):
    """Split same-label runs at visual changes, retaining both sides as samples."""
    a = vectors[left["frame_ref"]["artifact_hash"]]
    b = vectors[right["frame_ref"]["artifact_hash"]]
    # Squared chord / 2 is cosine distance on the index's unit sphere.
    # Identical points yield exactly zero even at the strictest threshold.
    if round(min(2.0, dist(a, b) ** 2 / 2), 12) > drift:
        rejected["visual_splits"] += 1
        return True
    return False


def _accept_transitions(groups, *, margin, rejected, contrasts=None):
    transitions = _transition_margins(groups)["transition_margins"]
    failed = sum(value < margin for value in transitions)
    if failed:
        rejected["transitions"] += failed
        rejected["sequences"] += 1
        return False
    if contrasts is not None:
        weak = sum(value < margin for value in contrasts(groups)["step_lifts"])
        if weak:
            rejected["contrast_steps"] += weak
            rejected["contrast_sequences"] += 1
            return False
    return True


def _sequences(timeline, labels, gap, minimum, *, accept=None, split=None):
    """Match adjacent, maximal runs. Do not reuse an endpoint in another event."""
    runs = []
    previous = None
    for timestamp, hit in timeline.items():
        if not hit or (previous is not None and _gap(previous, timestamp) > gap):
            runs.append((None, []))
        previous = timestamp
        if not hit:
            continue
        label, sample = hit
        if (
            not runs
            or runs[-1][0] != label
            or (split is not None and split(runs[-1][1][-1], sample))
        ):
            runs.append((label, []))
        runs[-1][1].append(sample)
    i, n = 0, len(labels)
    while i + n <= len(runs):
        window = runs[i : i + n]
        if [key for key, _ in window] == labels:
            groups = [samples for _, samples in window]
            if sum(map(len, groups)) >= minimum and (accept is None or accept(groups)):
                yield groups
                i += n
                continue
        i += 1


def _event(
    state,
    roi,
    groups,
    commitment,
    *,
    temporal_margin=None,
    contrasts=None,
    continuous=None,
):
    samples = [
        {"step_index": step, **row}
        for step, group in enumerate(groups)
        for row in group
    ]
    timestamps = [row["frame_ref"]["timestamp_seconds"] for row in samples]
    means = [sum(h["score"] for h in group) / len(group) for group in groups]
    # Long runs should still fit in context. Preserve both observed endpoints
    # per step and commit to the complete trace so it can be recomputed.
    shown = samples
    if len(samples) > 16:
        shown = [
            {"step_index": step, **hit}
            for step, group in enumerate(groups)
            for hit in ([group[0], group[-1]] if len(group) > 1 else group)
        ]
    result = {
        "asset_id": state.header["asset_id"],
        "source_content_hash": state.header["source_content_hash"],
        "stream_index": state.header["stream_index"],
        "roi": dict(roi) if roi else None,
        "query_hash": commitment,
        "start_seconds": timestamps[0],
        "end_seconds": timestamps[-1],
        "max_observed_gap_seconds": max(
            (_gap(a, b) for a, b in zip(timestamps, timestamps[1:])), default=0
        ),
        "sample_count": len(samples),
        "step_sample_counts": list(map(len, groups)),
        "step_scores": [round(mean, 6) for mean in means],
        "score": round(sum(means) / len(means), 6),
        "samples": shown,
        "omitted_sample_count": len(samples) - len(shown),
        "trace_hash": digest(samples),
    }
    if temporal_margin is not None:
        result["temporal"] = {
            **_transition_margins(groups),
            "weak_sample_count": sum(
                hit["sources"]["embedding"]["margin"] < temporal_margin
                for hit in samples
            ),
        }
    if contrasts is not None:
        result["high_precision"] = contrasts(groups)
    if continuous is not None:
        result["continuous"] = continuous
    return {**result, "event_hash": digest(result)}


def search_video_events(
    repo: str | Path,
    query: str | None = None,
    *,
    steps: Sequence[str] = (),
    index: str | Path,
    index_hash: str | None = None,
    asset_ids: Sequence[str] = (),
    start_seconds: float = 0,
    end_seconds: float | None = None,
    max_gap_seconds: float = 2.0,
    min_samples: int = 2,
    min_score: float | None = None,
    min_margin: float | None = None,
    temporal: bool = False,
    max_peak_drop: float | None = None,
    high_precision: bool = False,
    continuous: bool = False,
    max_visual_drift: float | None = None,
    limit: int = 4,
    budget_tokens: int = 4096,
    model_dir: str | Path | None = None,
    encoder: Any = None,
) -> dict[str, Any]:
    """Find one text cue or a sequence of 2-6 steps on [start, end).

    The first and last matched PTS are inclusive event bounds. Every step
    requires a distinct sample. The minimum count is for the whole event.
    A local deep index uses raw cosine scores in place of lexical features.
    Ordered deep queries default to a 0.05 gap over the strongest competing
    step. Set min_margin=0 to restore the earlier score-only selection.
    With temporal=True, min_margin applies to each adjacent pair of steps.
    Keep samples within max_peak_drop of their step's strongest local win.
    With high_precision=True, also split visually dissimilar samples of a
    step and require the prompt to beat its score on either adjacent step
    and the minimum score by min_margin. This implies temporal scoring.
    With continuous=True, require two samples per phase and an adaptive
    minimum change in relative prompt lead (override with min_margin).
    """
    selected = _ids(asset_ids, required=False)
    if model_dir is not None and encoder is not None:
        raise ResearchGitError("provide a model directory or a local encoder")
    deep = model_dir is not None or encoder is not None
    labels, commitment = _queries(query, steps, deep)
    ordered_deep = deep and len(labels) > 1
    if type(temporal) is not bool or (temporal and not ordered_deep):
        raise ResearchGitError("temporal scoring requires ordered deep video steps")
    if type(high_precision) is not bool or (high_precision and not ordered_deep):
        raise ResearchGitError("high precision requires ordered deep video steps")
    temporal = temporal or high_precision
    if type(continuous) is not bool or (continuous and (not ordered_deep or temporal)):
        raise ResearchGitError(
            "continuous requires ordered deep steps without temporal or high precision"
        )
    adaptive = continuous and min_margin is None
    if max_visual_drift is not None and (
        not high_precision
        or type(max_visual_drift) not in (int, float)
        or not 0 <= max_visual_drift <= 2
    ):
        raise ResearchGitError(
            "visual drift requires high precision and a value from 0 to 2"
        )
    drift = 0.05 if max_visual_drift is None else float(max_visual_drift)
    if max_peak_drop is not None and (
        not temporal
        or type(max_peak_drop) not in (int, float)
        or not 0 <= max_peak_drop <= 1
    ):
        raise ResearchGitError(
            "peak drop requires temporal scoring and a value from 0 to 1"
        )
    drop = 0.05 if max_peak_drop is None else float(max_peak_drop)
    if min_margin is None:
        min_margin = 0.05 if ordered_deep else 0.0
    if type(min_margin) not in (float, int) or not 0 <= min_margin <= 2:
        raise ResearchGitError("video event margin must be between 0 and 2")
    if min_margin and not ordered_deep:
        raise ResearchGitError("a positive margin requires ordered deep video steps")
    margin = float(min_margin)
    if type(limit) is not int or not 1 <= limit <= 16:
        raise ResearchGitError("video event limit must be 1-16")
    if type(budget_tokens) is not int or not 1 <= budget_tokens <= 8192:
        raise ResearchGitError("video event budget must be 1-8192 tokens")
    if type(min_samples) is not int or not 1 <= min_samples <= _MAX_FRAMES:
        raise ResearchGitError(f"video event sample minimum must be 1-{_MAX_FRAMES}")
    start = _number(start_seconds, "start_seconds")
    end = None if end_seconds is None else _number(end_seconds, "end_seconds")
    gap = _number(max_gap_seconds, "max_gap_seconds", positive=True)
    if min_score is None:
        min_score = 0.20 if continuous else (0.25 if deep else 1.0)
    minimum = _number(min_score, "min_score", positive=True)
    if minimum > 1:
        raise ResearchGitError("video event minimum score must be at most 1")

    repository = ResearchRepository(repo)
    with _repository_read_lock(repository.path):
        artifacts = _VideoArtifacts(repository)
        if deep:
            from .video_deep import _load as load_deep, _text_scores

            live, states, pin, active = load_deep(
                repository,
                artifacts,
                index,
                index_hash,
                model_dir=model_dir,
                encoder=encoder,
            )
        else:
            live, states, pin = _load(repository, artifacts, index, index_hash)
        if not set(selected) <= states.keys():
            raise ResearchGitError("requested asset is outside the video event index")
        assets = selected or sorted(states)
        duration = max(live["assets"][asset]["duration_seconds"] for asset in assets)
        if end is None:
            end = duration
        if not start < end <= duration:
            raise ResearchGitError(
                "video event interval must be within the selected duration"
            )
        embeddings = {}
        if deep:
            embeddings = {
                label: _text_scores(live, active, label)
                for label in dict.fromkeys(labels)
            }
        events = []
        rejected = Counter()
        split = contrasts = None
        if high_precision:
            split = partial(
                _visual_split, vectors=live["vectors"], drift=drift, rejected=rejected
            )
            contrasts = partial(
                _step_contrasts, labels=labels, embeddings=embeddings, minimum=minimum
            )
        accept = (
            partial(
                _accept_transitions,
                margin=margin,
                rejected=rejected,
                contrasts=contrasts,
            )
            if temporal
            else None
        )
        for asset in assets:
            state = states[asset]
            if continuous:
                from .video_continuous import continuous_sequences

                for roi, groups, details in continuous_sequences(
                    state.frames,
                    embeddings,
                    labels,
                    start,
                    end,
                    lambda a, b: _gap(a, b) > gap,
                    minimum,
                    min_samples,
                    None if adaptive else margin,
                    rejected,
                    vectors=live["vectors"],
                ):
                    events.append(
                        _event(state, roi, groups, commitment, continuous=details)
                    )
                continue
            timelines = _timelines(
                state,
                labels,
                embeddings,
                start,
                end,
                gap,
                minimum,
                margin,
                rejected,
                temporal=temporal,
            )
            for roi, timeline in timelines.items():
                if temporal:
                    _filter_peaks(timeline, gap, drop, rejected)
                for groups in _sequences(
                    timeline, labels, gap, min_samples, accept=accept, split=split
                ):
                    events.append(
                        _event(
                            state,
                            roi,
                            groups,
                            commitment,
                            temporal_margin=margin if temporal else None,
                            contrasts=contrasts,
                        )
                    )

    events.sort(
        key=lambda e: (
            -e["score"],
            -e["sample_count"],
            e["max_observed_gap_seconds"],
            e["asset_id"],
            e["start_seconds"],
            e["event_hash"],
        )
    )
    results = []
    skipped = cost = 0
    for event in events:
        if len(results) >= limit:
            break
        tokens = estimate_text_tokens({"results": [*results, event]})
        if tokens > budget_tokens:
            skipped += 1
            continue
        results.append(event)
        cost = tokens
    report = {
        "protocol_kind": "xscientist.video-event-search.v1",
        "index_hash": pin,
        "time_origin": TIME_ORIGIN,
        "mode": "deep" if deep else "text",
        "query_hash": commitment,
        "step_count": len(labels),
        "asset_ids": assets,
        "selector": {"start_seconds": start, "end_seconds": end},
        "max_gap_seconds": gap,
        "min_samples": min_samples,
        "min_score": minimum,
        "limit": limit,
        "budget_tokens": budget_tokens,
        "estimated_tokens": cost,
        "event_count": len(events),
        "omitted_count": len(events) - len(results),
        "skipped_for_budget": skipped,
        "results": results,
        "coverage_kind": "sparse_frames",
        "continuous_coverage_established": False,
        "audio_inspected": False,
        "score_kind": "cosine" if deep else "best_source_term_coverage",
        "limitations": (
            "Bounds use first and last matched PTS. Unsampled intervals remain unknown. "
            "A miss, tied step or excessive gap breaks the run. Scores average sample "
            "scores per step, then weight steps equally. Text and model hits are "
            "unverified. Cosine cutoffs require calibration for the selected model."
        ),
    }
    if continuous:
        report["continuous"] = {
            "strategy": "centered_phase_leads_v2",
            "min_samples_per_step": 2,
            "min_lead_change": None if adaptive else margin,
            "adaptive": adaptive,
            "sample_breaks": rejected["breaks"],
            "rejected_short_sequences": rejected["short"],
            "rejected_weak_sequences": rejected["weak"],
        }
        report["limitations"] = (
            "Sustained changes in relative scores are retrieval hints. A prompt can "
            "lose on raw scores throughout. Camera motion and unrelated scenes can "
            "cause changes. Bounds bracket sampled frames only. Unsampled intervals "
            "and actual action continuity remain unknown."
        )
    elif temporal:
        report.update(
            min_margin=margin,
            filtered_below_min_score=rejected["score"],
            temporal={
                "strategy": "local_peaks_and_transition_margins",
                "max_peak_drop": drop,
                "filtered_below_peak": rejected["peak"],
                "filtered_ties": rejected["margin"],
                "rejected_sequences": rejected["sequences"],
                "rejected_transitions": rejected["transitions"],
            },
        )
        report["limitations"] += (
            " Peak references can lie outside the matched event, within the same "
            "sampling block. Stronger occurrences can suppress weaker repeats. "
            "Each adjacent pair must meet the minimum mean lead, with equal weight per step."
        )
    elif margin:
        report.update(
            min_margin=margin,
            filtered_for_margin=rejected["margin"],
            filtered_below_min_score=rejected["score"],
        )
        report["limitations"] += (
            " Samples too close to another step in cosine score break the run. "
            "Filter counts refer to distinct timestamps per asset and region."
        )
    if high_precision:
        report["high_precision"] = {
            "strategy": "visual_splits_and_adjacent_step_lifts",
            "max_visual_drift": drift,
            "visual_splits": rejected["visual_splits"],
            "rejected_steps": rejected["contrast_steps"],
            "rejected_sequences": rejected["contrast_sequences"],
        }
        report["limitations"] += (
            " Visual changes can split a genuine step. Each prompt must clear"
            " the score floor and its mean on each neighboring phase by min_margin."
            " These contrasts cannot establish that a queried subject is present."
        )
    if deep:
        report.update(
            {
                k: live[k]
                for k in (
                    "vector_space",
                    "dimensions",
                    "space_hash",
                    "model_hash",
                    "preprocessing_hash",
                )
            }
        )
    return {**report, "search_hash": digest(report)}
