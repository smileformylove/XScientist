"""Sustained phase changes from sparse, ordered deep video samples."""

from __future__ import annotations

from collections import defaultdict
from itertools import groupby, pairwise
from math import dist
from statistics import mean, median

from .video_semantic import _sample_key


def _blocks(frames, scores, start, end, gap, minimum, rejected):
    # A conflicting observation at the same PTS is a break, never two votes.
    timelines = defaultdict(dict)
    for row in frames:
        frame = row["frame_ref"]
        t, roi = _sample_key(frame, row["region"])
        if start <= t < end:
            prior = timelines[roi].setdefault(t, frame)
            if prior and prior["artifact_hash"] != frame["artifact_hash"]:
                timelines[roi][t] = None

    for roi, timeline in timelines.items():
        block = []
        previous = None
        for t, frame in sorted(timeline.items()):
            row = (
                {k: v[frame["artifact_hash"]] for k, v in scores.items()}
                if frame
                else {}
            )
            valid = bool(row) and max(row.values()) >= minimum
            if not valid:
                rejected["breaks"] += 1
            if block and (not valid or gap(previous, t)):
                yield roi, block
                block = []
            if valid:
                block.append((frame, row))
            previous = t
        if block:
            yield roi, block


def _offsets(block, keys):
    # Compare prompts within each frame to remove common lighting/scene
    # effects. Trim extremes before centering consistently biased prompts.
    centered = defaultdict(list)
    for _, row in block:
        baseline = mean(row.values())
        for k in keys:
            centered[k].append(row[k] - baseline)
    result = {}
    trim = len(block) // 8
    for k, values in centered.items():
        values.sort()
        lo, hi = values[trim], values[-trim - 1]
        midpoint = (lo + hi) / 2
        result[k] = (
            0.0 if lo < -0.005 and hi > 0.005 else max(-0.03, min(0.03, midpoint))
        )
    return result


def _runs(block, offsets, minimum):
    decisions = []
    for _, row in block:
        ranking = sorted(((v - offsets[k], k) for k, v in row.items()), reverse=True)
        score, key = ranking[0]
        decisions.append(key if score > ranking[1][0] and row[key] >= minimum else None)
    # Smooth one weak local reversal only with support on BOTH sides.
    smoothed = decisions.copy()
    for i in range(1, len(block) - 1):
        a, b, c = decisions[i - 1 : i + 2]
        if a is not None and a == c and b is not None and b != a:
            row = block[i][1]
            if row[a] >= minimum and row[b] - offsets[b] - row[a] + offsets[a] <= 0.02:
                smoothed[i] = a
    pos = 0
    for label, items in groupby(smoothed):
        end = pos + sum(1 for _ in items)
        yield label, pos, end
        pos = end


def _changes(block, vectors):
    """Distance at each boundary, aligned with the first sample after it."""
    if vectors is None:
        return [0.0] * len(block)
    images = (vectors[f["artifact_hash"]] for f, _ in block)
    return [0.0] + [
        round(min(2.0, dist(a, b) ** 2 / 2), 12) for a, b in pairwise(images)
    ]


def _visual_candidate(block, changes, labels, minimum):
    # A single sharp visual cut can localize a switch even when successive
    # frame winners oscillate. Require sustained text support on both sides.
    if len(labels) != 2 or len(block) < 6:
        return None
    cut = max(range(1, len(changes)), key=changes.__getitem__)
    if cut < 3 or len(block) - cut < 3:
        return None
    if changes[cut] < max(0.05, 2 * median(changes[1:])):
        return None
    a, b = labels
    leads = [row[a] - row[b] for _, row in block]
    # A large scene cut can be unrelated to the queried action. Do not
    # let it stand in for a prompt that loses on most of its own phase.
    if median(leads[:cut]) <= 0 or median(leads[cut:]) >= 0:
        return None
    if median(leads[:cut]) - median(leads[cut:]) < 0.02:
        return None
    for i, (_, row) in enumerate(block):
        score = row[a if i < cut else b]
        if score < minimum or score < max(row.values()) - 0.06:
            return None
    return [0, cut, len(block)]


def _biased_candidate(block, labels, minimum):
    """Detect a persistent shift even when a single prompt wins throughout."""
    if len(labels) != 2 or len(block) < 6:
        return None
    a, b = labels
    leads = [row[a] - row[b] for _, row in block]
    if min(leads) <= 0 <= max(leads):
        return None
    width = max(3, len(leads) // 4)
    early, late = median(leads[:width]), median(leads[-width:])
    if early - late < 0.03 or max(abs(early), abs(late)) > 0.15:
        return None
    midpoint = (early + late) / 2
    # Choose the boundary with the fewest votes on the wrong side of the
    # midpoint. Insist on at least 75% agreement within EACH phase.
    best = None
    left = 0
    total = sum(v > midpoint for v in leads)
    for i, lead in enumerate(leads, 1):
        left += int(lead > midpoint)
        right = len(leads) - i - (total - left)
        if (
            min(i, len(leads) - i) < 3
            or left * 4 < 3 * i
            or right * 4 < 3 * (len(leads) - i)
        ):
            continue
        score = (left + right, -i)
        if best is None or score > best:
            best = score
    if best is None:
        return None
    cut = -best[1]
    if any(row[a if i < cut else b] < minimum for i, (_, row) in enumerate(block)):
        return None
    return [0, cut, len(block)]


def _local_change(leads, split):
    width = min(3, split, len(leads) - split)
    return mean(leads[split - width : split]) - mean(leads[split : split + width])


def _refine(block, labels, cuts, offsets, minimum, margin, changes, visual=False):
    """Refit ambiguous switches by comparing local two-sided lead changes."""
    transitions = []
    for j, (a, b) in enumerate(pairwise(labels), 1):
        left, cut, right = cuts[j - 1 : j + 2]
        region = block[left:right]
        leads = [row[a] - row[b] for _, row in region]
        noise = median(abs(x - y) for x, y in pairwise(leads))
        required = margin if margin is not None else min(0.05, max(0.02, 1.5 * noise))
        typical = median(changes[left + 1 : right])

        def jump(p):
            i = p - left
            # Use the same window for every competing shift. Comparing two
            # samples at the edge with three inside favors interior cuts.
            contrast = mean(leads[i - 2 : i]) - mean(leads[i : i + 2])
            if contrast < required:
                return float("-inf")
            return contrast + min(0.02, max(0, changes[p] - 2 * typical) / 4)

        options = [cut]
        for p, k in ((cut - 1, b), (cut + 1, a)):
            if not visual and left + 2 <= p <= right - 2:
                row = block[min(p, cut)][1]
                residual = row[a] - offsets[a] - row[b] + offsets[b]
                if row[k] >= minimum and abs(residual) <= 0.015:
                    options.append(p)
        best = max(options, key=jump)
        # A nearly stationary shot can start moving before the strongest
        # change. Report the onset only if the text transition also holds.
        onset = False
        if not visual:
            for p in range(max(left + 4, cut - 2), cut):
                if (
                    max(changes[p - 3 : p]) < 0.005
                    and min(changes[p : p + 2]) >= 0.02
                    and all(row[b] >= minimum for _, row in block[p:cut])
                    and _local_change(leads, p - left) >= required
                ):
                    best = p
                    onset = True
                    break
        cuts[j] = best
        transitions.append(
            {
                "min_lead_change": round(required, 12),
                "shift_samples": best - cut,
                "motion_onset": onset,
                "visual_distance": changes[best],
                "median_visual_distance": typical,
                "last_before_seconds": block[best - 1][0]["timestamp_seconds"],
                "first_after_seconds": block[best][0]["timestamp_seconds"],
            }
        )

    # Validate against FINAL boundaries. A later phase may have moved.
    for j, (a, b) in enumerate(pairwise(labels)):
        left, cut, right = cuts[j : j + 3]
        leads = [row[a] - row[b] for _, row in block[left:right]]
        i = cut - left
        change = round(mean(leads[:i]) - mean(leads[i:]), 12)
        local = round(_local_change(leads, i), 12)
        # A lone extreme frame must not reverse a phase where most of the
        # other frames actually support the opposite direction.
        if (
            mean(leads[:i]) * median(leads[:i]) < 0
            or mean(leads[i:]) * median(leads[i:]) < 0
        ):
            return None
        # At an interval edge a weak two-frame phase can be the tail of
        # an earlier transition. Demand more evidence for a biased prompt.
        if (
            margin is None
            and min(cut - left, right - cut) == 2
            and (mean(leads[:i]) <= 0 or mean(leads[i:]) >= 0)
        ):
            transitions[j]["min_lead_change"] = round(
                1.5 * transitions[j]["min_lead_change"], 12
            )
        if (
            min(change, local) < transitions[j]["min_lead_change"]
            or min(change, local) <= 0
        ):
            return None
        transitions[j].update(lead_change=change, local_change=local)
    return transitions


def _sample(frame, row, label):
    score = row[label]
    runner = max(v for k, v in row.items() if k != label)
    return {
        "frame_ref": frame,
        "score": score,
        "sources": {
            "embedding": {
                "score": score,
                "runner_up_score": runner,
                "margin": round(score - runner, 12),
            }
        },
    }


def continuous_sequences(
    frames,
    scores,
    labels,
    start,
    end,
    gap,
    minimum,
    min_samples,
    margin,
    rejected,
    *,
    vectors=None,
):
    n = len(labels)
    for roi, block in _blocks(frames, scores, start, end, gap, minimum, rejected):
        if len(block) < max(min_samples, 2 * n):
            continue
        offsets = _offsets(block, scores)
        changes = _changes(block, vectors)
        runs = list(_runs(block, offsets, minimum))
        i = 0
        matched = False
        while i + n <= len(runs) or not matched:
            visual = i + n > len(runs)
            source = "phase_runs"
            if visual:
                cuts = _biased_candidate(block, labels, minimum)
                source = "persistent_bias"
                if cuts is None:
                    cuts = _visual_candidate(block, changes, labels, minimum)
                    source = "visual_cut"
                if cuts is None:
                    break
            else:
                window = runs[i : i + n]
                i += 1
                if [k for k, _, _ in window] != labels:
                    continue
                cuts = [lo for _, lo, _ in window] + [window[-1][2]]
            if cuts[-1] - cuts[0] < min_samples or any(
                b - a < 2 for a, b in pairwise(cuts)
            ):
                rejected["short"] += 1
                if visual:
                    break
                continue
            switches = _refine(
                block, labels, cuts, offsets, minimum, margin, changes, visual
            )
            if not switches:
                rejected["weak"] += 1
                if visual:
                    break
                continue
            groups = [
                [_sample(f, row, k) for f, row in block[lo:hi]]
                for k, (lo, hi) in zip(labels, pairwise(cuts))
            ]
            yield roi, groups, {
                "boundary_source": source,
                "prompt_offsets": [round(offsets[k], 12) for k in labels],
                "block_seconds": [block[i][0]["timestamp_seconds"] for i in (0, -1)],
                "transitions": switches,
            }
            matched = True
            i += n - 1
