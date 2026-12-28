# Locate a two-phase action

Use this experimental path when you can bound a single change, such as a
glider detaching from a mount. For multiple events or more than two
descriptions, use [ordered event search](VIDEO_EVIDENCE.md#find-events-in-sampled-video).

## Choose the evidence

Register the video and [sample full frames](VIDEO_EVIDENCE.md#sample-motion-under-a-frame-budget)
in a study. Choose one asset and a half-open interval containing 1–32
distinct sample times. A candidate needs at least two observations on each
side. Regions and free-text annotations do not enter this window. The
search reads the current verified evidence and leaves the study unchanged.

```bash
window=(--repo ./study --asset "$ASSET" --start 1 --end 5 --max-gap 0.6
        --step "glider attached to the mount" --step "glider clear of the mount")

xscientist research video action-request "${window[@]}" --json > request.json
xscientist research video search-actions "${window[@]}" --json \
  --video-model-dir "$XCLIP" --track > candidate.json
```

Install the [local video encoder](VIDEO_NATIVE.md) for `--video-model-dir`
and [target tracking](VIDEO_TRACKING.md) for `--track`. Both are optional
when supplying a visual review. The SDK accepts a reusable
`LocalVideoEncoder` via `encoder=` in place of `model_dir=`.

## Review the frames independently

The host controls access to pixels. The CLI never calls a remote model.
In a trusted host, resolve each verified `frame_ref` in order, give the
reviewer those frames and the two descriptions in **hash order**, and
withhold the intended direction, expected switch and algorithm output.
Ask for one character per frame. Allow `?` for both, neither or unclear.
A switch may be absent. Use the same review for a reverse query over the
identical window. Keep the model version and review instructions fixed.

```python
import json
from pathlib import Path
from ai_scientist.protocol.canonical_json import canonical_content_hash as digest

request = json.loads(Path("request.json").read_text())
steps = ["glider attached to the mount", "glider clear of the mount"]
a, b = sorted(steps, key=digest)
assert [digest(a), digest(b)] == request["label_hashes"]
print("A", a, "B", b, "samples", len(request["frame_refs"]))
review = {
    "protocol_kind": "xscientist.video-action-review.v1",
    "request_hash": request["request_hash"],
    "reviewer": input("Reviewer and version > "),
    "states": input("One A, B or ? per frame > "),
}
Path("review.json").write_text(json.dumps(review))
print(digest(review))
```

Keep the printed canonical hash separately as `REVIEW_HASH` in a trusted
record. It binds the returned content to the request. The caller remains
responsible for verifying reviewer identity, access and accuracy.

```bash
xscientist research video search-actions "${window[@]}" --json \
  --review review.json --review-hash "$REVIEW_HASH"
```

Add `--video-model-dir "$XCLIP"` for joint scoring. The equivalent Python
functions are `action_request` and `search_video_actions` in
`xscientist.video_actions`. Use `steps`, `start_seconds`, `end_seconds`,
`max_gap_seconds` and, for a reviewed search, `review` and `review_hash`.

## Interpret a proposed switch

- A gap above `--max-gap` separates blocks. Tracking requires a single
  block. The encoder compares sliding clips of three observations for
  blocks of eight or more, two otherwise. No scored clip straddles its
  proposed switch. The ordered contrast must beat the reversed contrast
  both locally and across the two phases.
- A visual review needs adjacent votes in order at the boundary, at least
  two supporting votes on each side, at least 60% support and at most 20%
  opposing votes per side. Joint scoring multiplies agreement by the
  clip score. Weak clip contrast can suppress a correct review.
- A reliable track across the same switch can increase strength by up to
  12%. Auto tracking has a neutral weight during loss. With an explicit
  seed such as `--track --target-box 0.25 0.3 0.2 0.25`, loss of the
  initial target prevents support across that boundary.
- Check `trace`, `track`, `candidate_score` and `decision`. At most one
  result survives. `last_before_seconds` and `first_after_seconds`
  bracket the candidate boundary. Start and end refer to the outer
  observations of the selected block. They do not measure action duration.
  Review the cited samples and gaps. Audio and intervening frames remain
  unexamined.

## Check a proposal with a second review

Use `confirm-action` when the first reader might have inferred a change
from the ordering of otherwise similar frames. Ask a separate reader to
label the individual stills without seeing the first answer, candidate
split or intended direction. If you shuffle the stills, keep the permutation
and map votes back to the original frame order and label hashes before
pinning a second review. Preserve the same request hash. Use a distinct
reviewer or protocol identifier. The host must ensure independence.

```bash
xscientist research video confirm-action --repo ./study --asset "$ASSET" \
  --step "glider attached to the mount" --step "glider clear of the mount" \
  --search candidate.json --search-hash "$SEARCH_HASH" \
  --review stills.json --review-hash "$STILLS_HASH" --json
```

The SDK function `confirm_video_action` checks the original trusted
search, current frame references and second review. It requires an
existing candidate. Each phase must have a strict majority of supporting
votes, counting unknowns in the total. Inspect `step_support`,
`step_sample_counts` and `decision` in the separate receipt. Confirmation
cannot move a boundary or restore a rejected event. Treat it as experimental,
especially for motion that is ambiguous in isolated frames.

## Calibrate on separate sources

Generate uncalibrated reports using the same policy, sampling and review
procedure. For each of at least four independent sources, reverse a known
action and also select a window missing a phase. Confirm both are genuine
negatives. Include reports that returned no match. Keep the original
`search_hash` of each report in trusted storage.

```bash
negatives=()
while read -r kind path pin; do
  negatives+=(--negative "$kind" "$path" "$pin")
done < trusted-negatives.txt
xscientist research video calibrate-actions "${negatives[@]}" \
  --target-fpr 0.2 --json > profile.json
```

Each input line contains `reverse` or `missing`, a file path without
spaces, and the pinned search hash. In Python use
`xscientist.video_action_calibration.calibrate_action_negatives` with a
list of (kind, report, pin) triples. Use the returned `calibration_hash`
from the trusted run and add `--calibration profile.json --calibration-hash
"$PROFILE_HASH"` to a matching search on a fresh source.

Only the highest score per source counts. With N sources and target p the
cutoff is the ascending score at one-based rank `ceil((N+1)*(1-p))`.
A higher rank than N requires more sources. A score must **strictly
exceed** the cutoff. Ties are rejected. If `exclusive_threshold` is 1,
every candidate will be rejected. The CLI warns on stderr while preserving
the JSON receipt on stdout. Count abstentions and check the negative labels,
prompt ambiguity and score saturation on development data. Keep held-out
outcomes separate from future calibration. The search rejects reused source
bytes and incompatible policies. Check for related edits, re-encodes,
sampling shifts and mislabeled negatives separately. This empirical
cutoff has no guaranteed deployment error rate. Report localization,
false positives and misses on untouched sources before enabling it.
