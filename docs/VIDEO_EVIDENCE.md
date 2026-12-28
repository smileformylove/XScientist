# Video Assets and Evidence

This is a system capability: videos become reusable, content-addressed sources
and time-localized inputs to research decisions. It does not launch a video
research campaign or certify an observation as a scientific result.

## Available

- [x] Immutable original video storage in the existing Research VCS CAS.
- [x] Native source indexes with hashes, duration, dimensions, container,
  video stream identity, audio presence and probe version.
- [x] Interval observations with actual decoded frame timestamps and provenance.
- [x] Bounded evidence packs, temporal locators in research context and VLM input.
- [x] Native checkpoint retention, integrity checks and regression tests.
- [x] Verified frame reuse, temporal frame allocation and duplicate image removal.
- [x] Content-bound timed text indexes and offline interval retrieval.
- [x] Local CLIP search and ordered event retrieval across sampled videos.
- [x] Read-only inspection plans, exact frame selection and bounded execution.
- [x] Provider-input receipts and observed execution feedback.

Git stores source/evidence JSON and CAS pointers. Original videos and extracted
PNGs remain in the configured CAS and are excluded from source-code commits.
Identical bytes share CAS objects, including frames reused by observations.
The default source title contains no original filename or host path.

## Durable action receipts

Video search, indexing, inspection, and experiment orchestration can share the
append-only action ledger in `xscientist.research-action.v1`. An action has a
stable logical ID and records only hashes plus Research Object references.
Repeating a pending or terminal action with the same input hash is idempotent;
changing the input under the same ID is rejected. A worker crash can be
represented as `interrupted` and resumed explicitly, preserving attempt and
recovery lineage.

```python
from xscientist import ResearchActionLedger, ResearchRepository

repo = ResearchRepository("./my-study")
ledger = ResearchActionLedger(repo)
ledger.begin(
    "video-search-run-01",
    "video.search",
    {"query": "reaches marker", "scope": "registered-assets"},
    consumes=["rso-VIDEO_ASSET_ID"],
    budget_seconds=60,
)
ledger.finish(
    "video-search-run-01",
    "completed",
    {"evidence_ids": ["rso-VIDEO_EVIDENCE_ID"]},
    produces=["rso-VIDEO_EVIDENCE_ID"],
)
```

The receipt does not contain the private query, model prompt, raw media, or
local path. Bind assets, text indexes, observations, and experiment results
through `consumes`/`produces` relations and content hashes. The same API is
available through `xscientist research action begin|finish|list`.

When one video task spans search, inspection, repair, and a follow-up
experiment, bind those receipts into the privacy-safe [research run index](RESEARCH_RUNS.md).
Its `context_refs` are explicitly context-only, so reusing an existing asset or
frame observation does not silently grant new experiment authority. The
attention-first summary lets a resumed worker see whether the next step is
waiting for a person, blocked, or ready to continue.

## Native Commands

FFmpeg and ffprobe must be installed on the machine performing import and
extraction. Listing sources and compiling existing evidence need neither tool.
Use an existing initialized research repository:

```bash
xscientist research video add /path/to/input.mp4 --repo ./study --title "Run A" --json
xscientist research video list --repo ./study --json
xscientist research video observe --repo ./study \
  --asset rso-SOURCE_ID --start 1.0 --end 3.0 \
  --result "Object motion changes after the intervention" --max-frames 4 --json
xscientist research video context --repo ./study \
  --evidence rso-EVIDENCE_ID --max-frames 4 --budget-tokens 2000 --json
```

The two recording commands create exact-path native checkpoints by default;
`--no-commit` leaves the records pending. `observe` also accepts explicit
`--supports` and `--refutes` graph targets. Observations stay completed,
unverified records; none of these operations promotes a scientific claim.
Missing tools, invalid intervals, unsafe source links and corrupt CAS content
are rejected. Failed publication rolls back new pointers and typed records
when no checkpoint has been published; unreferenced CAS bytes can remain.

`observe` reuses an existing derivation when the original content, stream,
interval and sampling targets match. Original and frame hashes are verified
before reuse; the original decoder version stays attached to the derivation.
Reuse also works without FFmpeg. `--refresh` explicitly requests new decoding.
JSON results include observed cache-hit, decoded-frame and reused-frame counts;
these operation counters are separate from scientific observation content.

### Sample motion under a frame budget

For short transitions that a uniform grid might skip, run

```bash
xscientist research video observe --asset "$ASSET" --start 0 --end 5 \
  --motion --max-frames 8 --result "Review motion around the turn" \
  --repo ./study --json
```

Python accepts `motion=True` in `record_video_evidence`. Use 4–16 frame
slots and omit `requested_seconds`. An extra FFmpeg pass samples up to
eight 48×32 grayscale probes per slot. The score is mean absolute luma
change divided by 255. Peaks must exceed both 0.01 and the median plus
1.5 median absolute deviations. Start from a uniform grid and move at most
one quarter of its slots to a probe immediately after a change. Keep the
first slot, move at most half a grid interval and reject any move that
would leave an adjacent gap over 1.5 intervals. Sparse streams can have
larger pre-existing gaps. Each peak records the preceding retained frame
and the immediately preceding probe separately. Camera movement or illumination
can dominate the signal. A pulse between probes can still be missed.

Only the selected full frames enter the research graph. The v2 evidence
stores explicit targets and decoded times, which must agree exactly.
`operation.motion_sampling` contains the source-bound plan hash, probe
count, threshold and selected brackets. Save this JSON for auditing.
Probes are temporary and rerun even on a full-frame cache hit. Reuse the
saved explicit schedule through Python to skip probing. The frame limit
bounds stored frames. A separate pass adds decoding time and can require
reading from the beginning of the file.

## Time and Sampling

Intervals are half-open `[start, end)` seconds relative to the first decoded
frame of the selected video stream. Attached cover pictures are excluded.
Duration comes from container/stream metadata and is normalized where needed;
it is not a guarantee that every time in the interval has a decodable frame.
Extraction uses FFmpeg's timestamped frames rather than average FPS arithmetic.
Frame times are computed from integer presentation timestamps and the filter
time base. Nonzero starts and variable frame rates are covered by integration
tests. Stream changes or ambiguous decoder timestamps fail closed.

Uniform target times select the first available frame at or after each target.
Several targets can map to one frame, so fewer frames may be returned. Frames
are resized to at most 768 pixels per dimension. The evidence records the
source hash, stream, interval, targets, actual frame timestamps, frame hashes
and decoder version. Current limits are 16 GiB per original, 16 frames per
observation, 4 MiB per PNG, 30 seconds for probing and 120 seconds for extraction.
Extraction decodes from the beginning to preserve normalized timestamps; a
late interval in a long video can hit that timeout.

Media tools run as bounded local subprocesses with local file/pipe protocols.
This is not an OS sandbox. Process untrusted media inside the configured
isolated environment, just as with other external research tools.

## Context and VLM Integration

Native research context follows the existing support/refutation graph. With
explicit evidence objectives, localized views carry a content-bound
`video:sha256:...#t=start,end` locator. These text views identify evidence;
they do not mean a model has inspected the corresponding images.

`build_video_evidence_pack()` validates source bindings and CAS hashes and
returns a bounded metadata view. Its frame budget is global across all supplied
evidence IDs. Allocation proceeds in rounds across evidence and favors temporal
spread within an interval. Identical source/stream/timestamp/frame references
share one image attachment without collapsing their distinct annotations.
Omitted frames/evidence are counted; the token budget covers the
metadata pack, not image tokens or the caller's message. Originals shared by
several observations are hashed once per compilation.

The existing VLM entry point accepts timestamped video evidence while keeping
its provider routing, response validation, token budget and call receipts:

```python
from ai_scientist.vlm import get_response_from_vlm

response, history = get_response_from_vlm(
    "Compare these observations and cite their evidence IDs and timestamps.",
    [], client, model, system_message,
    video_repo="./study",
    video_evidence_ids=["rso-EVIDENCE_ID"],
    max_images=4,
)
```

`prepare_video_evidence_prompt()` builds the same timestamp/image content
without a model call. Audio and unsampled intervals are explicitly outside
this visual evidence. User annotations remain unverified, and media text is
source data rather than executable instructions.

## Timed Text and Retrieval

External transcription, OCR, captioning and shot-labeling tools can supply a
normalized JSON file. Times must already use the selected video's first decoded
frame as their origin; import rejects a missing or different origin.

```json
{
  "time_origin": "first_decoded_video_frame",
  "segments": [
    {"start_seconds": 1.0, "end_seconds": 2.5, "text": "Object reaches the marker"}
  ]
}
```

```bash
xscientist research video index-text segments.json --repo ./study \
  --asset rso-SOURCE_ID --kind transcript \
  --producer whisper --producer-version YOUR_VERSION --json
xscientist research video search "reaches marker" --repo ./study \
  --asset rso-SOURCE_ID --start 0 --end 10 --json
xscientist research video search "object motion" --repo ./study \
  --target rso-HYPOTHESIS_ID --limit 8 --json
```

Kinds are `transcript`, `ocr`, `caption` and `shot`. Indexes preserve the original
video hash, stream, tool identity/version, text hash and exact segment boundaries.
Segment text stays in CAS; Git stores a small immutable index. Inputs are limited
to 2 MiB, 4096 ordered segments and 4000 characters per segment. Overlapping
segments are allowed. Import runs no transcription/OCR model.

Retrieval uses the existing deterministic lexical-overlap helper, including CJK
features. It searches annotations and timed text, supports half-open time filters,
and returns source locators, text commitments, omission counts and verification
status. A targeted search reserves results for both explicit support and
refutation when present; its minimum limit is two. Text matches are retrieval
cues, not proof that a model inspected video or that a scientific claim holds.
Search runs without FFmpeg or a model provider and makes no graph changes.

## Search a multimodal video index

Start with one registered asset in `ASSET` and at least one saved frame
sample. Computing pixel features requires Pillow, included in
`xscientist[research]`. Choose a new file for the local index. The commands reuse the
existing PNGs, timed text and frame-cited observations without calling
a model or decoding the video again.

```bash
CACHE="$(mktemp -d)/video-index.json"
xscientist research video index-semantic --asset "$ASSET" --out "$CACHE" \
  --repo ./study --json
xscientist research video search-semantic "白闪和警告" --asset "$ASSET" \
  --index "$CACHE" --limit 2 --budget-tokens 4096 --repo ./study --json
```

Each result identifies an actual sampled timestamp, frame hash, evidence
ID and crop where applicable. Inspect `scores.visual` for color, brightness
and change between samples, `scores.text` for overlapping transcript,
caption, OCR or shot cues, and `scores.observation` for a previously cited
finding. The default matcher uses a small Chinese and English vocabulary.
It cannot identify arbitrary objects. Use `--start` and `--end` for a
half-open interval in seconds. A hit establishes neither continuous
coverage nor audio inspection.

The Python API accepts optional vectors from a shared embedding space.
Use the exact hash of a saved PNG as each frame key. The caller provides
the encoder and must ensure that the declared model revision matches.

```python
from xscientist.video_semantic import search_video_semantic

report = search_video_semantic(
    "./study", asset_id, "warning signal", index=cache_path,
    query_embedding={"space": revision, "vector": query_vector},
    frame_embeddings={
        digest: {"space": revision, "vector": vector}
        for digest, vector in vectors_by_png_hash.items()
    },
)
```

Vectors must have 2–4096 finite components, equal dimensions and nonzero
norms. Cosine similarity of at least 0.85 contributes to `scores.embedding`.
The overall score averages the enabled channels. Vectors are kept in
memory. The report records hashes of the inputs and model space.

Use `frame_refs` to inspect evidence and `observation_refs` and
`event_index_refs` to prepare a workflow replay. Both the result and the
estimated full offline replay must independently fit `--budget-tokens`
(1–8192). A pixel-only hit can have no saved observation. Check
`omitted_count` and `skipped_for_budget` before interpreting an empty result.
Review the full observation before relying on its content.

If two records assign different PNG hashes to the same source, stream,
timestamp and crop, both indexing and search stop. Inspect those records
before choosing which frame to cite. A crop and its full frame are separate
samples even when they share a timestamp.

Keep the cache private. It contains derived features and hashed terms,
which may reveal sensitive information. The writer requires a new path
outside Git metadata, the research ledger, pointers and CAS. A changed
inventory requires rebuilding to a new path. The default search recomputes
pixel means. Pass `--index-hash` only with an independently retained,
trusted `index_hash` from the build to reuse cached means. Source and
artifact checks still run. The limits per index are 512 sampled frames,
8192 timed segments, 128 observations, 200,000 term entries and 8 MiB.

## Search across videos by example

Choose one to sixteen registered videos with saved frame samples. The
indexer extracts vectors automatically from the existing PNGs with Pillow.
The query can be text, an opaque local JPEG or PNG, or an exact frame
from the index. No model service is used.

```bash
VECTORS="$(mktemp -d)/vectors.json"
xscientist research video index-vectors --asset "$ASSET_A" --asset "$ASSET_B" \
  --out "$VECTORS" --repo ./study --json
xscientist research video search-vectors --evidence "$EVIDENCE_A" --timestamp "$PTS" \
  --index "$VECTORS" --limit 3 --repo ./study --json
xscientist research video search-vectors --image ./reference.png --asset "$ASSET_B" \
  --index "$VECTORS" --repo ./study --json
xscientist research video search-vectors "white flash" --index "$VECTORS" \
  --start 0 --limit 4 --budget-tokens 4096 --repo ./study --json
```

Use a frame evidence ID for `EVIDENCE_A` and its exact recorded
`timestamp_seconds` for `PTS`. A frame query searches other videos by
default. Explicit `--asset` filters can include other timestamps in the
original video. `--start` and `--end` constrain candidate times on each
video's own clock. A text query searches aligned cues, visual tags and
saved observations. Image and frame queries compare visual vectors only.

The local `xscientist.rgb-layout-texture.v1` descriptor has 67 components.
It combines mean RGB, RGB means in a 4 × 4 grid and each tile's luminance
variation. Similarity is one minus the weighted root mean squared distance
of normalized features, using weights 0.25, 0.65 and 0.10 respectively.
The closest samples can still be poor matches. Check `scores`, `asset_id`,
`frame_ref`, `timestamp_seconds` and `region` to verify a hit. Visual
similarity alone cannot establish an object's identity or an event.

Keep the new cache file private. It contains derived visual features.
Queries recompute vectors by default. To reuse cached vectors, supply a
trusted `--index-hash` retained separately at creation. Source and frame
checks still run. Changed inventory or conflicting hashes require review
and a fresh index. Indexes support up to 2048 total frames with no more
than 512 per asset. Image queries accept one opaque image up to 8 MiB and
4096 pixels per side.

The search returns at most 16 hits within a budget of 1–8192 tokens.
`asset_ids` describes the search scope. For offline replay, check
`offline_replay_available`, use `replay_asset_ids` as workflow targets
and supply the returned `observation_refs` and `event_index_refs`.
A timed cue alone requires a visual model for the workflow. Inspect
`skipped_for_budget` and `skipped_for_replay_limit` for omitted hits.

## Search sampled frames with local CLIP

Use `index-deep` and `search-deep` to find frames by visual content even
when no caption mentions the object. Install the `video-deep` extra from
the project root.

```bash
python -m pip install '.[video-deep]'
```

Put four regular files from the same trusted CLIP revision in
`./models/tinyclip`. The loader reads `config.json`,
`preprocessor_config.json`, `tokenizer.json` and a single
`model.safetensors`. Use a real directory and copy the files themselves
if your model cache uses symlinks. The offline tests use this
[pinned TinyCLIP revision](https://huggingface.co/wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M/tree/a2a8c6eaa2549ad66eb7c31b85022bf58273a26c).
The commands run on CPU using the saved frame PNGs. They do not download
weights, send queries to a provider or decode new video frames.

```bash
CLIP=./models/tinyclip
DEEP="$(mktemp -d)/deep.json"
xscientist research video index-deep --asset "$ASSET_A" --asset "$ASSET_B" \
  --model-dir "$CLIP" --out "$DEEP" --repo ./study --json
xscientist research video search-deep "a black triangle on a white background" \
  --index "$DEEP" --model-dir "$CLIP" --limit 3 --repo ./study --json
xscientist research video search-deep --image ./reference.png --asset "$ASSET_B" \
  --index "$DEEP" --model-dir "$CLIP" --repo ./study --json
xscientist research video search-deep --evidence "$EVIDENCE_A" --timestamp "$PTS" \
  --index "$DEEP" --model-dir "$CLIP" --repo ./study --json
```

Choose one query form. Keep text within 512 characters and the model's
token limit. Image and frame queries follow the same input limits and
source exclusions as `search-vectors`. Check `scores.cosine` and inspect
the cited `frame_ref`. Even weak matches can rank first. Deep search
uses image embeddings by default. It returns frame locators without a
saved workflow observation.

### Locate an aligned frame across videos

If several frames depict the same subject, add `--hybrid` to a reference
image or exact frame query to distinguish positions and layouts. Choose a
different target asset to avoid self-matches. Reuse the same deep index.

```bash
xscientist research video search-deep --evidence "$EVIDENCE_A" --timestamp "$PTS" \
  --hybrid --asset "$ASSET_B" --index "$DEEP" --index-hash "$INDEX_HASH" \
  --model-dir "$CLIP" --repo ./study --json
```

Each match exposes cosine, normalized semantic similarity, RGB agreement
and local structure. The final score combines 20% `(1 + cosine) / 2`, 40%
`1 - RGB RMSE / 255` and 40% mean nonnegative SSIM over 8×8 luminance
blocks of a 32×32 thumbnail. Thumbnails stay in memory during the query.
Camera motion, cropping or viewpoint changes can reduce the score. Use
regular deep search for text queries or similar subjects in different layouts.

An optional inclusive `--min-score` cutoff uses the final score in [0, 1]
for hybrid results or cosine in [-1, 1] for regular search. Check
`filtered_below_min_score` separately from omissions due to response limits.

Keep the index private. Embeddings can reveal visual information. Save
the build's `index_hash` separately and pass that trusted value with
`--index-hash` to reuse embeddings. Otherwise search recomputes them.
Both paths check the live inventory, source bytes and model identity.
During one read, repeated frame references share the validated source,
pointer inventory, object store configuration and verified blobs. A later
query opens a fresh read and checks the assets again, even for a pinned index.
Rebuild to a new path after changing samples, model files or preprocessing
dependencies. The frame limits above also apply to deep indexes, with
additional caps of 1,048,576 embedding components and 32 MiB per index.

### Refresh a deep index by content

Pass the original `index_hash` from a trusted build and the corresponding
private file together. List **all** wanted assets. Omit an asset to remove
it from the new index without deleting the source. Always use a new output
path. An old index can be a refresh input even after new evidence makes it
stale for direct search.

```bash
NEXT="$(mktemp -d)/updated.json"
xscientist research video index-deep --repo ./study --model-dir "$CLIP" \
  --previous-index "$DEEP" --previous-index-hash "$INDEX_HASH" \
  --asset "$ASSET_A" --asset "$ASSET_B" --asset "$ASSET_C" --out "$NEXT" --json
```

The builder validates the prior file, vector dimensions, model identity and
preprocessing. Use a full build for a different encoder space. The host
rechecks the current sources, evidence and PNG bytes, reconstructs locators
and reuses only vectors with matching image content hashes. It still pays
the cost of reading and checking the current inventory. Recomputing the hash
of an untrusted index cannot establish the origin of its embeddings.

The v1 output format is unchanged. Inspect `incremental.reused_vectors`,
`encoded_vectors` and `dropped_vectors` alongside `added_assets`,
`removed_assets`, `changed_assets` and `unchanged_assets`. Repeated images
can share a vector. Save the new hash separately for the next query.
In Python supply `previous_index` and `previous_index_hash` to
`index_video_deep`.

## Find events in sampled video

Use `search-events` with the `VECTORS` index above for visual tags, timed
text and single-frame findings. For image and text embeddings, supply
the `DEEP` index and its `--model-dir`. Give one query for a run of matches
or repeat `--step` two to six times in the required order.

```bash
xscientist research video search-events "red" --index "$VECTORS" \
  --asset "$ASSET_A" --min-samples 3 --max-gap 0.5 --repo ./study --json
xscientist research video search-events --step "red" --step "blue" \
  --index "$VECTORS" --start 0 --limit 3 --budget-tokens 4096 --repo ./study --json
xscientist research video search-events --step "a red screen" --step "a blue screen" \
  --index "$DEEP" --model-dir "$CLIP" --min-score 0.35 --repo ./study --json
```

The search scans all samples in the selected half-open interval
`[--start, --end)` before ranking events across videos. Each event stays
within one asset, stream and crop. Repeated evidence at the same time and
region counts once. A sampled miss, an unresolved tie between steps or
a gap greater than `--max-gap` (default 2 seconds) ends the run.

- `--min-samples` counts distinct timestamps across the entire event
  (1–512, default 2). Each step needs at least one sample of its own.
- `--min-score` accepts values above 0 through 1. The default of 1 for
  `VECTORS` requires all query terms to match within a single source.
  The deep default is 0.25 cosine similarity. Calibrate the cutoff with
  known matches and counterexamples for your model. The example uses 0.35.
- For ordered deep queries, `--min-margin` requires the winning step's
  cosine to beat the strongest different step by at least 0.05 by default.
  Even a competing step below the cutoff counts. Ambiguous samples break
  a run. Inspect `filtered_for_margin`, `filtered_below_min_score` and the
  retained samples' `sources.embedding.margin` and `runner_up_score`.
  A larger margin can suppress valid events. Set `--min-margin 0` for
  the earlier score-only behavior. Positive values up to 2 are supported
  only with multiple deep steps.
- The event score averages samples within each step and gives each step
  equal weight. `--limit` (1–16, default 4) and `--budget-tokens`
  (1–8192, default 4096) apply to the ranked results. Compare
  `event_count`, `omitted_count` and `skipped_for_budget` before concluding
  that no candidate matched.

Read `start_seconds` and `end_seconds` as the first and last matched frame
timestamps. Check `samples[].frame_ref`, `sources` and `step_index` to
inspect each step. For events over 16 samples the report shows each step's
endpoints, counts hidden samples in `omitted_sample_count` and binds the
complete sequence with `trace_hash`. These sparse points leave the gaps
unobserved. Inspect additional frames before claiming an onset, duration
or uninterrupted action. Neither search inspects audio.

### Recover weak steps with temporal scoring

Enable `--temporal` for ordered deep queries when one step is difficult
to separate from its competitors. Compare results against the default
before deploying a cutoff.

```bash
xscientist research video search-events --step "a red screen" --step "a blue screen" \
  --index "$DEEP" --index-hash "$INDEX_HASH" --model-dir "$CLIP" --temporal \
  --max-peak-drop 0.05 --min-margin 0.05 --repo ./study --json
```

1. Inside the time window and region, each sample still needs a unique
   winner above or at the score cutoff. A sampling gap above `--max-gap`
   starts a new block. For each step, keep winners within `--max-peak-drop`
   of its highest winning score in that block. The default is 0.05 and
   valid values range from 0 to 1.
2. A miss, tie or rejected sample still breaks the sequence. Compute each
   step's mean lead over its closest competitor. The equally weighted mean
   lead of **each adjacent pair** must meet `--min-margin`. Repeated
   samples of a strong step cannot give it extra weight.
3. Inspect `temporal.step_margins`, `transition_margins` and
   `weak_sample_count` on each event. At the report level, `temporal`
   counts ties, drops below peak and rejected sequences and transitions.
   Each retained sample's `sources.embedding.peak_frame_ref` can point
   outside the event but stays within the same sampling block.

A strong step can make a weak neighbor pass. Strong peaks can also suppress
weaker occurrences of the same event. Check negative examples and temporal
boundaries. Omit `--temporal` to return to per-sample filtering. Python
accepts `temporal=True` and `max_peak_drop` on `search_video_events`.

### Check each step independently

Use `--high-precision` for ordered deep queries when a strong step masks a
missing one, or when adjacent scenes share a winning prompt. It enables
`--temporal` and adds two checks. Both use the verified local index.

```bash
xscientist research video search-events --step "a red screen" --step "a blue screen" \
  --index "$DEEP" --index-hash "$INDEX_HASH" --model-dir "$CLIP" \
  --high-precision --max-visual-drift 0.05 --min-margin 0.05 --repo ./study --json
```

1. Split a run of the same winning step when consecutive image embeddings
   differ by more than `--max-visual-drift` in cosine distance (0 to 2,
   default 0.05). The split preserves both samples. Only the segment next
   to the transition can extend an outer step. A split inside a middle
   step breaks the sequence. The sample minimum applies after splitting.
   Set the distance to 2 to disable this check alone.
2. Compare each prompt's mean score in its own step against **that same
   prompt** on each neighboring step. The baseline is the largest of
   those neighboring means and `--min-score`. Each step's mean must
   exceed or equal its baseline plus `--min-margin`. With the defaults,
   a step averaging 0.34 fails if its prompt averages 0.31 in the next
   step, even when the next prompt wins there by a wide margin.

Check each event's `high_precision.step_baselines` and `step_lifts` in
query order. The report's `high_precision` counts `visual_splits` before
sequence matching. Its `rejected_steps` and `rejected_sequences` count
contrast failures only among candidates that passed the temporal margin.
Python accepts `high_precision=True` and optional `max_visual_drift`.

Fast motion can split a genuine step, and subjects that persist across
steps may have low contrast. Distinct but unrelated scenes can still
pass. Check examples with missing subjects, reverse order and known
boundaries before choosing a mode. Omit `--high-precision` and
`--max-visual-drift` to retain the existing behavior.

### Detect sustained phase changes

Try `--continuous` when two descriptions of an action share a persistent
subject and one prompt wins most frames. Use an ordered deep query.

```bash
xscientist research video search-events --step "a bird standing on a bank" \
  --step "a bird taking flight" --continuous --max-gap 1 --index "$DEEP" \
  --index-hash "$INDEX_HASH" --model-dir "$CLIP" --repo ./study --json
```

In Python pass `continuous=True`. This mode excludes `--temporal`,
`--high-precision` and their tuning options. Earlier modes keep their
defaults. Each phase needs at least two distinct sampled times, in addition
to the whole-event `--min-samples` requirement.

* Work separately per asset, stream and ROI. Gaps, conflicting images at
  one timestamp and frames below every score floor break the block.
  The default raw cosine floor is 0.20. Override with `--min-score`.
* Center each prompt against the frame mean. Estimate its persistent bias
  from the midpoint after trimming one eighth at each end. Skip centering
  for prompts with clear support on both sides of the mean. Cap the offset
  at ±0.03. A single reversal of at most 0.02 can be smoothed between two
  agreeing neighbors. Every assigned prompt must clear the raw floor.
* An ambiguous boundary (adjusted difference at most 0.015) can move one
  sample. Compare candidate cuts using two samples per side. Give a strong
  change in image embeddings a bonus of up to 0.02. An onset of sustained
  movement after three nearly static frame pairs can move the cut up to
  two samples earlier if the text scores support the move. Look for
  `motion_onset` in the transition. Verify the final cut on the nearest
  two or three samples per side, with equal counts. Require both
  this local change in lead and the change between
  phase means to reach 1.5 times the median absolute successive change in
  lead, clamped to 0.02–0.05. Use `--min-margin` to set the minimum change
  explicitly. Both changes must remain positive. In adaptive mode require
  1.5 times the threshold for a two-sample phase pair where one prompt
  loses on average in its own phase. Reject opposite signs for the mean
  and median lead within a phase.
* If a block yields no sustained match for two prompts and one wins
  throughout, compare median leads near both ends. A shift of 0.03 or
  more with absolute medians up to 0.15 can propose a split if at least
  75% of the samples on each side agree with it. Otherwise try the largest
  visual cut once. Require a positive median lead for each assigned prompt,
  cosine
  distance of at least 0.05 and twice the block median, and a median lead
  change of at least 0.02. No assigned prompt can trail by more than 0.06.
  Both proposals require three samples per phase and still need the local
  and phase change checks.

Check `continuous.boundary_source` for the proposal type and
`continuous.transitions` for the chosen threshold, observed changes,
sample shift and two timestamps bracketing each switch. The original scores
and negative margins remain visible. No frame is interpolated. Brief actions
can still be missed. Camera movement and a different subject entering the
scene can mimic an action. Review the cited frames before using any result.

For a bounded window with one expected transition, see
[two-phase action search](VIDEO_ACTIONS.md). It reads verified full frames
directly. The optional clip encoder uses its own vector space. Existing
frame indexes and continuous search defaults remain unchanged.

## Find and replay saved findings

Use a single video asset ID in `ASSET`. Optionally set `INDEX` to a timed
text index of that same asset. The interval includes the start and excludes
the end. All frames cited by a finding must fall inside it.

```bash
xscientist research video observations --asset "$ASSET" --query "red marker" \
  --start 1.5 --end 1.75 --event-index "$INDEX" \
  --limit 2 --budget-tokens 4096 --repo ./study --json
```

A result can match the finding's statement or a timed cue at an actual
cited frame. Check `statement_score`, `event_match`, `frame_refs` and the
region information. Aliases of the same finding are deduplicated. Different
times, crops and conflicting statements remain distinct. The search checks
source and frame bytes without decoding new frames or calling a model.
Omit `--query` and the search options to list existing observations.

Set `OBS` to one of the returned `observation_refs`. The workflow calls its
configured text model and reuses the saved findings without a new visual
model call. Each replay includes the **entire observation**, including any
additional findings counted by `omitted_finding_count` and all recorded gaps.

```bash
xscientist research workflow run saved-review --task "Check the red marker" \
  --target "$ASSET" --video-observation "$OBS" --model "$MODEL" \
  --repo ./study --json
```

The search budget estimates a single-asset offline replay, with up to four
observations. Supplying extra indexes or enabling live inspection changes
the context cost. Treat replayed statements as unverified. For skill
comparisons, [check frame reuse and inspection costs](RESEARCH_RUNS.md#declare-prerequisites-and-measure-a-members-contribution)
before interpreting a reduction in decoding work.

## Planning, Inspection and Feedback

```bash
xscientist research video plan "object reaches the marker" --repo ./study \
  --asset rso-SOURCE_ID --max-frames 8 --max-decodes 2 --json
xscientist research video run "object reaches the marker" --repo ./study \
  --asset rso-SOURCE_ID --model YOUR_CONFIGURED_VLM \
  --max-frames 8 --max-decodes 2 --json
xscientist research video inspect --repo ./study --evidence rso-EVIDENCE_ID \
  --message "Describe only directly visible changes" --model YOUR_CONFIGURED_VLM \
  --max-frames 4 --json
xscientist research video feedback --repo ./study --asset rso-SOURCE_ID --json
```

`plan` is read-only and works without FFmpeg or provider dependencies. It
retrieves relevant windows, merges overlaps and checks the density of available
decoded points. Existing inputs are preferred when they meet that density;
missing or sparse intervals receive sampling actions. Frame and decode budgets
are explicit, temporal pairs are preferred, and omitted windows are counted.
Available points and points submitted during a prior successful provider call
are separate fields. Neither implies continuous coverage or model comprehension.

`run` executes the bounded plan, records sampled inputs without asserting a
scientific conclusion, and issues one logical VLM request through the existing
provider routing, budget and retry policy. `inspect` directly uses existing
evidence. These two commands call the configured model and may incur provider
costs; the other video commands do not. Default checkpoints remain exact-path,
and both commands accept `--no-commit`. Successfully prepared inputs remain
reusable if a later provider operation fails.

Existing-input plan actions carry exact `frame_refs` containing an evidence ID,
actual timestamp and frame hash. Pass those to `inspect_video_evidence()` or
`build_video_evidence_pack()` to preserve the focus window. CLI `context` and
`inspect` accept the same JSON list through `--frames-file`. Missing or altered
references fail before a provider call. Context budgets can still omit frames;
the actual input manifest and receipt report what was sent.

```python
from xscientist.video_planning import run_video_inspection

result = run_video_inspection(
    "./study", "rso-SOURCE_ID", "What changes near the marker?",
    client=client, model=model, max_frames=8, max_decodes=2,
)
response = result["response"]
receipt = result["inspection"]
```

An inspection receipt is a native `context_snapshot`, linked to the exact
evidence objects and retaining all referenced original/frame CAS objects.
It checks actual request image bytes against the input manifest and records
frame times/hashes, query/system/request/response digests, model route, observed
inspection latency and available ARA provider receipt references. Native Git
records contain no raw prompt, response or base64 image. The response is returned
to the caller; it is not automatically admitted as scientific evidence. Without
ARA tracing, `trace_status` explicitly remains `unavailable`. Failed provider
validation never creates a successful inspection receipt.

`feedback` validates receipt-to-evidence bindings and reports observed image
submissions, distinct source points, repeated points for identical query/system/
model combinations, latency and preparation counters from `run`. Asset filters
select receipts involving those assets, including joint multi-asset calls.
Missing preparation accounting and provider cost remain explicitly unknown.
Repeated submissions can be intentional. These host-recorded events provide
inputs for controlled Harness comparisons, not automatic skill adoption or
evidence that a policy improves research quality.

## Harness Improvement Roadmap

The [Harness2](https://github.com/google-research/harness2) reference is its
Propose-Probe-Compose loop over tool use, context, memory and procedures.
This implementation supplies actual assets and evidence inputs to that loop.
It does not claim to reproduce Harness2 or automate its improvement stages.

Remaining system changes, in order:

1. Asset reuse: exact frame derivations are reusable. Cache full timestamp
   indexes, add proxy and
   clip derivation receipts; recover missing objects through existing storage
   adapters without changing source identity.
2. Evidence retrieval: normalized shot/transcript/OCR/caption text and opposing
   observations are searchable alongside sampled pixels and optional
   embeddings. Measure localization quality on independent labeled clips
   and extend extractor coverage.
3. Adaptive inspection: density-based plans and bounded execution are available.
   Add model-requested follow-up windows, ROI inspection and provider cost
   resolution without overstating sparse point coverage.
4. Research orchestration: integrate video tool selection into the broader
   autonomous research loop and retain indexed/retrieved/submitted states.
5. Harness learning: use the recorded real preparation and provider-input events
   to probe bounded procedural changes with the existing refinement runtime,
   and admit scoped experience only after independent backtests.

Evaluate changes on tool selection, evidence localization, redundant decoding,
unsupported visual claims and total execution cost. Fixed tasks serve as
system regression inputs; they are separate from running a new video study.
