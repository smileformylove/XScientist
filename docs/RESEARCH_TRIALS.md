# Autonomous reviews and replicated method trials

A study can choose a method from earlier outcomes, run one bounded evaluation
and reuse the measurement on the next source. This path currently compares
paired classification accuracies. The method catalog, evaluator, split
design and quality criteria come from the research host. No model weights are
updated. A successful review never promotes a scientific claim.

## Review an existing experiment

```bash
xscientist research workflow run review-01 --repo ./study --task "Compare measured accuracies" \
  --target "$EVIDENCE" --model "$MODEL" --max-dispatches 4 --autonomous \
  --compare-accuracy "$EVIDENCE" candidate_accuracy baseline_accuracy \
  --structured-output --require-paired-test --reference-paired-test --json
```

An opt-in host policy selects one next action using the available budget,
active sources, specialist handoffs and evidence gaps. A measured comparison
can go straight to a judge. A general question normally starts with inspection.
A multi-source review may first need a planner. Gaps can trigger one targeted
repair and reinspection if the budget allows. Missing inputs, failed reviews
and unresolved contradictions can lead to a wait. Inspect `calls`,
`basis_step_refs`, `reason` and `coordinator_policy`. The model still
answers specialist requests. This mode supports replay of saved video
observations. Live video calls require the separate model-led workflow.

When a two-sided exact McNemar test is recorded and required, the optional
`--reference-paired-test` format asks a structured judge to return
`comparison.p_value_ref` equal to `task_scope.measurement_hash`.
The host checks this reference and its source before resolving the value.
A missing reference, wrong hash or numeric substitution cannot supply a
valid sufficient judgment. All other measurements and the direction must
still pass [the comparison checks](RESEARCH_RUNS.md#run-a-coordinator-led-asset-review).
For a descriptive comparison omit both paired-test options.

## Select one method before measuring

Use a new versioned domain whenever the baseline, metric or evaluation
protocol changes. Keep each method ID tied to one implementation and
configuration. Set `SOURCE_HASH` to the SHA-256 of the dataset, including the
`sha256:` prefix. Run from outside a clean, initialized research study.

```bash
catalog=(--repo ./study --domain "tabular-logistic-v1" --source-hash "$SOURCE_HASH"
         --method knn7-standard --method extra-trees128 --method rbf-standard)
xscientist research methods rank "${catalog[@]}" --json > choice.json
```

The output includes `selected`, `order`, `reason`, `policy_hash`,
`decision_hash`, and the evidence IDs behind each method. Save the decision
hash before measuring. A fully demoted catalog sets `needs_review`, exits
with code 3 and blocks automatic execution.

- Only committed, active ARA observations count. The reader rechecks their
  evidence, measurement hash, completed experiment and dataset provenance.
  Current-source results are excluded. Aliases do not grant extra votes.
  Distinct file hashes alone cannot rule out derived or overlapping datasets.
- A source contributes its quality times the smaller of the two signed
  gains over the same baseline. Quality below 0.5 cannot supply a score.
  Up to six recent eligible local sources contribute alongside two neutral
  prior observations. Explicit `--transfer` allows a discounted contribution
  from other domains. Inspect whether their baselines are comparable.
- Two replicated wins and a positive score establish preference. Otherwise
  untried methods get priority before provisional ranking. Catalog order
  breaks ties. Two losses among the last three eligible local observations
  demote a method. Two consecutive fresh positive results from separate
  evaluations can restore it. Recovery requires new measurements.
- Use a genuinely unseen test set, freeze decisions at several checkpoints,
  and compare to fixed methods at equal budget. Report order sensitivity and
  regressions. Improvement over one initial choice can hide a weak default.

## Record the trial

Supply `observations.json` with exactly these fields.

| Field | Meaning |
| --- | --- |
| `method` | The selected catalog ID |
| `source_hash` | The original dataset identity |
| `primary` | Array of test rows from the first fit |
| `replication` | Array of test rows from a separate fit |

Each row is an array of three values, in order. Use a stable sample hash,
a Boolean indicating whether the candidate was correct and a Boolean for
the baseline on that same example. Hash a source-stable sample identity
without partition labels. Both arrays must contain 1 to 100,000 rows,
with no duplicate hashes across either array. The host must check training
leakage, label quality, duplicate subjects and split independence.

```bash
xscientist research methods trial "${catalog[@]}" \
  --decision-hash "$DECISION_HASH" --observations observations.json --quality 1 --json
```

The CLI reads completed pairs. For live execution call the SDK with your
own evaluator that accepts a method ID and returns the same four fields.

```python
from xscientist.research_trials import run_method_trial

def run_one_source(study, source_hash, evaluate, quality):
    return run_method_trial(
        study,
        methods=["knn7-standard", "extra-trees128", "rbf-standard"],
        domain="tabular-logistic-v1",
        source_hash=source_hash,
        evaluate=evaluate,
        quality=quality,
    )
```

The evaluator runs outside the study lock. Write raw predictions outside
the study. The SDK verifies the study did not change, computes both signed
gains, and uses a deterministic measured judge for the primary comparison.
Exact paired tests are calculated for up to 1,000 discordant examples per
partition. Larger comparisons are descriptive. Quality is a producer
declaration between 0 and 1. A disjoint test split is weaker than an
independent replication by another research group.

The first checkpoint records the attempt, measurements, ranking and review.
The second adds a replayable outcome. These are separate commits. If the
process stops between them, inspect pending work and the recorded evidence
before retrying. A verified measurement can be attached via
`research_method_assets.record_method_outcome`. Commit it before ranking again.
Studies that require formal admission must use their approved execution path.

## Choose an experiment from training features

Keep the host's method catalog and baseline fixed across sources. Split the
data first. Store only the training partition in `training.json`, with numeric
rows in `features` and their integer class IDs in `labels`. Run these commands
outside the study. The CLI accepts files up to 20 MiB each.

```bash
xscientist research methods profile --training training.json --source-hash "$SOURCE_HASH" \
  --modality video --baseline lr-v1 > profile.json
design=(--repo ./study --domain accuracy-lr-v1 --source-hash "$SOURCE_HASH" \
  --profile profile.json --memory conditional --budget 1 --method trees --method rbf)
xscientist research methods rank "${design[@]}" --phase learn > plan.json
```

Use `tabular` or `text` for numeric feature rows. For `image`, keep the same
pixel order across samples. For `video`, one row can contain a single clip's
motion measurements in time order. For `signal`, one row can represent a
spectrum. Ordered variation is measured within a row. Extract features in the
host and keep related subjects, scenes and clips together when splitting.
An action observation alone cannot stand in for labeled measurements.

The profile binds the declared source and baseline to sample, feature and
class counts, imbalance, sparsity, correlation, separation and ordered
variation. Its hash authenticates no data collection or split procedure.
The study stores this summary with both copies of the measurement. The
ARA reader verifies both and the active outcome before returning the profile.

| Memory | Evidence for a profiled proposal | Deployment |
| --- | --- | --- |
| `none` | No previous gains | Fixed baseline |
| `global` | Same domain and baseline, all modalities | Supported leader or baseline |
| `conditional` | Also require matching modality and similarity at least 0.65 | Supported leader or baseline |

Similarity uses the exponential of the negative weighted distance between
training summaries. This heuristic needs validation on the target cohort.
Eligible evidence follows the gain, quality and demotion rules above.
Inspect `retrieved`, `skipped`, `rows` and `reason`. Older measurements
without a profile cannot vote here. Omitting the profile keeps the earlier
ranking behavior. The older cross-domain option `--transfer` is separate.

Learning can `explore`, `replicate`, `exploit` or `wait`. On a paid action
use the selected challenger with the specified baseline, then pass the
same design and the saved decision hash to `methods trial`. A zero budget
or a fully demoted learning catalog stops execution. Use `--phase deploy`
for a recommendation only. Insufficient support returns `retain_baseline`.

For multiple learning sources, supply a fixed order of training profiles.
The host callback accepts a source hash and one challenger ID. It returns
the same paired observations described above. Each completed comparison
costs one budget unit and adds committed evidence before the next choice.

```python
from xscientist.research_campaign import run_research_campaign

def run_series(study, training_profiles, evaluate):
    return run_research_campaign(
        study, methods=["trees", "rbf"], domain="accuracy-lr-v1",
        profiles=training_profiles, budget=8, quality=1.0,
        memory="conditional", evaluate=evaluate,
    )
```

The campaign returns the ordered trace, remaining budget and any blocked
decision. The budget applies to one call. On errors, earlier checkpoints
remain in the study. Inspect them before resuming with the remaining sources.

## Measure transfer on unseen sources

Prepare `heldout.json` as an array of training profiles for distinct withheld
sources. Keep every test outcome sealed until all snapshots are locked.
Save checkpoint zero before learning. Save further snapshots after adding
new sources, with step indices increasing by one.

```bash
cohort=(--repo ./study --domain accuracy-lr-v1 --profiles heldout.json \
  --method trees --method rbf)
xscientist research methods snapshot "${cohort[@]}" --step 0 > cold.json
# Run learning trials on separate sources here.
xscientist research methods snapshot "${cohort[@]}" --step 1 > learned.json
xscientist research methods lock --snapshot cold.json --snapshot learned.json > frozen.json
```

The snapshot checks declared experiment datasets on the current branch.
It cannot detect external use or a differently hashed copy. Each snapshot
compares three policies on one shared ARA history. To compare different
data acquisition strategies, run separate studies. Keep `protocol_hash`
from the lock in an independent record before scoring and use that value
as `PIN`. Save raw predictions and the snapshots for audit.

```bash
xscientist research methods evaluate --protocol frozen.json --protocol-hash "$PIN" \
  --scores scores.json > comparison.json
```

Supply exactly one score for each distinct source and method selected at
any step. Each row in the JSON array has `source_hash`, `method`,
`accuracy` and `replication_accuracy`. Both accuracies are fractions.
The lower-level `lock --checkpoints` accepts an array of checkpoint objects
with `step`, cumulative `learning_sources` and `tasks`. Each task has
`source_hash`, `modality` and `choices` mapping the three memory modes to
equal-length lists of method IDs. This route relies on the caller for
provenance. One scored model per arm is the default. Multiple choices
are averaged within source. The budget does not measure wall time.

Only the final checkpoint controls the recommendation. Check primary and
replication separately. Negative mean changes against either control or
a negative modality mean against the fixed baseline suggest `rollback`.
Review requires gains in every modality across at least two modalities,
no source loss against the baseline, positive leave-one-source-out means
and two-sided sign test p-values at most 0.05 against both controls.
Other results return `insufficient_evidence`. Even `candidate_for_review`
is advisory. No command rewrites history or promotes a scientific claim.

## Bring a video observation into the same study

Use a [pinned action search and second review](VIDEO_ACTIONS.md) over committed
source frames. Supply the original step strings and trusted hashes separately.

```bash
xscientist research methods cite-action --repo ./study --asset "$ASSET" \
  --step "$BEFORE" --step "$AFTER" --search candidate.json --search-hash "$SEARCH_HASH" \
  --confirmation second.json --confirmation-hash "$CONFIRMATION_HASH"
xscientist research checkpoint --repo ./study --stage evidence --subject "Bind sampled observation"
xscientist research workflow run samples-01 --repo ./study --target "$OBSERVATION" \
  --task "Summarize support at the sampled frames" --model "$MODEL" \
  --autonomous --sampled-observations-only --json
```

Set `OBSERVATION` to the returned `evidence_id`. The optional confirmation
and its hash travel together. The observation retains the timestamps,
frame links and review disposition. It remains unverified. A review restricted
to explicit action targets can render a sampled summary if supported. An
unverified proposal alone cannot close a general scientific question.
When using a visual input in separately measured outcomes, supply the
`visual_evidence_id` in both native experiment and evidence metrics. It must
refer to the same committed source. Shared frames, unseen intervals and
uninspected audio cannot supply independent evidence.
