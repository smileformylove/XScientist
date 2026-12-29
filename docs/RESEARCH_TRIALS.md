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

## Measure each asset's contribution

Freeze the routes before opening scores. With the study and held-out profiles
above, the host takes one ARA history, chooses the global and conditional
methods and reruns conditional selection without each challenger. The fixed
baseline remains available even when the last challenger is removed.

```bash
xscientist research methods contribution-lock --repo ./study --profiles heldout.json \
  --domain accuracy-lr-v1 --method trees --method rbf \
  --metric accuracy --direction maximize > routes.json
```

Alternatively, supply an external plan with `--spec` alone. This self-contained
example uses one synthetic source and a versioned challenger. Replace the
fixture hash with the actual source identity in a study. List all learning
source hashes separately. A held-out hash cannot occur there or appear twice.

```bash
S=sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
cat > routes-spec.json <<EOF
{"metric":"psnr_db","direction":"maximize","assets":["detail-v2"],
 "learning_sources":[],"tasks":[{"source_hash":"$S","fixed":"base",
 "global":"base","selected":"base","without":{"detail-v2":"base"}}]}
EOF
xscientist research methods contribution-lock --spec routes-spec.json > routes.json
PIN=$(python -c 'import json; print(json.load(open("routes.json"))["protocol_hash"])')
cat > scores.json <<EOF
[{"source_hash":"$S","method":"base","score":22.5},
 {"source_hash":"$S","method":"detail-v2","score":21.0}]
EOF
xscientist research methods contribution-evaluate --protocol routes.json \
  --protocol-hash "$PIN" --scores scores.json > effects.json
```

For either route, keep the original pin separately. Supply one finite score per
source for every asset and its fixed baseline, even for unselected assets.
Use `maximize` for accuracy or PSNR and `minimize` for loss. Positive deltas
always indicate improvement. The example shows a forced loss of 1.5 dB and
zero realized contribution.

| Field under `assets` | Paired comparison, averaged over sources |
| --- | --- |
| `forced_vs_fixed` | Always use the asset versus the fixed baseline. |
| `removal` | Original selection versus selection after removing the asset, including indirect changes. |
| `realized` | Same contrast only where originally selected, with zero elsewhere. `on_selected` averages over selected sources alone. |

The external plan must name a replacement for every asset in `without`.
Include the fixed method in `assets` to test removing it too. The caller
vouches for those choices, independent scoring and unchanged implementations.
An optional `context_hash` binds the plan to an external record. Replaying
previously observed results checks the implementation and adds no independent
holdout evidence.

### Reuse committed development scores

To compare new programs from a [development loop](RESEARCH_PROPOSALS.md#run-a-development-loop),
prepare `batch` with `metric`, `direction`, `baseline`, `programs` (name to
code hash), ordered `feature_names` and `examples`. Each example has
`source_hash`, `domain`, numeric `features` in that order and `scores` keyed
by every program, including the baseline. Supply new `tasks` in the same
format without scores. Derive features from inputs alone.

```python
from xscientist.research_asset_reuse import record_reuse_evidence, snapshot_asset_reuse

ids = record_reuse_evidence(repo, batch)
repo.commit(stage="experiment", subject="Record paired development scores")
routes = snapshot_asset_reuse(repo, evidence_ids=[ids["evidence_id"]], tasks=tasks)
plan = routes["protocol"]
pin = plan["protocol_hash"]
```

Save the plan and pin separately before measuring contributions as above.
The snapshot checks committed evidence and rejects task hashes exposed in
experiment provenance. The host must still check related sources and code
versions. By default, routing uses up to five nearest sources within a standardized
RMS distance of 2.5. Domains support auditing only. A challenger needs at
least two sources, wins on at least two thirds and a mean gain strictly
above `min_gain` after dropping any one source. Otherwise it is ineligible.
With no eligible challenger the baseline wins. Inspect `decisions` for local
support and compare against the pooled choice to isolate the value of routing.

The CLI writes a plan accepted by `methods contribution-evaluate`.
Repeat `--evidence-id` to pool disjoint batches with the same catalog.
Use `--explain` for details and extract its `protocol` field for evaluation.

```bash
xscientist research methods reuse-lock --repo ./study --evidence-id "$EVIDENCE" --tasks tasks.json > routes.json
```

### Choose a transfer policy before scoring

`reuse-lock` accepts at most one of the following options. Omit all three for
the default nearest-neighbor policy. The options also apply to
`design_asset_reuse` and `snapshot_asset_reuse`.

Use `--guard-negative-transfer` (Python
`guard_negative_transfer=True`) to screen local overrides on development
data. Each fold excludes one source and refits the feature scales and both
choices. Guard version `v2` includes every neighbor tied at the fifth
distance in both the query and each training fold. At least two thirds of
the query's neighbors must reproduce the local and pooled choices. On
these sources the local method must pass the same win and gain checks
against both the pooled method and fixed baseline.

Before falling back to a pooled method, the guard tests the fixed baseline
against it across all local neighbors. If the baseline passes the same
checks, routing keeps it and records `harmful_global`. Inspect
`decisions[source_hash]["guard"]` with `--explain` for `fixed_vs_global`,
the original `proposal_reason` on a veto, folds and reruns without each
asset. A specialist with occasional large gains can fail these frequency
checks even when it improves average performance.

Use `--risk-policy` (Python `risk_policy=True`) to rank all methods by the
magnitude of their paired gains and losses against the fixed baseline.
Risk version `v1.1` uses the recorded decimal distance to compute weights as
exact fractions, so a threshold tie cannot pass due to weight rounding.
Older `v1` snapshots remain readable. Compare growth within one version.
The policy keeps the same radius and boundary ties. A neighbor at
standardized distance `d` gets weight `1 / (1 + d²)`. The remaining
development sources share a total weight of one. No source counts twice.

In `--explain`, inspect `decisions[source_hash]["guard"]["candidates"]`.
For each method, `rejection_cost` averages its positive gains and
`expected_loss` averages its loss magnitudes, both including zeros.
The weighted utility is `rejection_cost - 1.5 * expected_loss`. The
`score` is the lowest utility after deleting any one source and
renormalizing the remaining weights. Eligibility requires at least two
neighbors, positive local utility and a score strictly above `min_gain`.
The highest eligible score wins, favoring the pooled method on ties.
Without an eligible method, keep the fixed baseline. `forgone_gain`
estimates the positive gains missed by choosing the selected method over
each alternative. The weights and loss penalty are preset assumptions.
These development estimates cannot establish gains on new tasks.

### Learn task-specific gain and loss weights

Use `--adaptive-risk` (Python `adaptive_risk=True`) to calibrate the two
coefficients for each method on each new task. The input contains only
the source hash, domain and feature vector. Model version `v1` uses the
fixed risk policy above as a prior.

```bash
xscientist research methods reuse-lock --repo ./study --evidence-id "$EVIDENCE" --tasks tasks.json --adaptive-risk --explain > adaptive.json
```

For each development source, refit the feature scales, neighborhood and
background estimates without that source. Predict each method's positive
gain and loss magnitude separately. Skip forecasts with fewer than two
training neighbors. Compare each forecast with the source's actual gain
and loss against the fixed baseline, respecting the direction of the metric.

For each comparison, divide each observed minus predicted component by the
sum of both predicted components and the absolute observed gain. A zero
denominator contributes zero. Round these bounded errors to six decimal
places before learning. Only valid forecasts from the query's neighbors
enter the local fit. Let `w` denote the distance weights above. Add
`sum(w * error) / (2 * (3 + sum(w)))` to 1 for gains and 1.5 for losses
using each component's own errors. The three units of prior weight shrink
noisy estimates toward the fixed values. Fewer than three informative
forecasts leave both weights unchanged.

Inspect `decisions[source_hash]["guard"]["candidates"][method]` for
`gain_weight`, `loss_weight`, and `calibration`. Its `missed_gain` and
`accepted_loss` are weighted averages over the valid neighboring forecasts,
including zeros. They describe the candidate's independent eligibility in
each training fold. The paired audit below measures actual route changes.

Utility becomes `gain_weight * rejection_cost - loss_weight * expected_loss`.
The source deletion check holds the fitted coefficients and distance weights
fixed. The lowest unpenalized paired mean after a deletion, `raw_score`,
must also exceed the margin. Asset removal reruns selection with the
remaining methods, whose calibration is independent of the removed method.
Keep the same catalog when testing whether new evidence improves routing.
Assess newly invented methods separately with matched trials.

### Audit the cost of rejecting a transfer

Freeze two full snapshots at the **same** ARA commit with matching evidence,
tasks, program versions and gain threshold. Choose any two policies
in the order default, transfer guard, fixed risk, adaptive risk.
For example, freeze the guard first and the fixed risk policy second.

```bash
xscientist research methods reuse-lock --repo ./study --evidence-id "$EVIDENCE" --tasks tasks.json --guard-negative-transfer --explain > guard.json
xscientist research methods reuse-lock --repo ./study --evidence-id "$EVIDENCE" --tasks tasks.json --risk-policy --explain > risk.json
```

Keep each snapshot's `protocol.protocol_hash` separately as `$GUARD_PIN`
and `$RISK_PIN` before opening holdout scores. Measure the entire catalog
once, then use a single paired score table.

```bash
xscientist research methods reuse-audit --plain guard.json --plain-hash "$GUARD_PIN" --guarded risk.json --guarded-hash "$RISK_PIN" --scores scores.json
```

The corresponding Python call accepts the first snapshot as `plain` and
the second as `guarded`.

```python
from xscientist.research_transfer_guard import audit_transfer_guard

audit = audit_transfer_guard(
    plain, guarded, scores, plain_hash=plain_pin, guarded_hash=guarded_pin
)
print(audit["vs_plain"], audit["losses_averted"], audit["wins_forgone"])
```

Positive `vs_plain` deltas favor the second policy. An averted loss means
the first choice lost to the fixed baseline and the second tied or beat it.
A forgone win means the first beat the baseline and the second tied or
lost. Partial changes still affect the paired mean. Check `by_reason`
alongside `changed_routes`, which counts switches regardless of benefit.
The audit never promotes a method. Keep holdout results out of tuning.

### Does adding development evidence improve routing?

Freeze two full snapshots (`snapshot_asset_reuse` or `reuse-lock --explain`)
and keep each protocol hash independently before opening holdout scores.
Use the same programs, baseline, features, metric, direction, ordered tasks
and policy version. The later learning sources must strictly contain the
earlier set. Audit the underlying records for unchanged historical measurements
and source independence. Snapshot hashes alone cannot establish either.

```python
from xscientist.research_asset_reuse import compare_reuse_growth

growth = compare_reuse_growth(
    earlier, later, scores, earlier_hash=first_pin, later_hash=second_pin
)
print(growth["vs_earlier"], growth["vs_global"], growth["recommendation"])
```

To compare saved snapshots at the command line, supply the two full JSON
reports from `reuse-lock --explain` and their separately recorded pins.

```bash
xscientist research methods reuse-growth --earlier first.json --earlier-hash "$FIRST_PIN" --later second.json --later-hash "$SECOND_PIN" --scores scores.json
```

Both contrasts use one contribution score table. Positive deltas favor the
later route over the earlier route and the later pooled choice respectively.
Each comparison needs more wins than losses, a two-sided sign-test p-value
at most 0.05 and a positive mean after dropping any one holdout to return
`candidate_for_review`. Otherwise retain the incumbent. This diagnostic
never promotes a policy. Repeated comparisons on the same holdout are
exploratory and require fresh independent confirmation.

### Separate new evidence from new methods

Freeze four full `snapshot_asset_reuse` results before measuring holdouts.
Keep the same policy, thresholds, task profiles, baseline, metric, feature
order and existing program versions throughout. The later history must add
independent development sources. The expanded catalog must add at least
one method. Measure every added method on the earlier sources as well.

| Snapshot key | Development sources | Available programs |
| --- | --- | --- |
| `initial` | Earlier | Original |
| `history` | Expanded | Original |
| `catalog` | Earlier | Expanded |
| `both` | Expanded | Expanded |

Save each `protocol.protocol_hash` independently under the same key in
`pins`. Supply the complete paired development `examples` from `both`.
The evaluator projects those rows down to the source set and method
columns of each cell and checks the corresponding evidence hash. A
revised historical score, feature or domain invalidates this comparison.

```python
from xscientist.research_reuse_evolution import compare_reuse_evolution

report = compare_reuse_evolution(
    snapshots, scores, expected_hashes=pins, examples=examples
)
for effect in ("total", "history_only", "catalog_only",
               "history_on_new_catalog", "catalog_on_new_history", "interaction"):
    row = report[effect]
    print(effect, row["macro_delta"], row["wins"], row["ties"], row["losses"])
```

Use one complete holdout score table for the expanded catalog and the
fixed baseline. Positive effects favor expansion for either metric direction.
`history_only` and `catalog_only` compare each change to `initial`.
`history_on_new_catalog` compares `both` to `catalog`.
`catalog_on_new_history` compares `both` to `history`.
The interaction is the difference between the two history effects computed
within each holdout before averaging. `total` compares `both` to `initial`.
`mean_scores` keeps the metric's original direction. Verify chronology,
source independence and execution costs separately. The report cannot
promote an asset or establish a causal effect on future tasks.

## Measure net benefit after delivery

Define the competing assets as complete delivery procedures. For example,
compare a fixed N1 reconstruction with a new spatial program under the same
input resolution, code limit, compute budget, optional repair and
[detector checks](RESEARCH_PROPOSALS.md#check-a-render-with-multiple-detectors).
Both procedures get the same fallback and the same access to the original
photo. Record which program actually supplied the delivered file. Keep
the discarded candidates and the reasons for withdrawing them.

Freeze a shared scoring contract before collecting paired measurements.
Use a JSON record called `measurement_contract` to describe the measurement
rules, detector and renderer versions, fallback, and cost accounting. Pin its
digest as `context_hash`. Set the weights in advance. Adaptive routing learns from the resulting scores while these
weights stay fixed.

```python
from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from xscientist.research_net_reuse import lock_net_objective, net_score

objective = lock_net_objective(
    byte_cap=98304, cost_cap=10, context_hash=digest(measurement_contract),
)
delivery = dict(psnr=24.0, ssim=0.8, bytes=49152, code=0.75,
                visual=0.75, cost=5, failed=False)
assert net_score(objective, delivery) == 32.45
```

The default net score is
`psnr + 10*ssim + code + visual - 2*bytes/byte_cap - 0.1*cost/cost_cap - 0.05*failed`.
Its units depend on the chosen weights. To change them pass a `weights`
dictionary with all seven keys and nonnegative magnitudes, at least one
positive. The scorer applies the penalty signs. A cap violation invalidates
the row, even for a component with zero weight.

| Outcome | What the host measures |
| --- | --- |
| `psnr`, `ssim` | Re-render the delivered file. Report finite nonnegative dB and SSIM in [−1, 1]. |
| `bytes` | Positive integer size of the complete standalone code, including titles and views. |
| `code` | A score in [0, 1] for [objects read from the code](#read-object-labels-from-svg-code). |
| `visual` | A separate score in [0, 1] for content retained in the rendered pixels. |
| `cost` | Nonnegative total work, including rejected attempts, verification, repair and fallback, in the units of `cost_cap`. |
| `failed` | A boolean marking a failed or withdrawn attempt, even if fallback delivered a usable file. |

Define both semantic scores, the treatment of uncertain objects and the
denominator for empty scenes in the measurement contract. For example,
match class and box one-to-one against reserved annotations and report
precision and recall along with the chosen score. Keep annotation access
out of generation, routing and acceptance. Bound each attempt so a fallback
can fit. If delivery is impossible, record the failure and flag the
incomplete trial. Never drop a source or invent an outcome.

## Audit learning across checkpoints

A development record has `source_hash`, `domain`, numeric `features` and an
`outcomes` dictionary mapping every program name to a delivery like the one
above. The task table contains the first three fields only. Use distinct
sources for proposing new methods, calibrating reuse and final evaluation.
Preselect the number of checkpoints and retain the raw records.

This example uses one cumulative ARA batch per checkpoint. Each pair in
`checkpoints` contains the current name-to-version-hash mapping and its
paired development records. Include the fixed baseline and at least one
challenger. When adding methods, measure them on all earlier development
sources too. Keep the existing versions, feature order, measurement rules
and routing policy unchanged.

```python
from xscientist.research_asset_reuse import record_reuse_evidence, snapshot_asset_reuse
from xscientist.research_net_reuse import (
    net_reuse_batch, lock_net_trajectory, evaluate_net_trajectory,
)

snapshots, pins = [], []
for versions, examples in checkpoints:
    batch = net_reuse_batch(
        objective, baseline="n1", programs=versions,
        feature_names=["edge_fraction", "contrast"], examples=examples,
    )
    eid = record_reuse_evidence(repo, batch)["evidence_id"]
    repo.commit(stage="experiment", subject="Record paired net scores")
    snapshot = snapshot_asset_reuse(
        repo, evidence_ids=[eid], tasks=tasks, adaptive_risk=True,
    )
    snapshots.append(snapshot)
    pins.append(snapshot["protocol"]["protocol_hash"])

trajectory = lock_net_trajectory(
    objective, snapshots, expected_hashes=pins, examples=examples, tasks=tasks,
)
trajectory_pin = trajectory["trajectory_hash"]
```

Save each snapshot and its protocol pin independently. Supply at least
two checkpoints with strictly growing development source sets. The lock
recomputes earlier routes from the last checkpoint's complete development
records and the unlabeled tasks. Its pin also binds the raw components,
so offsetting changes with identical net scores can be detected. Save
that pin before opening the holdout results.

The CLI reads the same JSON objects. Repeat `--checkpoint` in time order
with each full snapshot and its separately trusted protocol hash. Save the
`trajectory_hash` from the first command before measuring holdout outcomes.

```bash
checkpoints=(--objective objective.json --examples examples.json
  --checkpoint first.json "$FIRST_PROTOCOL_HASH"
  --checkpoint second.json "$SECOND_PROTOCOL_HASH")
xscientist research methods net-lock "${checkpoints[@]}" --tasks tasks.json --json
# After measurement, supply the frozen trajectory hash and paired outcomes.
xscientist research methods net-audit "${checkpoints[@]}" --holdouts holdouts.json \
  --trajectory-hash "$TRAJECTORY_HASH" --json
```

Measure all methods in the final catalog on the same holdouts once.
Supply `holdouts` in the original task order, adding only `outcomes` to each
task. Use the final checkpoint even if an earlier one scores better.

```python
audit = evaluate_net_trajectory(
    objective, snapshots, expected_hashes=pins, examples=examples,
    holdouts=holdouts, expected_trajectory_hash=trajectory_pin,
)
print(audit["vs_first"], audit["vs_baseline"], audit["regressions"])
```

Inspect `rounds` for raw means and paired changes. In `components`, positive
deltas favor the final route over the fixed baseline, so positive bytes mean
bytes saved. Review requires a pinned trajectory, strictly increasing net
means and no mean component regressions against the baseline. Against both
the first checkpoint and the baseline, the final checkpoint needs more wins
than losses, a two-sided sign-test p-value at most 0.025 and positive mean
gain after dropping any one holdout. Without the trajectory pin the report
is diagnostic only. A recommendation never promotes a method.

Report raw and delivered comparisons separately. Use the
[four-snapshot comparison](#separate-new-evidence-from-new-methods) to
separate changes to the catalog from changes to the evidence. Retuning
on these results requires a fresh holdout to test the revised policy.

## Reconsider rejected assets

An incumbent can miss a useful method when it predicts high risk. Take one
full `reuse-lock --explain` snapshot from a committed net-benefit comparison.
Provide the exact examples, versions, objective and unscored tasks used by
that snapshot. Keep program, repair, fallback and delivery budgets comparable.

```bash
xscientist research methods increment-lock --objective objective.json \
  --snapshot snapshot.json --protocol-hash "$PROTOCOL_HASH" \
  --examples examples.json --tasks tasks.json --json > routes.json
# Save the returned plan_hash independently before collecting holdouts.
xscientist research methods increment-audit --objective objective.json \
  --plan routes.json --plan-hash "$PLAN_HASH" --holdouts holdouts.json --json
```

The Python equivalents are `lock_incremental_reuse` and
`audit_incremental_reuse` in `xscientist.research_incremental_reuse`.
Each training target is the delivered net score of a method minus the
baseline on the same source. Only input features enter the neighbor search.
For each method, held-source-out forecasts calibrate the penalty for loss
and sensitivity to dropping a neighbor. A new selection needs at least two
neighbors, support after removing any one of them and enough gain after the
penalty. Existing nonbaseline selections stay fixed.

Keep evaluation sources independent and supply every method's outcome in
each task, in the original task order. Count a false rejection once per
source when the policy chose the baseline despite an alternative above
`min_gain`. This count can fall even when the replacement loses. Check
`routing.recovered`, `routing.introduced_harm`, `vs_incumbent` and
`vs_baseline` together. Use `forecast_error` to test bias against measured
gains. Repeat on prespecified checkpoints to distinguish an improvement over
the baseline from an improvement over the first round.

## Forecast the joint benefit of reuse

Add `--counterfactual` to **both** `increment-lock` and `increment-audit`
above to reconsider every method, including existing selections. The
corresponding functions in `xscientist.research_counterfactual_reuse` are
`lock_counterfactual_reuse` and `audit_counterfactual_reuse`.

This requires paired outcomes for every method on every source, including
repairs and fallback. Selected-only logs leave the other outcomes unknown.
The policy predicts differences from the baseline in net score and each
component. It measures how often a shorter file, a gain over the margin
and retention of PSNR, SSIM, code and visual scores occurred **together**.
At least two local successes and a stable forecast are required. Calibration
excludes each development source in turn and discounts the best activation.
If calibration or local support is insufficient the baseline may be selected
every time. Check missed gains and forecast errors alongside avoided harm.

For a longitudinal test, save each snapshot and plan with its own trusted
hash. Keep the objective and ordered, unscored tasks fixed. Provide the
full final matrix of raw development outcomes in `examples`.

```python
from xscientist.research_counterfactual_trajectory import (
    lock_counterfactual_trajectory, evaluate_counterfactual_trajectory,
)

history = lock_counterfactual_trajectory(
    objective, snapshots, expected_hashes=protocol_hashes, examples=examples,
    tasks=tasks, plans=plans, expected_plan_hashes=plan_hashes,
)
# Store history["trajectory_hash"] independently before measuring holdouts.
report = evaluate_counterfactual_trajectory(
    objective, history, expected_trajectory_hash=trusted_hash, holdouts=holdouts,
)
```

Each round uses only its own catalog. Compare the last round with the first
and baseline, then inspect adjacent changes, joint wins and `monotone`.
The panel is shared across rounds. A positive score alone cannot establish
improvement on every component or sustained learning.

For CLI replay, repeat `--counterfactual-plan FILE HASH` once per
`--checkpoint FILE HASH` in the same chronological order on both
`net-lock` and `net-audit`. Each plan comes from `increment-lock
--counterfactual`. Pass its independently saved `plan_hash` next to the
file. Use the resulting counterfactual `trajectory_hash` for the audit.
Dropping a plan, changing its order or using the original net trajectory
hash fails verification.

## Learn rejection and transfer costs together

Use `--joint-cost` on both `increment-lock` and `increment-audit` with
the same paired inputs as the counterfactual study. The Python functions
are `lock_joint_reuse` and `audit_joint_reuse` in
`xscientist.research_joint_reuse`. Keep the incremental selection as an
explicit comparator on the same catalog and evaluation budget.

Each development source is held out once. Candidate policies change the
price of abstaining, the price of a harmful transfer and whether local
observations borrow one neighbor's worth of global evidence. All policies
face the same loss on the withheld source. It charges missed opportunities,
choosing a weaker asset, net harm, margin shortfall and component losses.
A joint win earns extra credit during calibration. The raw evaluation
objective stays fixed. Both avoided cost and excess net benefit must remain
positive after dropping the strongest activation. The policy can abstain.

Compare `costs.selected`, `costs.incremental` and `costs.baseline` with
the measured net and semantic outcomes. Preserve each plan and its hash
for the same `net-lock` and `net-audit` workflow. The trajectory uses the
underlying `counterfactual_hash`, while the joint report adds cost totals.

## Calibrate semantic risk from final deliveries

Choose `--semantic-risk` on both commands to compare the calibrated route
with the strict joint-cost rule. The default route and the other policy
flags are unchanged. The Python entry points are `lock_semantic_reuse`
and `audit_semantic_reuse` in `xscientist.research_semantic_reuse`.

```bash
xscientist research methods increment-lock --semantic-risk \
  --objective objective.json --snapshot snapshot.json \
  --protocol-hash "$PROTOCOL_HASH" --examples examples.json \
  --tasks tasks.json --json > semantic-plan.json
# Store plan_hash independently before measuring the unseen tasks.
xscientist research methods increment-audit --semantic-risk \
  --objective objective.json --plan semantic-plan.json \
  --plan-hash "$PLAN_HASH" --holdouts holdouts.json --json
```

Use one committed snapshot with a fixed evaluator context, program
versions and budget. Supply paired **final** outcomes for every method
on each development source, including attempted work and fallback.
Keep the original component measurements. The net score alone cannot
distinguish a loss of code semantics from an equal gain in visual score.
An unselected evidence batch cannot teach the policy. Previously exposed
sources still cannot become evaluation tasks. Each new checkpoint
recomputes its calibration from the supplied history.

For each source, fit the feature scales, neighbors and optional pooled
prior without that source. The strict route vetoes a negative forecast
on either semantic channel. The calibrated route estimates the frequency
and magnitude of local drops in `code` and `visual` separately. A risky
candidate needs at least two local wins without a semantic drop, over
half the neighbor weight in those wins and a local gain above the margin
after removing any one neighbor. The fitted premium also applies to an
apparently safe average that hides individual losses.

Each released asset must repeatedly beat both the margin and the route it
displaced. Removing the largest improvement must leave a positive surplus.
Unsupported assets lose their exception and the remaining methods compete
again. Across the full development panel the route must reduce joint loss,
improve net return after dropping its best change, and avoid increasing
false rejections, harmful transfers, total harm or the frequency and size
of losses in either channel. Without a supported strict fit or a qualifying
adjustment, `calibration.chosen` is null and the strict decisions stand.

Read `semantic_audit.vs_strict` and `semantic_audit.vs_incremental` on a
fresh holdout. Check `recovered`, `lost_wins`, `introduced_harm` and
`prevented_harm` alongside `mean_net_delta`. The narrower
`semantic_audit.semantic_veto` counts a recovery only when the strict
policy abstained and the selected asset was itself vetoed. Inspect
`semantic_audit.by_source` to trace an individual switch. Fit diagnostics
are development estimates. They cannot authorize promotion. Use the
[trajectory workflow](#forecast-the-joint-benefit-of-reuse) with independent
plan pins to evaluate a growing history. Each calibrated round adds
`semantic_policy`, a compact `semantic_audit` and the paired `vs_strict`
comparison. A null policy means the round retained the strict decisions.
Use the single-plan audit for the individual source records.

## Check visual fidelity and required parts

Before scoring, pin the distinct source, baseline and candidate file hashes,
required parts and edit limits. This example uses four same-size RGB8 PNGs
at least 32 by 16 pixels. Adjust the boxes to fit the scene. Each pair must
be disjoint and equal in area, with exclusive right and bottom coordinates.
The edit changes just the handle on the candidate in the same view.

```bash
python - <<'PYTHON'
import hashlib, json, pathlib
spec = {name + "_hash": "sha256:" + hashlib.sha256(
    pathlib.Path(name + ".png").read_bytes()).hexdigest()
    for name in ("source", "baseline", "candidate")}
spec.update(required_parts=["handle"], min_part_mae=8, max_control_mae=2,
            regions={"handle":{"part_box":[0,0,16,16],"control_box":[16,0,32,16]}})
pathlib.Path("review.json").write_text(json.dumps(spec))
PYTHON
xscientist research methods visual-lock --spec review.json > visual.json
PIN=$(python -c 'import json; print(json.load(open("visual.json"))["protocol_hash"])')
cat > images.json <<'EOF'
{"source":"source.png","baseline":"baseline.png","candidate":"candidate.png",
 "standalone":true,"parts":[{"part":"handle","present":true,"edit":"edited.png",
 "part_box":[0,0,16,16],"control_box":[16,0,32,16]}]}
EOF
xscientist research methods visual-evaluate --protocol visual.json \
  --protocol-hash "$PIN" --images images.json > review-result.json
```

Pillow measures source-to-render RGB PSNR and candidate-to-edit MAE in each
box on a 0–255 scale. Local paths are relative to the working directory.
Use single-frame RGB8 JPEG or PNG files. The host must independently check
standalone execution and part presence. Set `standalone` to `null` if unknown.
Omit uninspected parts. Report a missing part with just `part` and
`present: false`, even if the pixel score improves.

For trusted premeasured receipts, use `--observations` instead of `--images`.
The report's `observations` object gives the exact schema, including image
hashes, PSNR values, edit hashes, matching boxes and both MAEs.

```bash
python -c 'import json; print(json.dumps(json.load(open("review-result.json"))["observations"]))' > receipt.json
xscientist research methods visual-evaluate --protocol visual.json \
  --protocol-hash "$PIN" --observations receipt.json
```

A pin detects changed criteria. It cannot authenticate a host's receipt or
prove object identity. Successful locks and contribution reports exit 0.
Visual evaluation exits 0 for `candidate_for_review` and 3 for `reject`,
`needs_evidence` or `retain_baseline`. Inspect `reasons` and
`pixel_semantic_conflict` even on exit 3. Invalid inputs or pins exit 2.

### Check object retention automatically

With Pillow, CPU PyTorch and Torchvision, supply a local SSDLite320 MobileNet
V3 Large COCO V1 checkpoint. The loader checks its digest. For a photo of a
cup, set `paths` to the three image paths keyed by `source`, `baseline` and
`candidate`. Use their three `*_hash` fields from the example above as
`hashes`. Adjust the source box and fix thresholds before inference.

```python
from xscientist import research_visual_semantics as vision

detector = vision.ssdlite_detector(weights_path)
target = dict(part="vessel", label="cup", box=[12, 8, 90, 116])
spec = dict(hashes, targets=[target], min_confidence=0.5, min_iou=0.35)
plan = vision.lock_visual_semantics(spec, detector=detector)
pin = plan["protocol_hash"]  # Store independently before evaluation.
report = vision.evaluate_visual_semantics(
    plan, paths, detector=detector, expected_protocol_hash=pin)
```

The source detection anchors both renders. With an explicit target box,
the source must match that box and each render must match both boxes.
Re-lock older boxed plans to obtain a v2 pin before recomputing. Plans
without boxes keep v1 behavior. A candidate spatial mismatch causes `reject`. Missing, ambiguous or weak detections require more evidence.
`matched` confirms class and location for all targets. Check `rows` for
baseline results. Object identity and editability need separate tests.
For a combined check, `measure_semantic_review` also takes `review_protocol`
and `expected_review_hash` for the same images and parts. Add `standalone`
and `edits` to the paths. Each edit supplies `part`, `edit`, `part_box`
and `control_box`. The detector supplies presence. The edit region must
overlap the matched candidate box. Verify standalone execution independently.

If a float32 detector occasionally rounds the right or bottom edge past
the image boundary, opt in before locking the plan.

```python
from xscientist.research_detector_adapter import float32_boundary_detector

detector = float32_boundary_detector(detector)
plan = vision.lock_visual_semantics(spec, detector=detector)
```

Only `x2` and `y2` overshoots of at most one float32 spacing are snapped to
the boundary. Larger errors still fail validation. The adapter has its own
detector hash. Pin the new plan and re-evaluate all images with the same adapter.

For the CLI, serialize `spec` as `targets.json` and `paths` as `images.json`.
Retain the trusted protocol hash as `$PIN` before evaluation.

```bash
xscientist research methods semantic-lock --spec targets.json --weights "$WEIGHTS" > semantics.json
xscientist research methods semantic-evaluate --protocol semantics.json --protocol-hash "$PIN" --weights "$WEIGHTS" --images images.json
```

Add `--review-protocol` and `--review-hash` together for the combined check.
Exit 0 indicates a match or a candidate for review, 3 means the candidate
did not pass, and 2 signals an input or validation error.

### Summarize semantic failures during development

Use development images only. Key reports and pinned plans by source hash
and keep the detector and thresholds fixed across the cohort.

```python
from xscientist.research_semantic_feedback import summarize_semantic_failures

source = plan["spec"]["source_hash"]
feedback = summarize_semantic_failures({source: report}, protocols={source: plan})
print(feedback["regressions"], feedback["unanchored"], feedback["reasons"])
```

A regression occurs when the candidate loses a baseline match on an
anchored target. Any regression blocks eligibility even if other targets
recover. Weak detections can cause a lost match without proving absence.
An unanchored target lacks a reliable source detection and counts as an
evidence gap. Check reference coverage before changing the candidate.

## Read object labels from SVG code

Measure what can be read from the file separately from what a detector
sees after rendering. The host generates a compact ASCII path drawing
and supplies approved objects. A `title` lists the distinct labels and each
`view` names an object's viewport. The reader recovers class and location
without consulting the original photo or a detector.

```python
from xscientist.research_semantic_svg import encode_semantic_svg, read_semantic_svg

drawing = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="30" height="20" fill-rule="evenodd">'
    '<path id="b1" fill="#aaffaa" d="M3 2H16V18H3Z"/></svg>'
)
objects = [dict(label="green rectangle", box=[3, 2, 16, 18], confidence=0.9)]
code = encode_semantic_svg(drawing, objects, byte_cap=512)
decoded = read_semantic_svg(code)
assert decoded["bytes"] == len(code.encode("ascii"))
assert decoded["objects"][0]["view_id"] == "green_rectangle-1"
assert decoded["objects"][0]["box"] == [3, 2, 16, 18]
```

Read the dimensions, exclusive object bounds, view IDs and SHA-256 directly
from a generated file with no detector or source photo. Add `--compact` to
return the rewritten document under `compact.svg` and the number of saved
bytes under `compact.saved`. The input file stays intact.

```bash
xscientist research methods svg-inspect --file drawing.svg --compact --json
```

The Python equivalent, `compact_semantic_svg` in
`xscientist.research_svg_compaction`, chooses short integer line commands
while keeping vertices, paint order and semantic views. Verify the rendered
pixels and parsed views against the original before taking credit for file
savings. Report optional postprocessing separately if it was introduced
after freezing the experiment.

The encoder accepts the host's narrow path dialect and optional rectangular
repair layer. It strips temporary path IDs and shortens exact colors. Supply
at most 32 objects. Each label contains up to 48 lowercase ASCII letters,
digits and single spaces between words. Use integer boxes with exclusive
right and bottom coordinates and confidence in [0, 1]. Objects compete for room by area times confidence.
The byte cap includes every tag and cannot exceed 1,048,576 bytes. A drawing
that exceeds the cap after compaction raises an error. When space runs out,
whole views may be omitted. Count omissions and check the decoded list.

For an unlabeled render, `consensus_objects` from
`xscientist.research_visual_consensus` accepts the image path,
`expected_hash` and `detectors` and returns object records for this encoder.
An empty list is inconclusive. For source verification, compare the decoded
views with the [multi-detector report](RESEARCH_PROPOSALS.md#check-a-render-with-multiple-detectors)
for the selected role. Re-render the encoded file and verify its pixels,
byte count and hash. A viewport can include background and other objects.
Check independent part edits separately if the goal requires editable
object geometry.

## Verify an object edit

For a standalone semantic SVG, supply native boolean instance masks keyed by
the view IDs from `read_semantic_svg`. Use a fixed segmenter and assignment
rule that only see the source and its predicted objects. Preserve test
annotations for a separate check. The renderer must return a native RGB8
or RGBA8 NumPy array and expose a `renderer_hash` including its settings.

```python
from xscientist.research_object_edit import (
    build_object_scene, read_object_svg, lock_object_edit, apply_object_edit,
)

scene = build_object_scene(
    code, masks, segmenter_hash=segmenter_hash, render=render,
    source_hash=source_hash, byte_cap=65536,
)
objects = read_object_svg(scene["svg"])["objects"]
for obj in objects:
    if not obj["paths"]:
        continue
    for fill in ("#00ffff", None):
        op = lock_object_edit(
            scene, obj["view_id"], expected_scene_hash=scene["scene_hash"],
            color=fill,
        )
        report = apply_object_edit(
            scene, op, expected_edit_hash=op["edit_hash"], masks=masks, render=render,
        )
        print(obj["view_id"], fill, report["changed_pixels"], report["svg_hash"])
```

Save each scene and edit hash before the next stage. A view's `data-paths`
lists zero-based paint indices, excluding clip definitions. The host
requires a visible witness and exclusive ownership within the mask.
Use `xscientist research methods svg-inspect --objects --file scene.svg --json`
to read the assignments or hidden flags offline. Reading alone cannot
verify the assignments.

Each edit starts from the unmodified scene. A null color hides the owned
paint. It can expose underlying paths and does not reconstruct a hidden
background. Empty, over-budget or nonlocal changes raise `ResearchGitError`.
Count failed and unassigned objects when reporting coverage. Report
code length including ownership, the fraction of the real object changed
and the fraction of changes inside its annotated mask. A clean predicted
mask check can still miss an error in the segmentation.

To quantify that error after editing, a separate evaluator can use
`object_reference_hash(source_hash, reference)` from
`xscientist.research_object_measurement`. Pin the independent native
boolean annotation for the same source in the evaluation harness. Once
the original edit report is frozen, call the same module's
`measure_object_edit(scene, op, masks=masks, render=render,
expected_report_hash=report_pin, reference=reference,
expected_reference_hash=annotation_pin)`. This replays a successful edit
and checks its report before comparing the changed pixels to the annotation.
Precision measures localization, while coverage measures completeness.
Record both with the number of excluded or unsuccessful replays.

To reduce bytes after editing, use `compact_object_variants` from
`xscientist.research_object_compaction`. Pass `[scene["svg"], *edits]`
where each edit is a standalone SVG from the same original scene, plus
the same `render=render` callback. It tries shorter starting vertices and
line commands without changing the ordered paint indices. A pixel or
channel mismatch on any variant restores the entire family. Keep the
original receipts and compare both arms with the same compaction pass.
The new files have their own hashes.

## Edit a visible instance

Use `xscientist.research_scene_graph` when the same paint path crosses
object boundaries. Supply the semantic SVG, native boolean masks keyed by
view ID, and a versioned RGBA renderer. Keep the source, model and renderer
identities stable throughout the edit.

```python
from xscientist.research_scene_graph import (
    build_scene_graph, lock_scene_edit, apply_scene_edit,
)

scene = build_scene_graph(
    svg, masks, segmenter_hash=model_hash, source_hash=photo_hash,
    render=render, byte_cap=65536,
)
# Choose an editable view and pin the scene and operation separately.
op = lock_scene_edit(scene, view_id, expected_scene_hash=scene_pin, color="#06a4cd")
edited = apply_scene_edit(
    scene, op, masks=masks, render=render, expected_edit_hash=edit_pin,
)
```

Read the resulting file with `xscientist research methods svg-inspect --scene
--file scene.svg --json`. The graph records visible layers above the
background and ambiguous mask overlaps. Overlaps and unassigned competing
views are protected. When the budget is tight, a layer can cover only part
of the prediction. Inspect `reason`, `mask_pixels`, `exclusive_pixels` and
`layer_pixels` on the original scene record. A complete predicted mask can
still miss the real object. Measure precision and coverage on independent
annotations, counting missed instances in the denominator.

The base render must remain pixel-identical. A recolor verifies the target
RGBA on the entire layer and unchanged pixels outside it. Use `color=None`
to make the layer transparent. Hidden background content stays unknown.

## Move an instance and estimate its background

The functions below live in `xscientist.research_scene_restore`. First
measure the original delivery. For a separate editing copy, optionally
use `prepare_scene_views` with native masks, predictions in mask order,
independent detections on the rendering, model hashes and existing view
assignments. The returned receipt contains updated assignments. Keep both
versions so added labels cannot inflate the original measurement.

```python
selected, protected, evidence = resolve_scene_masks(
    editing_svg, masks, assignments=assignments, segmenter_hash=model_hash,
)
scene = build_scene_graph(
    editing_svg, selected, segmenter_hash=evidence["report_hash"],
    render=render, byte_cap=65536,
)
op = lock_scene_restore(
    scene, view_id, expected_scene_hash=scene_pin,
    protected=protected, offset=[16, 0],
)
moved = apply_scene_restore(
    scene, op, masks=selected, protected=protected, render=render,
    expected_edit_hash=edit_pin,
)
```

Pass `offset=None` for removal. A uniquely matched duplicate mask with
at least 90% IoU can be treated as an alias. Keep ambiguous overlaps
protected. Movement and removal are checked on the rendered scene, with
the original graph retained for further edits. The exposed background
is an estimate made from neighboring colors. A local edit check cannot
verify the hidden content. Measure reconstruction separately by adding
known occlusions to clean examples, then comparing against their original
pixels and a simple fill baseline.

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
