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
