# Research run index

XScientist keeps the execution protocols for actions, rollouts, experiments,
and video inspection separate. The run index is the small coordination layer
that makes one run recoverable across those protocols. It records an immutable
sequence of lifecycle steps:

`plan -> delegate -> execute/inspect -> repair -> judge -> stop`

The index is metadata-only. It stores canonical SHA-256 hashes, action object
IDs, and context object IDs. Prompts, model responses, media bytes, local
paths, and credentials stay in their existing stores and are never copied into
a `research_run` object.

## Record a run

Use the Python API when an executor already has structured values:

```python
from xscientist import ResearchRepository, ResearchRunLedger

repo = ResearchRepository("./study")
run = ResearchRunLedger(repo)
run.append(
    "video-followup-01",
    "plan",
    "plan",
    "completed",
    {"question": "private input"},
    output_value={"plan": "bounded temporal inspection"},
    context_refs=["rso-CONTEXT_ID"],
    next_action="video.inspect",
)
```

The CLI accepts hashes directly, so private values do not cross the command
boundary:

```bash
xscientist research run step video-followup-01 inspect-01 \
  --type inspect --status waiting \
  --input-hash sha256:... --context-ref rso-EVIDENCE_ID \
  --requires-human --next-action video.inspect --repo ./study
```

`action_ref` can point to an existing `research_action` receipt. Context refs
are written as `consumes` edges with the `context_only` role: they provide
evidence to the run, but do not grant experiment permission or promote a
claim. A sequence must advance by one; repeating the same step is idempotent,
while a changed input or a skipped sequence is rejected.

## Recover and inspect

List runs or inspect one run with attention first:

```bash
xscientist research run list --repo ./study
xscientist research run show video-followup-01 --repo ./study --json
```

`show` reports the current step, status, context/action references, and any
`waiting` or `blocked` step that requires a person. The summary includes a
`summary_hash` and `raw_content_included: false`, so it can be safely attached
to a handoff or dashboard. The run index does not replace experiment admission,
evidence verification, or rollout audits; those gates remain authoritative.

## Track a checkpoint reproduction

Pass `--track-run` when executing a recorded reproduction command. Use a
public run ID and reuse it on subsequent attempts, with a fresh destination:

```bash
xscientist research reproduce HEAD --repo ./study --execute \
  --dest ./baseline-rerun-1 --track-run baseline-rerun
xscientist research run show baseline-rerun --repo ./study --goals
```

The ledger stores reproduction outcomes under one logical step. It binds
the resolved checkpoint and, when available, the reproduction receipt by
hash. A successful rerun clears that step from attention. Earlier attempts
remain available in the goal view. Reuse the run ID with a new checkpoint
when a repair changes the source. Scientific reproduction records and
verification use the existing `--record` and authority checks.

Read the [daemon handoff guide](LONG_RUNNING_GUIDE.md#research-run-attention)
to surface outstanding steps across repositories.

## Review a run by goal

Use `--goal-path` when recording a step and `--goals` when reading the run.
Executors can pass the same ordered goal IDs as `goal_path` to
`ResearchRunLedger.append()`. Use public identifiers such as
`collect-evidence/sample-frames`. Steps for the same subgoal can be recorded
at different points in the run, with each step retaining its original sequence.

```bash
xscientist research run step video-followup-01 inspect-02 \
  --type inspect --status failed --input-hash sha256:... \
  --goal-path collect-evidence/sample-frames --error-code decode_failed \
  --action-ref rso-ACTION_ID --context-ref rso-EVIDENCE_ID --repo ./study

xscientist research run show video-followup-01 --repo ./study --goals
xscientist research run show video-followup-01 --repo ./study --goals --json
```

The terminal view highlights failures, interruptions, and requests for attention.
The JSON view (also available via `build_research_run_goal_view()`) includes
all steps with their run-step, action, and context references. A successful
repair leaves the earlier failed receipt visible. Steps without a goal path
remain in the unassigned group. The goal view is read-only, and `view_hash`
identifies the exact projection. The design draws on [TraceMetis's goal
tree](https://arxiv.org/html/2612.05953v1#S3) and its proposal to label goals
at execution time.

## Record the use of a skill version

Add `--skill-id`, `--skill-artifact-hash`, and `--skill-use` together to
record one skill trial on a step. The Python API takes the equivalent
`skill_trial` mapping with `skill_id`, `skill_artifact_hash`, and `use`.
Use `retrieved` for a suggested skill, `selected` for a decision to try it,
and `activated` when the executor reports that the procedure ran.
`activated` requires an existing action receipt. The goal view includes the
exact artifact hash and the step outcome, including failures.

For two or three procedures on one work action, the Python step API accepts
an ordered `skill_trials` list of `activated` mappings. Use one version per
skill and omit `skill_trial` on that step. Paired evaluation requires an
isolated activation. A composition cannot earn credit for one member.

These are observations supplied by the recording executor. Measure utility
with paired runs under the same task, budget, and evaluator, and use the
[harness audit](EVOLUTION_RUNTIME.md#0-audit-the-evolution-harness) for skill
validation and the [evolution gate](EVOLUTION_GATE.md) for later production
changes. This follows the distinction between skill usage and utility in the
[Dynamic Agent Skills survey](https://arxiv.org/html/2607.10113v1#S8).

## Distill and evaluate a reusable skill

The source build includes a local, advisory skill library. Start with a completed
run of up to 128 steps, with bound action receipts, a final review and a
completed stop. A resolved failure can yield a repair strategy. Other eligible
runs yield a procedure template. The generator selects reviewed instructions
by operation, order and failure type. It keeps raw prompts, tool results,
paths and instance-specific values out of `SKILL.md`.

```bash
xscientist research skill distill --run training-01 --skill check-samples \
  --domain measurement --producer agent:trainer --repo ./study --no-commit
xscientist research skill list --domain measurement --repo ./study
xscientist research skill show --version "$VERSION" --repo ./study
xscientist research workflow contracts --skill --role inspector
```

Set `VERSION` to the full `version_ref` returned by `distill`. Use public
lowercase identifiers with digits and internal hyphens for both skill and
domain, up to 64 characters. Supply `--parent "$VERSION"` when deriving the
next version from a new training run. A stale parent or duplicate artifact is
rejected. `skill diff --left "$VERSION" --right "$NEXT"` compares the verified
Markdown in the current research repository.

The examples use `--no-commit` because the run ledger may contain pending
receipts. This writes local events and CAS pointers. Include them with their
source steps in your next research checkpoint. Omit the flag for an individual
checkpoint in a clean study. The Python entry point is
`SkillLibrary(ResearchRepository("./study"))` from `xscientist`.
Pass `commit=False` to its write methods for the same local behavior.

### Derive a shared procedure from several runs

For a new skill, repeat `--run` in the distillation command. Choose either
the single-run example above or this one for the first version.

```bash
xscientist research skill distill --run training-01 --run training-02 \
  --skill check-samples --domain measurement --producer agent:trainer \
  --repo ./study --no-commit --json
```

Supply two to eight independently reviewed runs with distinct plan inputs,
no shared action receipts and at most 128 steps in total. The Python method
`library.distill(["training-01", "training-02"], ...)` accepts the same set.
The library sorts the IDs and aligns operations across all runs, keeping
their order. The alignment favors shared work over control steps and must
include an `inspect`, `video.inspect` or `execute` operation.

Read `induction.shared_steps` for the common procedure. `branches` records
variations with their position and support. `repairs` records verified
recoveries by operation and failure condition. Each `run_indices` entry
indexes the sorted `source_run_ids` starting at zero. Only the shared steps
and conditional recovery instructions enter the template. All training
cases are excluded from the paired evaluations below.

### Compare two runs of a fresh task

Choose a case outside the training set. Set `MODEL` and `TARGET` to the
configured model and the evidence ID. These workflow commands call the
configured provider. The evaluation itself is local and read-only on the
input traces.

```bash
xscientist research workflow run base-h --task "Check repeat A" \
  --target "$TARGET" --model "$MODEL" --repo ./study
xscientist research workflow run trial-h --task "Check repeat A" \
  --target "$TARGET" --model "$MODEL" --trial-skill "$VERSION" --repo ./study
xscientist research skill evaluate --version "$VERSION" --baseline-run base-h \
  --trial-run trial-h --split historical --evaluator human:reviewer \
  --repo ./study --no-commit
```

Repeat the pair with a different held-out task and fresh run IDs, then
evaluate with `--split holdout`. Keep each pair's model and dispatch and video
budgets fixed. A task and sorted targets identify a native workflow case.
The plan output binds the controls separately. Python responders can pass
`responder_id` to declare their model or implementation. External executors
must provide a stable plan input hash and record the actual activation.
The library checks declared principals against producer provenance. It
cannot authenticate the operators or prove a model followed an instruction.

Only the inspector and repair planner receive the procedure. Their request
contains `skill_id`, `domain`, `version_ref`, `skill_artifact_hash`, `mode`
and `markdown` under `skill`. The context must fit 1,536 estimated tokens and
6,144 characters of Markdown. Each dispatch rechecks the pin and records the
consumed version and action. If the coordinator skips both roles, the trial
has no activation and cannot qualify. The judge receives the work for review
without the skill field.

| Observed outcome | Recorded decision |
| --- | --- |
| Incomplete baseline, completed trial with independent review | `pass` |
| Both completed, fewer actions or less recorded time with no measured increase | `pass` |
| Lost completion or increased cost on completed runs | `regression` |
| Both incomplete, tied, or missing comparable timing on just one side without a measured regression | `hold` |

When neither side records time, only action counts measure cost. These signals
measure workflow utility. Scientific conclusions still require normal evidence
and promotion checks. A successfully recorded evaluation can have a negative
outcome. Read `evaluation.metrics.decision` and `status` in the response.

### Select, roll back and retire

```bash
xscientist research skill history --skill check-samples --repo ./study
xscientist research skill select --version "$VERSION" --actor human:owner \
  --repo ./study --no-commit
xscientist research skill export --skill check-samples --version "$VERSION" --repo ./study
xscientist research workflow run reuse-01 --task "Check repeat C" --target "$TARGET" \
  --model "$MODEL" --skill-version "$VERSION" --repo ./study
```

Every version starts as a candidate and needs independent passes on both
splits. Each case belongs to one split across the skill history. A version
can use a case once. Versions may share the same baseline run. Training and
trial runs cannot be recycled as evaluations of other cases. A `hold` or
`regression` quarantines the version and clears its current selection.
Subsequent passes cannot erase that result.

To return to an older, previously selected and still reusable version, run
`skill rollback --version "$OLDER" --actor human:owner --reason regression`
under `xscientist research`. Use
`skill retire --version "$VERSION" --actor human:owner --reason obsolete`
to permanently withdraw a version. Both commands accept `--repo` and
`--no-commit`. No fallback is chosen automatically.

`show` permits historical inspection. `export` writes the selected procedure
to stdout while `operating_available` is true. Neither command installs scripts,
adds tool grants or authorizes production changes. The library replays the source steps and paired
measurements against [the event schema](https://github.com/smileformylove/XScientist/blob/main/ai_scientist/protocol/schemas/skill_event.schema.json).
Keep the corresponding CAS bytes with the research repository for inspection
and activation.

### Preview and compose skills for a review

Preview the inspector's context locally. The output contains the complete
Markdown in `skills`, the score and reasons in `matches`, and an estimated
token count. Use `--limit` and `--budget-tokens` to lower the preview limits.

```bash
xscientist research skill retrieve --domain measurement --task "Check calibration samples" \
  --role inspector --limit 2 --budget-tokens 1536 --repo ./study --json
xscientist research workflow contracts --auto-skills --role inspector
```

The offline matcher checks the domain, selection history and artifact bytes.
It combines exact IDs and topic overlap with cosine similarity over a small
English and Chinese vocabulary. Related concepts share part of their weight.
For example, a question about a shot boundary can retrieve a procedure that
inspects video frames. A generic instruction like “review evidence” is too
broad. Role fit, shared operations and recent outcomes adjust the scores. Equivalent procedures are deduplicated. Each role gets at
most three whole procedures within 1,536 estimated tokens. An unrelated task
or an insufficient budget leaves the skill context empty.

Enable retrieval for one review with `--auto-skills DOMAIN`. This sends the
matched procedures to the configured model when a worker is dispatched.
Omit the option to keep automatic retrieval off. The options `--auto-skills`,
`--skill-version` and `--trial-skill` are mutually exclusive.

```bash
xscientist research workflow run review-02 --task "Check calibration samples" \
  --target "$TARGET" --model "$MODEL" --auto-skills measurement --repo ./study --json
```

The workflow ranks once per role from the initial task. It rechecks each
version and selection event before dispatch. A changed selection blocks the
stale handoff. Only `inspector` and `repair_planner` can receive the ordered
`skills` array. Scores stay on the host. Compare `skill_retrieval` in the JSON
report with `skill_usage` to see which recommendations reached a work action.
The text report prints the version, outcome, reason and available status for
each observation, including a change to `retired`.
Python callers can preview with `library.retrieve(task=..., domain=...)` and
enable the same behavior with `run_research_workflow(..., auto_skills="measurement")`.

For a local embedding model, pass `query_vector` and `skill_vectors` together
to either Python method. Key each skill vector by the full `skill_artifact_hash`
from `show`. Use finite, nonzero vectors with the same dimension (2–4,096)
from one encoder. Missing entries use the offline matcher. The current
thresholds for semantic recall are 0.4 for concept similarity and 0.85 for
precomputed embeddings. These are ranking heuristics. The library sends no
embedding requests and stores no vectors in the run ledger.

### Declare prerequisites and measure a member's contribution

Set `BASE` and `CHILD` to exact selected version IDs in one domain. The
following example requires the base procedure before the dependent check.
Repeat `--requires` for additional edges. The graph applies to this request.
In Python pass `skill_requires={child_ref: [base_ref]}`.

```bash
xscientist research skill retrieve --task "Check calibration samples" \
  --domain measurement --requires "$CHILD=$BASE" --repo ./study --json
```

The planner validates every referenced version and rejects cycles. It adds
each matching member with all transitive prerequisites, in dependency order.
A shared prerequisite appears once. If the group cannot fit, the dependent
procedure is skipped. Independently relevant procedures can still match.
Only the active edges appear in `requires`. Inspect the worker's
`skill_requires` field alongside `skills`. Both count against its token budget.
A worker should report a gap if a prerequisite cannot be satisfied.

To compare the full composition against one without the child, choose a
fresh task that matches the child. Both workflows use the configured model.
Keep the provider, task, targets, budgets and graph fixed. Set `responder_id`
for Python responders. Enable the monotonic receipt clock on both runs.

```bash
xscientist research workflow run full --task "Check calibration samples" \
  --target "$TARGET" --model "$MODEL" --auto-skills measurement \
  --requires "$CHILD=$BASE" --record-clock --repo ./study --json
xscientist research workflow run minus-child --task "Check calibration samples" \
  --target "$TARGET" --model "$MODEL" --auto-skills measurement \
  --requires "$CHILD=$BASE" --omit-skill "$CHILD" --record-clock --repo ./study --json
xscientist research skill contribution --full-run full --ablated-run minus-child \
  --repo ./study --json
```

The first step binds `skill_controls.versions` by role, `requires`, the
declared responder flag and a hash of the base controls. The comparison run
records `skill_omission` separately. It removes one leaf wherever it appears,
keeps the other members in order and leaves the slot empty. The omitted run
does not affect the health window. Repeat `--ablated-run` for different
leaves of the same full composition. The Python method is
`library.contribution(full_run="full", ablated_runs=["minus-child"])`.

The local report checks actual activations, evidence, assignments and reviews.
For selected and automatic runs, `workflow_decision` stores a decision and
the full result's digest. The action and step both commit to that pair.
A completed stop needs a final `sufficient` judgment followed by the
coordinator's `stop` decision. Older runs without those commitments cannot
serve as controls for a new contribution report.

`delta` is the full value minus the value with one member removed. Read
`assessment` and `reasons` together. A mismatched plan is rejected. Missing
timing, changes before the intervention and unequal video frame reuse can
make a comparison inconclusive. For example, two runs may send the same
four frames while only the second reuses them. Compare `video_reused_frames`
and `video_decode_operations` before interpreting cost differences.
The report describes one case. It cannot
establish causality, select a candidate or retire a version.

### Compare contributions across tasks

For each fresh case, run one full workflow and one control per omitted member.
Use the same task, targets, model and budgets within a case. Enable
`--record-clock` throughout. The example uses two unconstrained compositions
of the same versions A and B. Omit `--requires` and `--learn-dependencies`
when collecting these cases so either member can be removed.

```bash
xscientist research skill statistics --repo ./study --json \
  --study first=first-minus-a --study first=first-minus-b \
  --study second=second-minus-a --study second=second-minus-b
```

`library.statistics(studies={"first": ["first-minus-a", "first-minus-b"]})`
accepts a mapping of full run IDs to omission IDs, with up to 32 full
runs and six distinct omissions per run. The library reads the underlying
ledger under one shared lock. It rejects reused runs and action receipts.

Read each `strata` entry separately. It fixes the omitted version, planned
order, actual participating roles, remaining members and graph. Each
normalized task and target set counts once per stratum. Conflicting repeats
and confounded cases carry exclusion reasons. `completion.rate_delta` is
the full completion rate minus the omission rate. A value of `0.5` means
one additional reviewed completion per two cases in that sample.
`paired_standard_error` assumes independent cases and `leave_one_out_range`
shows sensitivity to dropping any one case. Both require two included cases.
Costs use only pairs where both runs completed and report missing values
separately. The estimates describe workflow completion and cost. They cannot
establish scientific correctness or trigger promotion or retirement.

### Learn prerequisites from paired omissions

```bash
xscientist research skill dependencies --domain measurement --repo ./study --json
xscientist research skill retrieve --domain measurement --task "Check calibration samples" \
  --role inspector --learn-dependencies --repo ./study --json
xscientist research workflow run reuse --task "Check calibration samples" \
  --target "$TARGET" --model "$MODEL" --auto-skills measurement \
  --learn-dependencies --repo ./study --json
```

`library.dependencies(domain="measurement")` discovers closed, matched
groups. Pass `studies=` or repeat `--study` on `skill dependencies` to audit
a specific subset. Each group needs two exact versions, one active worker
role and both omissions against the same full run. Co-occurrence, run time
and previous deployments of learned graphs provide no votes.

For example, a reviewed full run and a reviewed A-only run with an invalid
B-only worker response suggest that B may need A. The same pattern must
occur on at least two distinct cases and outnumber non-directional votes.
An opposing vote, conflicting repeats, unavailable version, dependency
cycle or a prerequisite closure exceeding three members blocks the
suggestion. Automatic discovery also quarantines the pair if there are
multiple possible matches for a complete group. Check `decisions`,
`ambiguous_pairs`, `skipped` and `studies`. A may simply perform better
alone. The suggested edge is a hypothesis about workflow order.

Retrieval and workflows opt in with `learn_dependencies=True` or the CLI
flag above. They recompute the graph locally. A manual `--requires` list
overrides the suggestions for that child and the combined graph must still
be acyclic. `skill_controls.role_requires` pins active edges separately for
`inspector` and `repair_planner`. `dependency_hash` commits to the learning
report. Save the report with the experimental record if you need its
case-level detail later. Workers receive only the selected procedures and
their own active prerequisites. A prerequisite cannot be omitted in any
role that needs it.

### Reflect on scientific outcomes

```bash
xscientist research skill reflect --version "$VERSION" --run "$RUN" \
  --repo ./study --json
```

Use `library.reflect(version_ref, run_id=run_id)` for an activation with
a recorded observation. `activation_refs` and `context_refs` identify the
worker and its direct targets. The report separates `workflow_outcome`
from `findings`. Follow each `subject_ref`, `source_refs` and `next_check`
to examine method design, evidence, reproducibility or independent review.

This read-only check uses the current evidence and audits claims at
`checkpoint_commit`. A retained confirmatory negative result needs the
locked protocol, verifiable measurements and the committed trajectory
and disposition gates. The preregistered metric must agree across the
bound registry row, evidence and retained JSON artifact. The artifact
must report it once at the top level, under `metrics` or under
`result_summary`. A match yields `terminal_negative_preserved`.
Unsupported formats or conflicting measurements yield
`negative_result_unverified` and require manual review.

A local review can establish declared identity separation only. A missing
gate stays visible even with a favorable review. Empty findings cannot
certify a result. Only a recorded invalid worker response can suggest
reviewing the worker contract. Reflection leaves health, versions and
scientific conclusions unchanged.

### Evaluate long-term scientific outcomes

Run this report on one exact version after recording native workflow
observations. You can inspect a retired version as well. Reports use the
current research checkpoint, so new replications or corrections can change
the result. Archive the JSON together with its `checkpoint_commit` and
`report_hash` when comparing versions over time.

```bash
xscientist research skill outcomes --version "$VERSION" --repo ./study --json
xscientist research skill retrieve --domain measurement --task "Check calibration samples" \
  --rank-by-outcomes --repo ./study --json
xscientist research workflow run review-next --task "Review calibration measurements" \
  --target "$TARGET" --model "$MODEL" --auto-skills measurement \
  --learn-dependencies --rank-by-outcomes --repo ./study --json
```

Python callers can use `library.outcomes(version_ref)` and
`library.retrieve(..., rank_by_outcomes=True)`. Each case records the
observation, final activation, judge handoff and directly reviewed targets.
Combined procedures and failed or unverified workflows receive no individual
scientific credit. The first conclusive use of a task and target set wins.
A result may predate its review. These associations cannot show that the
skill caused an improvement. Use [controlled omission studies](#compare-contributions-across-tasks)
to investigate the effect of removing a procedure on workflow completion.

| Signal | Input and denominator | What `lifetime.rate` measures |
| --- | --- | --- |
| `metrics` | Recomputed candidate and baseline predictions from completed confirmatory attempts or directly derived evidence | Improved comparisons divided by all comparable results, including ties |
| `reproductions` | Directly reviewed claims with independent, executed computational reruns | Verified reruns divided by verified plus failed source units |
| `evidence` | Directly reviewed claims with audited evidence chains | Independently reviewed, complete evidence divided by verified plus deficient units |

Inspect `units`, `source_refs` and `reason_code` before interpreting the
rate. Repeated citations, reruns and aliases of one scientific unit count
once. Conflicting verified results are excluded. `unverified` reports
unresolved units separately. A missing denominator yields `null`.
Missing execution, timeouts, incomplete source objects, unverified identity
separation or inconsistent environments cannot count as failed reruns.
A failed run with an explicit independent verifier can contribute to the
denominator while its state stays `failed`. Only a successful rerun can
pass the reproduction gate. Independence checks use declared provenance.

For a failed independent attempt, call `ResearchLifecycle.reproduction`
with the original v2 receipt, the exact claim and attempt IDs in `reproduces`,
the evaluator's `verifier_id` and `verified=False`. The CLI counterpart is
`research reproduce --execute --record --reproduces "$CLAIM" --verifier "$EVALUATOR"`.
Use `--verified` only to attest a successful computational rerun. Keep the
evaluator separate from the producers of the claim and its inputs.

#### Record comparable experimental measurements

The frozen data manifest must name exactly one read-only JSON split whose
file digest equals the task's `dataset_split_hash`. Include ordered, unique
`sample_ids` and `y_true` arrays. Register the metric, direction, dataset
and baseline in the locked outcome. Attach two JSON files through
`save_experiment(..., result_artifact_paths={"candidate": candidate_path,
"baseline": baseline_path})`. Each file includes `task_id`, `metric`,
`dataset_split_hash`, `version`, `seed`, `sample_ids` and `y_pred`.
Set `configuration.candidate_version` and `configuration.seed`, and record
the matching single seed. The control file's version must match the
registered baseline.

Bind the experiment to its registry row using the normal trajectory
workflow. In `result_summary.comparison`, record `candidate`, `baseline`
and their raw difference `delta` (candidate minus baseline). For example,
an MAE of 0.30 versus 0.50 has a raw difference of −0.20. The report shows
a directional improvement of +0.20. It recomputes accuracy, MAE, MSE or
RMSE from the locked labels and both sets of predictions. It checks the
registry, configuration, evidence and content-addressed artifacts. The
report separates median improvements by dataset, split, metric, direction
and baseline. Unsupported formats stay unverified.

#### Use outcomes for evolution

Each axis retains lifetime statistics and the last five distinct cases
with measurable outcomes. Each case casts at most one directional vote
per axis. A positive trend needs a strict majority with at least two
supporting cases in both windows. A recent negative majority with at least
two negative cases triggers `review_revision` and targeted `next_checks`.
Three supported axes suggest `prioritize_holdout`. One or two suggest
`monitor`. Otherwise the report recommends `collect_more_evidence`.

When `--rank-by-outcomes` is enabled, each supported axis adds two points
to an already relevant candidate. A review concern subtracts two points
per affected axis and suppresses positive bonuses. The maximum adjustment
is six points in either direction. Workflows withhold the current targets
and related measurements from scoring. A target-free CLI preview can
therefore differ from the actual workflow. The operating retirement gate
always uses the complete history.

`outcome_delta`, `outcome_action` and `signal_hash` stay in host match
explanations. `skill_controls.outcome_hash` pins the ranking inputs across
roles and omission arms. Outcome-ranked runs cannot train the dependency
learner. Ranking leaves selection and scientific conclusions unchanged.

### Generate a candidate from research outcomes

An operating Skill can complete its review correctly while the underlying
research shows repeated regressions, failed independent reruns or gaps in
evidence. Use `revise-outcomes` to propose a focused check for the next
review. You can also enable it for a workflow.

```bash
xscientist research skill revise-outcomes --version "$VERSION" --repo ./study --json
xscientist research workflow run review-next --task "Audit the new measurement" \
  --target "$TARGET" --model "$MODEL" --skill-version "$VERSION" \
  --auto-revise-outcomes --repo ./study --json
```

The two commands are alternative entry points. The CLI uses a checkpoint by
default and accepts `--no-commit`. The workflow records its candidate with the
other local workflow objects. It needs one successfully activated version,
a verified judge handoff and a contributing adverse case from this run.
Automatic selection is supported when only one version was actually used.
Omission runs are ineligible. An unrelated review cannot trigger an old trend.

| Repeated observation | New procedure in the candidate |
| --- | --- |
| Paired metric regression | Verify the locked comparison and recompute both scores with the right direction and sample order. |
| Failed independent rerun | Compare the checkpoint, environment, input hashes, seed policy and execution receipt. |
| Deficient evidence | Trace each claim to active evidence and flag missing measurements, conflicts and review gaps. |

Each flagged axis needs at least two distinct adverse cases and a strict
majority in its latest five eligible cases. A missing rerun or a valid
negative conclusion alone does not trigger a change. Multiple flagged axes
can contribute checks to a single child. The generated text uses fixed
instructions to keep raw observations and paths out of the procedure.

The `scientific_outcomes.v1` improvement records `checkpoint_commit`,
`signal_hash`, `observation_refs`, `review` and `next_checks`. Verification
recomputes the signal at the pinned research checkpoint using the parent's
observation history up to the revision. Retain that history and the frozen
artifacts. Repeating the request returns the same child. Its parent stays
selected. Use fresh historical and holdout evaluations followed by explicit
selection before deployment. The workflow reports the candidate or a skip
in `skill_improvement`. `--auto-improve` handles a separate failure path.
The outcome report's `automatic_revision_allowed=false` means ranking
alone has no authority to change a procedure. The opt-in workflow can only
propose a child. The Python equivalents are `library.revise_from_outcomes(version_ref)`
and `auto_revise_outcomes=True` on `run_research_workflow`.

### Measure the effect of Skill access on prediction choices

`skill causal` runs a new paired experiment. It asks whether giving a fixed
model a selected Skill changes the accuracy or error of its choices between
two existing prediction arrays. The original experiment happened earlier.
This design cannot attribute its training gains, reproduction or evidence
quality to the reviewing Skill.

Use a completed, verified confirmatory `experiment_attempt` at the current
research checkpoint with the paired artifacts described above. Use a model
authorized to see **both numerical prediction arrays** and the verified
Skill text. The provider sees the metric and direction. Ground truth,
sample IDs, prior replies, experiment identifiers and scores stay local.
Keep both the receipt and the aggregate report private.

```bash
RECEIPT="$(mktemp -d)/choices.jsonl"
xscientist research skill causal --version "$VERSION" --attempt "$ATTEMPT" \
  --model "$MODEL" --blocks 8 --out "$RECEIPT" --repo ./study --json
# Save receipt_hash from the original output separately as RECEIPT_HASH.
xscientist research skill causal-replay --receipt "$RECEIPT" \
  --receipt-hash "$RECEIPT_HASH" --repo ./study --json
```

1. Choose 2–16 blocks, at most the number of held-out rows. The default
   is four. Sample without replacement up to 64 rows per block, distributing
   them as evenly as possible. Persist the source pins, input hashes, row
   allocation and independent random arm orders before the first call.
2. Make two fresh calls per block with the same model, prompt and rows. Only
   the treatment request includes `skill`. Each reply must contain exactly
   one choice per row, for example `{"choices":["candidate","baseline"]}`.
   Missing or rejected arms remain in the private receipt. Any missing arm
   yields `status=incomplete`, `effect=null` and CLI exit code 3. There is no best-of retry.
3. Verify the sources again and locally score choices against the frozen labels.
   `effect.mean_block_improvement` weights each pair equally. Positive values
   mean higher accuracy or lower MAE, MSE or RMSE. RMSE is evaluated per block.
   Read the paired standard error, leave-one-block-out range, win/tie/loss
   counts and exact two-sided sign-flip p-value together. Each block provides
   one pair regardless of its row count.

The randomization test assumes the sharp null of no effect on any call,
independent requests and no carryover. With four blocks the smallest possible
two-sided p-value is 0.125. Ties can further limit resolution. These are
exploratory, single-run statistics. Report all attempts and account for
repeated testing across versions, models and datasets separately.

The JSONL receipt contains allocation, choices or fixed missing codes and
a result commitment. Replay checks the original hash, source pins and scores
offline. It requires the original checkpoint and selected Skill. A local hash
cannot authenticate the provider, attest independent calls or detect omitted
experiments. Neither command changes selection, health or scientific approval.
The Python API exposes `library.causal` and `library.replay_causal`.
Supply a trusted stateless `responder(role, prompt, request)` and its
`responder_id` to `library.causal`.

### Measure the effect of a Skill on research result reviews

Use `--task metric-audit` to test whether the same model catches a reporting
mistake when it can read the Skill. Choose a new private receipt path.
The default `--task prediction-choice` remains available for row-level decisions.

```bash
AUDIT="$(mktemp -d)/audit.jsonl"
xscientist research skill causal --task metric-audit --version "$VERSION" \
  --attempt "$ATTEMPT" --model "$MODEL" --blocks 8 --out "$AUDIT" --repo ./study --json
```

Each disjoint block needs at least eight held-out samples. The verifier
recomputes candidate and baseline scores from the original paired predictions.
Use a model authorized to receive these aggregate scores, the metric and its
direction, the sample count, a draft and, in the treatment arm, the Skill text.
Raw predictions, labels and the answer key stay local.

The verifier introduces a single reporting error in half the drafts (rounded
down), balancing errors across the candidate, baseline, improvement and
conclusion fields. The rest stay correct. These are temporary drafts. The
research records remain unchanged. The model checks each field against the
displayed evidence, returning `{"issue":"none"}` or the incorrect field name.
The expected improvement is candidate minus baseline for higher-is-better
metrics and baseline minus candidate otherwise. A tie means unchanged.

The primary effect measures the difference in the fraction of correctly
reviewed drafts, including clean drafts. For example, `-0.125` over eight
pairs means one fewer correct review with the Skill. Check `audit.control`
and `audit.skill` for missed defects, false alarms on clean drafts and
incorrect field locations. A high detection recall can coexist with many
false alarms. The errors are controlled, so this experiment cannot estimate
how often researchers make mistakes or how much the Skill helped training.

The same paired call order, missing-response rules and offline replay apply.
Pass `task="metric-audit"` to `library.causal` in Python. Keep the original
`receipt_hash` for `skill causal-replay`. No result changes Skill selection.

### Revise a Skill from audit errors and test it on a separate study

Start with a completed metric audit of the latest available selected parent.
Keep the private receipt outside both studies and its original hash in a
separate trusted location. To generate a candidate from this existing audit,
run the following command.

```bash
xscientist research skill revise-audit --version "$VERSION" --receipt "$AUDIT" \
  --receipt-hash "$AUDIT_HASH" --repo ./study --json
```

For a new audit, add `--auto-revise-audit` to `skill causal --task metric-audit`
to request this step automatically. Use a clean, checkpointed research
repository. The opt-in report adds a separate `revision` result. An incomplete
audit or a clean Skill arm skips the write. If the append is blocked, the
report retains the score and receipt hash and the CLI exits with code 3.
The scoring receipt always refers to the pre-revision checkpoint.

Only errors in the Skill arm trigger changes. False alarms add a clean-draft
acceptance check, missed defects add independent field checks and a wrong
location adds a comparison order. The procedure is generated from fixed
instructions. The ledger binds the parent selection, experiment, checkpoint,
comparison and receipt hashes and the category names. The per-call responses
stay in the private file. Repeating `revise-audit` with the original receipt
returns the existing child. Keep the original selection active and the
candidate unselected for the comparison.

Use the returned child `version_ref` as `CANDIDATE`. Provide a second research
repository containing a committed confirmatory experiment with paired
predictions and the same metric and direction. Choose data independent of
the revision process, with stable, globally distinct sample IDs. The verifier
rejects overlap with the audit splits in this lineage. Renaming or duplicating
examples can defeat an ID check, so record dataset provenance separately.

```bash
TEST="$(mktemp -d)/revision-test.jsonl"
xscientist research skill audit-holdout --version "$CANDIDATE" \
  --training-receipt "$AUDIT" --study ./independent --attempt "$NEW_ATTEMPT" \
  --model "$MODEL" --blocks 8 --out "$TEST" --repo ./study --json
# Save the output receipt_hash separately as TEST_HASH.
xscientist research skill audit-holdout-replay --training-receipt "$AUDIT" \
  --study ./independent --receipt "$TEST" --receipt-hash "$TEST_HASH" \
  --repo ./study --json
```

Both commands verify the private training trial against the original
checkpoint and the child recipe. The live test pins both current checkpoints,
records its randomized plan before the first call and checks the sources
again before scoring. Authorize the chosen model to read both Skill versions
and the holdout aggregates. Each pair uses the same draft and prompt.
`audit.control` is the selected parent and `audit.skill` is the candidate.
A positive `effect.mean_block_improvement` means more correct reviews.
Negative values in `error_delta` mean fewer errors in those categories.
A missing call makes the result incomplete. Replay requires both private
receipts and unchanged study checkpoints. Keep these diagnostics separate
from lifecycle backtests, independent evaluator approval and selection.

Python equivalents are `library.revise_from_audit`, `library.audit_holdout`
and `library.replay_audit_holdout`. Pass a `ResearchRepository` as `study`.
For automatic generation set `auto_revise_audit=True` on `library.causal`.

To check consistency, [replay independent audit rounds](SKILL_AUDIT_ROUNDS.md)
with `skill audit-rounds`. Supply the same candidate and training receipt
plus one pinned receipt for each independent study. The default minimum is
three studies. A regression in any study keeps the parent under this policy.

### Generate a candidate from a failed activation

Enable `--auto-improve` on a selected or automatic workflow to propose a
revision after a recorded single-version worker failure. To recover the
same proposal later, use the failure's run ID and exact parent version.

```bash
xscientist research workflow run review-f --task "Inspect a fresh calibration" \
  --target "$TARGET" --model "$MODEL" --skill-version "$VERSION" \
  --auto-improve --repo ./study --json
xscientist research skill improve --version "$VERSION" --run review-f \
  --repo ./study --no-commit --json
```

The second command applies only when the first run produced an eligible
failure. A failed workflow retains its original status and exit code. Check
`skill_improvement` for the proposed version or a skipped revision. The
Python equivalents are `auto_improve=True` and
`library.improve(version_ref, run_id="review-f", commit=False)`.

For example, an inspector response missing required fields produces a
`missing_fields` diagnosis and a check for observations, gaps and source IDs.
The generator uses fixed corrections tied to the role and diagnosis. The
new `improvement` record links the parent to the observation and failed step.
Raw rejected output stays out of the template. A repeated request returns
the same version. A newer child blocks competing revisions of that parent.
Combined use, provider errors, trials and omission runs cannot trigger this
path. Review the diff, then repeat both independent evaluations on fresh
cases before selecting the candidate.

### Monitor use and recover an interrupted observation

A closed native review records local `observation` events for activated
versions in selected or automatic mode. Checkpoint these with the run's
receipts. Trials remain separate. Each observation binds the selection,
case hash, workflow steps and activations. An activation proves the host
supplied a procedure to a worker. The health signal measures workflow
reliability and cannot establish scientific accuracy or causal impact.

| Result | Evidence used for the version's health |
| --- | --- |
| `success` | A single version was used, the latest work passed independent review and the workflow completed. |
| `failure` | A single version was used and the worker's invalid response remained unresolved at a failed, blocked or waiting stop. |
| `inconclusive` | Multiple versions were used together, a service or budget interrupted the run, or the evidence was insufficient. |

Under `xscientist.skill-health.v1`, only the first conclusive observation
for each distinct case counts, in recording order. The window holds the
last five such cases per version. Three or more failures in a full window
retire the version and clear its selection in the same event. Look for
`sustained_failures` in the decision history. Repeats and inconclusive
observations remain auditable without affecting the window. Training and
evaluation cases cannot contribute operating observations.

```bash
xscientist research skill history --skill check-samples --repo ./study --json
xscientist research skill observe --version "$VERSION" --run review-02 \
  --repo ./study --no-commit --json
```

Use `observe` to replay a run listed in `pending_runs` against its exact
activated version if recording stopped after the terminal step. Repeating
an existing observation returns its event ID. Missing observations pause
reuse, export and reselection. When several observations are missing, replay
`pending_runs` in order. Each terminal receipt links to the previous use so
recovery preserves the original window. If `pending_order_known` is false,
restore the original receipts before proceeding.

Each skill has room for 256 events. Check `health`, `operating_available`,
`reserved_events` and `remaining_events` in the history. Open workflow plans
reserve observation capacity until their terminal step. The final slot is
reserved for withdrawal. Historical versions and receipts remain available
for inspection.

## Run a coordinator-led asset review

See [autonomous reviews and replicated method trials](RESEARCH_TRIALS.md)
for opt-in host routing, paired measurement references, historical method
selection and bounded video evidence.

`research workflow run` starts a new review of existing Research Objects. The
coordinator chooses one action after every specialist response. It can reorder
roles, skip a role, narrow the selection, retry with a new assignment, or ask
for a human decision. The harness checks each handoff against its role schema,
restricts delegation to the original targets, and verifies source references
against the specialist's visible context. It enforces the dispatch limit and
requires a sufficient advisory judgment from the latest specialist before
marking the workflow complete.

For quantitative comparisons, the Judge prompt asks for the requested
measurements, differences and units within the observed scope. Claims of
statistical significance need a supporting test in a cited source. A
descriptive question can be answered with measurements alone. When the
question asks for inference, the Judge should flag a missing test.
Review the cited evidence before using a verdict. Schema validation checks
the response structure and source IDs and cannot establish statistical validity.

| Role | Input and context | Required output |
| --- | --- | --- |
| `coordinator` | Full target set, `decide` snapshot, and up to three specialist results | `delegate` with role, assignment and target IDs, or `wait` or `stop` with a reason |
| `planner` | Assigned targets, `decide` snapshot, and relevant inspection, repair, or judgment results | Review steps, success criteria, and a summary |
| `inspector` | Assigned targets, `audit` snapshot, and relevant plan, repair, or judgment results | Observations with source IDs, gaps, and a summary |
| `repair_planner` | Assigned targets, `continue` snapshot, and relevant inspection or judgment results | Proposed repairs, supporting source IDs when available, and a summary |
| `judge` | Assigned targets, `audit` snapshot, and relevant plans, observations, or repair proposals | Advisory verdict, source IDs, and a summary |

Every request carries the run and assignment. The harness resolves target
selectors to Research Object IDs, follows provenance and evidence relations, and
localizes relevant evidence fields using the assignment as the search objective.
For example, a linked measurement can become a `context.sources` entry with its
object ID, content hash, lifecycle state, short summary, bounded field excerpt,
and field locator. The source object holds the full record. Role context snapshots
follow the run receipt sequence, so changing the selected assets does not create
competing branches in the repository's ordinary decision-context chain.

Specialist handoffs are restricted to allowed roles, assigned targets, and
visible sources. Each role has its own system prompt, token budget for the asset
snapshot, and JSON Schemas. `contracts` exposes them with their canonical hashes.

```bash
xscientist research workflow contracts --role inspector
xscientist research workflow run evidence-review-01 --repo ./study \
  --target rso-0123456789abcdef --task "Review the evidence for this result" \
  --model MODEL --max-dispatches 4 --json
xscientist research run show evidence-review-01 --repo ./study --goals --json
```

For a first delegation the coordinator should return only `action`, `role`,
`assignment` and `target_ids`. Choose targets from `available_targets`.
When citing an earlier decision, use up to three entries from
`available_step_refs` with a `reason`. Omit `basis_step_refs` when that
list is empty. Source IDs belong in the specialist's evidence fields.

Add `--auto-repair` to `workflow run` or set `auto_repair=True` in Python
to allow one additional call shared by the coordinator and an optional
structured Judge across the entire run. The default is off. For the
coordinator the host can request a correction for malformed JSON, missing or
unexpected fields, or invalid step references. It reuses the same snapshot
and handoffs and sends a fixed `repair.issue` and `repair.instruction`.
The rejected text stays out of the correction prompt. The new decision
must pass the same scope, dispatch and judgment checks. Private values,
unauthorized targets and provider errors do not trigger this retry.

Inspect `repairs_used` in the opt-in report, the first call's `response_issue`
and the corrective call's `repair_of`. The latter links the rejected step in
the run ledger. Both calls remain visible, including an unsuccessful repair.
A repaired run can complete while its Skill outcome remains inconclusive.

### Validate an accuracy comparison

Use `--compare-accuracy` to require a machine-checked result for two accuracy
fields stored as fractions in [0, 1]. Supply one completed or verified
evidence target with a valid measurement hash and a single completed source
experiment. Both records must agree. The two distinct metric keys must end
in `_accuracy`. When counts are included, supply `n` and both corresponding
`*_correct` counts.

```bash
xscientist research workflow contracts --role judge --compare-accuracy
xscientist research workflow run paired-review --repo ./study --target "$EVIDENCE" \
  --task "Compare the two recorded accuracies on this split" --model "$MODEL" \
  --compare-accuracy "$EVIDENCE" logistic_accuracy majority_accuracy \
  --auto-repair --json
```

The host projects the two measures into the Judge's `measurement` input.
Every role receives the original `task` and the same `task_scope`, including
on a retry. It binds the task and sorted original target IDs by hash, the
comparison source ID and content hash, both metric names, the permitted
`inference` and the host's measurement hash. A coordinator can narrow a
delegation only while keeping the pinned evidence visible. The scope gives
no access to targets outside the assignment. The host constructs each specialist's actual assignment
before taking its context snapshot. A proposed assignment cannot add a
significance test to a descriptive task. The measured Judge receives
`recent: []` so other agents' conclusions cannot substitute for the visible
evidence. The coordinator sees specialists' handoffs unless a scope check
quarantines one.

### Disagreements in a measured review

The planner, inspector and repair planner may add an `accuracy_claim` to
their normal result. Cite the pinned `source_id` and supply at least one
measured field. For example, an inspector could include this field.

```json
{
  "accuracy_claim": {
    "source_id": "rso-0123456789abcdef",
    "candidate": 95.33,
    "baseline": 33.33,
    "difference": 62,
    "direction": "higher",
    "inference": "descriptive_only"
  }
}
```

Use percent for both accuracies and percentage points for candidate minus
baseline. Supply `p_value` only for a recorded paired test. In descriptive
mode the generation grammar omits that key, including placeholders. The host checks
every submitted field against the pinned native measurement. It can also
check a small set of complete English assertions tied to that single source,
such as `Candidate 95.33%.`, `The candidate is higher than the baseline.`,
`Gap is 62 percentage points.`, `Inference: descriptive_only` and
`p = 0.004`. It skips questions, negations, proposals and ambiguous citations.
Use structured fields for reliable checking across languages.

Inspect `calls[].scope_check` or the persisted run step for the scope hash,
source, checked fields, conflict fields and decision. A conflicting result
stays in the audit history. The host withholds it from later prompts and
gives only step references, roles and disputed field names to the coordinator
in `scope_conflicts`. A `verified` judgment records `resolved_step_refs`
only after validating the sufficient verdict against the live evidence.
An invalid or negative judgment cannot resolve a disagreement. Inspect
`unresolved_conflicts` in the run report. An `unassessed` step had no
checkable assertions. A `consistent` step passed only the listed checks.

A `sufficient` verdict requires the visible source ID and a `comparison`
object. Omit `summary` for this verdict. The host renders the summary from
the checked measurement. An explicitly supplied summary must match it
exactly. Other verdicts still require an explanation. A completed repair
replaces the rejected Judge call in the active handoff while both attempts
remain in the ledger. For example, 143 and 50 correct predictions
out of 150 give these fields.

```json
{
  "source_id": "rso-0123456789abcdef",
  "candidate": 95.33,
  "baseline": 33.33,
  "unit": "percent",
  "difference": 62.0,
  "difference_unit": "percentage_points",
  "direction": "higher",
  "inference": "descriptive_only"
}
```

The signed difference uses the unrounded rates. Direction is `higher`,
`lower` or `equal`. The host rejects nonzero differences unresolved at two
decimal places. An invalid structured judgment cannot complete the run.
When a repair is eligible, `measurement_repair` carries a fixed hint and the
original source is checked again. The stop reason uses the verified summary.

With `--auto-repair`, a sufficient reply with an existing comparison may
place a known comparison field at the top level by mistake. The host moves
it into the object only if the destination has no value. It never fills in
a missing value or overrides one. Duplicate JSON keys and ambiguous field
placements fail validation. The complete schema, source and numerical checks
still apply. A successful move records `field_repair.original_hash` (the
canonical hash of the submitted object) and `moved_into_comparison` on the
run step. The input hash still binds the original request. This local operation
does not consume the one extra model call counted by `repairs_used`.

### Request structured generation

Add `--structured-output` to `workflow run` for Ollama, OpenAI Chat or a
configured `openai_compat/<model>` endpoint supporting strict JSON Schema.
The role-specific grammar uses allowed targets, visible identifiers and
remaining dispatches. Negative judgments remain available. The host never
retries with the schema disabled. Unsupported routes, refusals and
incomplete responses fail the call.

Ollama receives the role object directly. For OpenAI and compatible Chat
Completions, the [strict structured output rules](https://developers.openai.com/api/docs/guides/structured-outputs)
require an object root. The transport wraps role alternatives in a required
`result` field, closes all objects and uses explicit nulls for absent optional
fields. The host validates this envelope before stripping those nulls.
Length, pattern, uniqueness, source checks and scientific validation still
apply to the recovered role object. A provider that ignores the grammar
and returns a bare role object fails validation.

Custom responders can build the format with
`xscientist.workflow_decoding.workflow_response_format(role, request, provider="openai_compat")`
and pass the returned format and model text to
`decode_workflow_response(text, response_format)`. Omit `provider` to keep
the Ollama format. Use a provider authorized for the evidence in the request.

For an explicitly recorded paired test, add `--require-paired-test`.
Both metric records must include `n`, both correct counts and the same
`paired_test`. For example, with 80 and 70 correct out of 100, ten pairs
correct only for the candidate and zero only for the baseline are consistent
with the following record.

```json
{
  "method": "mcnemar_exact_two_sided",
  "candidate_metric": "model_accuracy",
  "baseline_metric": "base_accuracy",
  "candidate_only": 10,
  "baseline_only": 0,
  "p_value": 0.001953125
}
```

This example uses `model_accuracy` and `base_accuracy` as the two metric
keys. The verifier checks the paired counts, recomputes the exact two-sided
McNemar p-value and requires the Judge to include it. Limits are 1 billion
observations and 1,000 discordant pairs. Marginal accuracies alone cannot
supply the paired counts. This check does not validate sampling assumptions
or approve scientific claims. In Python use `compare_accuracy=(ref, key_a,
key_b)` and optionally `require_paired_test=True`.

Use the Python API `xscientist.research_workflow.run_research_workflow` to
provide a custom model responder. The CLI sends the task, bounded context and
eligible handoffs to the configured model provider. The output report includes
validated responses. The run and action ledgers retain commitments and object
references, including the exact prompt, contract, and context hashes for calls
sent to the model. They also keep the delegation chain and any failed calls.
Context snapshots preserve the evidence-search objective and bounded source
views. Use a fresh run ID for another review of the same assets.

This workflow reads evidence summaries and records review receipts. Repairs
are proposals, judgments are advisory, and scientific writes and computational
execution continue through their existing admission and authority protocols.

The [Research Agent Harness v2 design](RESEARCH_AGENT_HARNESS.md) proposes
typed handoffs, versioned skill packages, and a shared tool dispatcher.

## Inspect the role-to-role handoff

A role result becomes another role's input through the request's `recent`
array. Each row carries `role`, `status`, `summary`, `step_ref`, and
`target_ids`. A completed row carries the output matching that exact role.
A failed row carries a diagnostic summary. The harness filters the list by
role, target scope and visible sources before invoking a specialist.

| Field | Producer | Consumer and check |
| --- | --- | --- |
| `result.handoff.next_role` | Specialist | Suggested follow-up role for the coordinator |
| `result.handoff.reason` and `missing_inputs` | Specialist | Explain the follow-up and the assets or information it needs |
| `basis_step_refs` and `reason` | Coordinator | Optional explicit basis for a decision. The harness resolves each reference against step IDs from visible `recent` rows and video results. |
| `agent_call.handoff_step_refs` | Harness | Ordered prior step refs supplied in the invocation. The run receipt links these alongside the context snapshot. |

For example, an Inspector can return an observation with its source ID and a
handoff proposing `repair_planner` with the missing comparison. The coordinator
can delegate that role and bind the decision to the Inspector's step ID. The
role's output schema, system prompt, and eligible prior roles can be inspected
with `research workflow contracts --role inspector`. The actual input
handoffs are visible in the goal view of the run.

## Design origin

The lifecycle shape follows the useful part of DeepSeek's
[dsh-superagent-prototype](https://github.com/deepseek-ai/dsh-superagent-prototype):
explicit work states, resumable steps, structured attention, and context that
is separate from authorization. XScientist keeps the implementation local and
content-addressed so existing video assets, evidence packs, and prior
experiments remain reusable without exposing user data.
