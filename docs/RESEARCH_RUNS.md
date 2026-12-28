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

### Compare two runs of a fresh task

Choose a case outside the training run. Set `MODEL` and `TARGET` to the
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

`show` permits historical inspection. `export` writes only the current verified
procedure to stdout. Neither command installs scripts, adds tool grants or
authorizes production changes. The library replays the source steps and paired
measurements against [the event schema](../ai_scientist/protocol/schemas/skill_event.schema.json).
Each skill has a linear history of up to 256 events. Check `remaining_events`
in its history. If a version is selected, the last slot must withdraw it so
the limit cannot leave a permanent active selection. Keep the corresponding
CAS bytes with the research repository for later inspection or activation.

## Run a coordinator-led asset review

`research workflow run` starts a new review of existing Research Objects. The
coordinator chooses one action after every specialist response. It can reorder
roles, skip a role, narrow the selection, retry with a new assignment, or ask
for a human decision. The harness checks each handoff against its role schema,
restricts delegation to the original targets, and verifies source references
against the specialist's visible context. It enforces the dispatch limit and
requires a sufficient advisory judgment from the latest specialist before
marking the workflow complete.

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
| `basis_step_refs` and `reason` | Coordinator | Optional explicit basis for a decision. The harness resolves each reference against the coordinator's visible `recent` rows. |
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
