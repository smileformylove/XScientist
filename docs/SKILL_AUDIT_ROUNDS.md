# Review a Skill revision across independent studies

Use `xscientist research skill audit-rounds` to check whether a candidate consistently improves the accuracy of draft metric reviews compared with its selected parent. The command replays private receipts offline and leaves the Skill selection, evaluations, operational health and research history unchanged.

## Prepare the comparisons

1. Follow [the single-study audit workflow](RESEARCH_RUNS.md) to create a committed audit revision. Retain its exact version ID and the original private training receipt.
2. Choose the studies, model and minimum round count before reviewing results. Plan to include every round. The default minimum is three, and the supported range is two through sixteen.
3. Run `skill audit-holdout` once per study against the same parent and candidate. Use the same model identifier for all holdouts. Specify at least eight blocks per study to cover all four planted defect types. Each block needs at least eight samples.
4. Save each private receipt outside the research repositories. Keep the `receipt_hash` returned by the original run separately in a trusted location. This pin covers the plan and responses. Hashing the file bytes, which include the report footer, gives a different value.

Each holdout needs a separate Git repository and a verified confirmatory comparison with the training metric and direction. Use stable, globally unique sample IDs. The check covers the full splits, including samples outside the randomized subset. Training audit splits from earlier revisions in the lineage are also excluded.

## Replay all rounds

Supply each `--round` as three consecutive arguments in study, receipt and hash order. Replace the variables with the saved paths and pins. The source repository must still have the selected parent available and the child in candidate status.

```bash
xscientist research skill audit-rounds \
  --repo ./study --version "$CANDIDATE" --training-receipt "$AUDIT" \
  --round ./study-a "$RECEIPT_A" "$HASH_A" \
  --round ./study-b "$RECEIPT_B" "$HASH_B" \
  --round ./study-c "$RECEIPT_C" "$HASH_C" \
  --min-rounds 3 --json
```

The Python SDK accepts the same pinned comparisons.

```python
from xscientist.research_vcs import ResearchRepository
from xscientist.skill_library import SkillLibrary

library = SkillLibrary(ResearchRepository("./study"))
report = library.audit_rounds(
    candidate_ref,
    training_receipt=training_receipt,
    rounds=[
        (ResearchRepository("./study-a"), receipt_a, hash_a),
        (ResearchRepository("./study-b"), receipt_b, hash_b),
        (ResearchRepository("./study-c"), receipt_c, hash_c),
    ],
    min_rounds=3,
)
```

The verifier checks the candidate's committed recipe and training receipt, then reconstructs each study, randomized assignment, prompt inputs and scores. Missing responses, changed checkpoints, mixed models, mismatched candidates and invalid receipts stop the entire review. Duplicate receipt hashes, comparisons, checkpoints, shared Git worktrees and overlapping sample IDs also stop it. No round is silently removed.

## Read the result

The `xscientist.skill-audit-rounds.v1` report includes the version and training pins, round summaries in input order, vote counts and a canonical `report_hash`. The hash covers every report field except itself. No paths, sample IDs, Skill text or individual model responses are included.

* `accuracy_delta` is the candidate's exact draft-review accuracy minus the parent's. A value of 0.125 means an increase of 12.5 percentage points. Its sign determines a win, tie or loss.
* `error_delta` gives the change in error counts per study. Positive values indicate more false alarms, missed defects or incorrect field identifications.
* `macro` gives each study equal weight even when block counts differ. Each `macro.error_rate_delta` uses the category count change divided by all blocks in that study, then averages across studies.
* `decision` is `review_candidate` only if every study is a win, every study has at least eight blocks and no error category worsens in any study. Otherwise it is `keep_parent`. The `reason_code` records the first applicable reason.

| Priority | Reason code | Meaning |
| --- | --- | --- |
| 1 | `round_regression` | The candidate loses a study. |
| 2 | `error_regression` | A category gains errors in at least one study. |
| 3 | `insufficient_field_coverage` | A study has fewer than eight blocks. |
| 4 | `no_consistent_improvement` | At least one study ties. |
| 5 | `consistent_improvement` | The candidate meets all review criteria. |

A successful review never promotes the candidate. `automatic_promotion_allowed` is always false. Use the existing lifecycle backtests, independent evaluation and explicit selection process.

The check cannot detect renamed examples, unreported trials, correlated collection or a different model served under the same identifier. Keep provenance and predeclared study membership with the experiment. The review describes accuracy on the supplied draft comparisons. It makes no statistical significance claim or inference about a model's underlying training performance.

## Compare sibling candidates across domains

Create all candidate versions before beginning holdouts. Each uses the same selected parent and pinned private training audit. The default revision uses all observed error types. Repeat `--fix` to choose a subset of observed errors from `false_alarms`, `missed_defects` and `wrong_field`. Repeating the same recipe returns the existing candidate. Candidate creation changes the training checkpoint, which invalidates older holdouts for this comparison.

```sh
xscientist research skill revise-audit --repo "$TRAIN" --version "$PARENT" \
  --receipt "$TRAINING_RECEIPT" --receipt-hash "$TRAINING_HASH" --fix wrong_field --json

xscientist research skill audit-holdout --repo "$TRAIN" --version "$B" \
  --training-receipt "$TRAINING_RECEIPT" --study "$STUDY_1" --attempt "$ATTEMPT_1" \
  --blocks 8 --model "$MODEL" --out "$B1" \
  --match-receipt "$A1" --match-receipt-hash "$A1_HASH" --json
```

First record a normal holdout for candidate A on each study. Supply each pinned A receipt when testing B on that same study. The command verifies the full sibling comparison before making fresh calls with the same rows, planted draft defects and randomized order. It checks both sources again at completion. Model calls send the respective Skill and metric drafts to the configured provider. Preserve each new receipt hash separately.

Replay the complete roster offline. Choose a stable domain slug for each registered dataset, for example `botany` or `materials`. The domain is a caller declaration. The report binds it to a hash of the registered dataset name, task, protocol, study checkpoint and assignment. A dataset may appear under only one domain in the roster. A candidate cannot count the same dataset and task twice, even with a different split.

```sh
xscientist research skill audit-competition --repo "$TRAIN" --model "$MODEL" \
  --training-receipt "$TRAINING_RECEIPT" --min-rounds 2 --json \
  --entry "$A" botany "$STUDY_1" "$A1" "$A1_HASH" \
  --entry "$B" botany "$STUDY_1" "$B1" "$B1_HASH" \
  --entry "$A" materials "$STUDY_2" "$A2" "$A2_HASH" \
  --entry "$B" materials "$STUDY_2" "$B2" "$B2_HASH"
```

The SDK supports `library.revise_from_audit(..., fixes=["wrong_field"])`, `library.audit_holdout(..., match_receipt=a1, match_receipt_hash=a1_hash)` and `library.audit_competition(training_receipt=train, responder_id=model, entries=entries, min_rounds=2)`. Each entry is a tuple of version ID, domain slug, study as a `ResearchRepository`, receipt path and trusted hash. Supply 1–4 candidates, at least two domains each, and 2–16 rounds per candidate. The default minimum is three rounds.

The `xscientist.skill-audit-competition.v1` report gives each domain equal weight and ranks candidates by mean exact review accuracy on identical designs. It declines to rank a single candidate or unmatched studies, challenges or parent inputs. Ties use version IDs for display and produce no winner. A unique highest scorer must also improve on the parent in every round with sufficient coverage and no increase in any error category. A winner is for manual review only. All normal evaluation and selection gates remain in force.

The supplied model name must exactly match the pinned holdout receipts. A declared model identity matching a Skill or experiment producer is ineligible, including role aliases. `same_training_model` discloses reuse of the training reviewer. Names and domain labels cannot prove real operator independence or transfer to a different model. Commit a complete study roster before running comparisons to reduce selective reporting.

## Recover a selected parent after verified worker failures

Use `xscientist research skill auto-rollback --repo "$TRAIN" --version "$CHILD" --json` or `library.auto_rollback(child_ref)` to preview recovery. A successful preview returns `status=eligible` without changing the selection. Repeat with `--apply` or `apply=True` to recheck the evidence under a write lock and commit one advisory rollback.

This is an explicit recovery command. Ordinary workflows still retire an unreliable version and clear the selection. The guard considers only the latest automatic retirement. A child must have been explicitly selected immediately after its direct parent. In the current selection period, at least three of its last five distinct scored workflows must have verified rejected worker responses. Combined use, inconclusive outcomes, duplicates and scientific null results cannot create extra failure votes.

The parent must remain reusable under its historical, holdout and independent evaluation gates and have fewer than three operational failures in its current window. The guard verifies both templates in content-addressed storage, checks the committed event and workflow history, and rejects unfinished or unrecorded use in either period. Changes to the study, manual retirement, unrelated later decisions and insufficient room for future monitoring can all prevent recovery.

An applied decision reports `status=applied`, the new event and commit, the preceding retirement trigger, both selection references and the exact five observation IDs. The event uses `reason_code=sustained_failures` and a versioned `health_guard`. History replay reconstructs that proof from the preceding events. Repeating the same command while the rollback remains the latest event returns `already_applied` and creates no commit. The child stays retired and the parent still requires a separate production gate.

### Recover while recording or replaying an observation

Use the opt-in observer when a completed workflow's run and action receipts have already been committed.

```sh
xscientist research skill observe --repo "$TRAIN" --version "$CHILD" \
  --run "$RUN" --auto-rollback --json
```

The corresponding SDK call is `library.observe(child_ref, run_id=run_id, auto_rollback=True)`. With this option the observer must commit its observations. Combining it with `--no-commit` or `commit=False` fails before recording. The default remains ordinary health monitoring.

The observer first records or reuses the exact observation. If this is the receipt that triggered the latest health retirement, it verifies the committed sources and attempts recovery under the same repository lock. A new triggering observation and its guarded rollback each receive one checkpoint. A previously recorded observation is never written twice. Replaying an earlier run cannot trigger recovery, even when the child is already retired.

The top-level `event_ref`, `commit`, `outcome` and `status` describe the child observation. The `current_ref` reflects the resulting selection. The nested `auto_rollback` object reports `applied`, `already_applied`, `skipped` or `blocked`. Inspect it even if the observation succeeded. A blocked attempt preserves the original receipt. Resolve the validation or storage problem, then repeat the same observe command with the exact run ID. The retry writes only the missing rollback if the guard still passes.
