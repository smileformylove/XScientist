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
