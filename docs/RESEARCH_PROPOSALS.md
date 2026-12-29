# Design new interventions from paired measurements

Use `research methods propose` to ask a model for a hypothesis and new
mathematical expressions. Use `proposal-check` to validate a proposal offline.
Both paths produce the same design format. A host supplies a scientific
question through the task's components, a parent implementation, a fixed
control and one success criterion. The model can invent a formula without
choosing from the catalog used by [method trials](RESEARCH_TRIALS.md).

## Start with a fixed comparison

This illustrative photo experiment allocates a fixed byte budget to
polygons. The host defines what each symbol means, fixes the camera view
and assigns development photos to a stratum before scoring. A priority
expression orders polygons. A tolerance controls simplification.

```bash
cat > context.json <<'EOF'
{
  "parent": "residual-v2",
  "baseline": "fixed-v1",
  "metric": "psnr_db",
  "stratum": "low_texture",
  "direction": "maximize",
  "min_gain": 0.1,
  "components": {
    "priority": "area * contrast**2 / cost",
    "tolerance": "1.4"
  }
}
EOF
cat > proposal.json <<'EOF'
{
  "parent": "residual-v2",
  "baseline": "fixed-v1",
  "metric": "psnr_db",
  "stratum": "low_texture",
  "hypothesis": "Weighting visible area should reduce spending on occluded patches.",
  "changes": {"priority": "area * visible_fraction * contrast**2 / cost"}
}
EOF
xscientist research methods proposal-check --context context.json \
  --proposal proposal.json > design.json
```

The host derives both tests from one directional gain. For `maximize` this
is the candidate score minus the parent score. For `minimize` the sign
reverses. A mean gain at least `min_gain` meets the prediction. A smaller
gain falsifies it on the measured group. A gain over the parent can still
leave the candidate behind the fixed control. Free text is a rationale.
Check it for scientific coherence separately.

Changing multiple components produces a matched single-change design for
each one. The history check replays up to 128 ordered reports and detects
a repeated main intervention or single-change ablation on the same parent.
Whitespace, grouping and equivalent numeric spelling do not create a new
design. A previously proposed ablation still requires measurement evidence.
The check cannot establish general algebraic equivalence.

## Ask the agent for the next experiment

The example below uses **illustrative** values. Replace them with
development measurements from an independently reviewed evaluator.
Keep held-out data out of this loop.

```bash
python - <<'PY'
import hashlib, json
design = json.load(open("design.json"))
json.dump([design], open("history.json", "w"))
pairs = [{
    "proposal_hash": design["proposal_hash"],
    "source_hash": "sha256:" + hashlib.sha256(b"example development task").hexdigest(),
    "parent_score": 20, "candidate_score": 20.2, "baseline_score": 21
}]
json.dump(pairs, open("pairs.json", "w"))
PY
xscientist research methods propose --context context.json \
  --history history.json --observations pairs.json \
  --model ollama/qwen2.5:7b --attempts 3 > round.json
```

The provider must support the structured Chat Completions interface
(Ollama, OpenAI Chat or a compatible endpoint). Use a configured model.
The provider receives the current context, up to four previous designs
and their aggregate feedback. Raw score pairs and source IDs stay local.
Do not put private data in formulas, identifiers or hypothesis text.

The host validates replies against a per-request schema. It requests repairs
for malformed or repeated designs, up to the configured attempt limit
(1 through 5). If the last two compound designs with the same components,
parent, baseline, direction, stratum and metric both lost to both controls,
the next request accepts exactly one component and expression. A transport
failure stops the request. Inspect the trace and `next_action`. Exit 0
returns a design for review, 3 means no valid proposal within budget and
2 indicates invalid inputs or a provider failure. Append the `design`
field of a successful round to the ordered history. Use its `proposal_hash`
in the next observations. Each proposal and source pair is unique.

## Run a development loop

Load `context.json` above. Supply `controls` keyed by development source hash,
each with `parent_score` and `baseline_score`. The host's reviewed
`score_photo` implements the allowed operations with fixed rendering and
scoring settings. Keep the same parent, controls and cohort across rounds.

```python
from xscientist.research_intervention_loop import run_intervention_loop
from xscientist.research_proposal_agent import proposal_responder

def evaluate(arm):
    return {h: score_photo(h, arm["components"]) for h in controls}

run = run_intervention_loop(
    context, controls=controls, respond=proposal_responder(model),
    evaluate=evaluate, rounds=4, budget=12, attempts=3,
    feature_scales={"contrast": {"unit": "rgb8", "min": 0, "max": 255}},
)
print(run["status"], run["spent"], run["selected"])
```

Optional `feature_scales` tell the model, for example, that contrast can reach
255. Use 1–64 entries with ordered finite bounds. Symbols and units start
with an ASCII letter and accept letters, digits and underscores up to 64 and
32 characters respectively. The request and report hashes bind these hints.
The host still checks actual ranges and feasibility.

Each evaluation costs one unit, including failures. The loop reserves enough
budget for the main design and all uncached single changes before starting.
An exception or incomplete score table stops execution. Inspect `trace` for
each comparison. The next model request receives aggregate gains, missed
targets, regression counts, ablation results and the remaining budget.
The comparison with the incumbent uses the same sources as the fixed
baseline. A tie or loss to an earlier winner produces `no_incumbent_gain`,
even if the fixed control was beaten. The model can propose a new
expression to address that failure. Every request includes the current
`incumbent` and its `incumbent_changes` relative to the parent, even when it
predates the four most recent proposals. The initial changes are empty if
the parent is the baseline and `null` if its formula is unknown. The report
records the final choice in `selected` and `selected_changes`.

Only a completed main design can replace the baseline for review. It must
improve on the parent, reach the target, beat the best mean gain over the
baseline so far and avoid any source regression against that baseline.
Keep the [held-out comparison](RESEARCH_TRIALS.md#reuse-committed-development-scores)
separate from this selection.

## Execution and evidence boundaries

Expressions are bounded syntax trees over numbers, symbols, arithmetic and
named calls. XScientist never evaluates generated code. The Python function
`xscientist.research_proposal_agent.propose_intervention` accepts an optional
trusted `feasible(design)` predicate for checking available operations and
numerical domains. Pass a reviewed evaluator with an explicit symbol table
and resource limits. Never use Python eval or exec on model outputs.

The host owns history completeness, source independence, group membership,
baseline identity and the accuracy of measurements. Save the original
comparison, design and evaluation receipts with the study. Check object
retention with [visual review](RESEARCH_TRIALS.md#check-visual-fidelity-and-required-parts)
and freeze [asset replacements](RESEARCH_TRIALS.md#measure-each-assets-contribution)
before scoring new tasks. Only the trusted host callback runs experiments.
Generated proposals cannot update the catalog or promote a scientific claim.
