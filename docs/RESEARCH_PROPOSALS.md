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

## Compose vector operations and learn from visual failures

Use a graph when several outputs share a calculation. This example measures
how each region's contrast differs from the image mean and ranks regions by
the magnitude of that difference.

```python
import numpy as np
from xscientist.research_operation_graph import (
    validate_operation_graph, execute_operation_graph,
)

contract = dict(inputs=["contrast"], outputs=["delta", "priority"],
                arities={"mean": 1, "sub": 2, "abs": 1}, max_nodes=8)
ops = {"mean": np.mean, "sub": np.subtract, "abs": np.abs}
graph = {
    "nodes": [
        {"id": "avg", "op": "mean", "args": ["contrast"]},
        {"id": "diff", "op": "sub", "args": ["contrast", "avg"]},
        {"id": "size", "op": "abs", "args": ["diff"]},
    ],
    "outputs": {"delta": "diff", "priority": "size"},
}
plan = validate_operation_graph(graph, **contract)
pin = plan["graph_hash"]  # Store separately for later replay.
result = execute_operation_graph(plan, {"contrast": np.array([1, 2, 6])},
                                 operations=ops, expected_graph_hash=pin)
assert result["priority"].tolist() == [2, 1, 3]
```

The hash ignores node renaming and declaration order. The host must pin
input data and operation implementations separately, bound resource use
and check dimensions and finite values. Only registered functions run.

For a search, supply `baseline_scores` keyed by development photo hash.
Implement `evaluate_graph(plan)` to execute each proposed graph on those
photos, render under identical constraints and return one receipt per hash.
Each receipt contains `score`, `protocol` from `lock_visual_semantics` and
`report` from [automatic object review](RESEARCH_TRIALS.md#check-object-retention-automatically).
Keep the detector, targets, thresholds and reference observations fixed.

```python
from xscientist.research_operation_search import run_visual_operation_search
from xscientist.research_proposal_agent import proposal_responder

search = run_visual_operation_search(
    **contract, controls=baseline_scores, rounds=4, metric="psnr_db", min_gain=0.05,
    brief="Use RGB8 contrast to rank regions and adjust detail under 96 KiB.",
    respond=proposal_responder(model), evaluate=evaluate_graph,
)
print(search["status"], search["selected"])
```

Optionally pass `feasible(plan)` to check a detached proposal on fixed,
non-sensitive probes before spending an evaluation. Return `True` to admit
the proposal. Any other return value requests a repair within the attempt
budget. Exceptions stop the run. A probe can detect ineffective operations
on its inputs, but it cannot prove equivalence on every image.

The model proposes a hypothesis and a complete graph each round. The next
request carries aggregate score and detection feedback plus the incumbent.
Selection requires a better paired mean, the target gain, at least one
anchored candidate match, no spatial mismatch and all baseline and incumbent
matches retained. A lost detection blocks selection even when the object's
presence remains uncertain. Inspect `trace` for individual score regression
counts. A winning graph still needs independent evaluation. Keep private
data and held-out observations out of the brief.

## Run a bounded feedback program

Set `program_steps` on `run_visual_operation_search` to request an ordered
program. Omit it to search for a single graph. Each stage supplies a
`graph`, a positive integer `repeat` and a boolean `stop_on_no_gain`.
The sum of repeats must fit the step budget (1–32) before execution.
All graphs share the host contract and each has its own `max_nodes` limit.

Run the next three Python blocks in order with Pillow installed. This
offline example renders a square from a JSON drawing and uses a simple
red-channel detector to test the callbacks. The detector and scripted
proposal are fixtures. Use independent measurements for real experiments.

```python
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from PIL import Image

box = [6, 6, 10, 10]

def pin(path):
    return "sha256:" + hashlib.sha256(Path(path).read_bytes()).hexdigest()

def render(root, name, red, spill=False):
    drawing, image = root / (name + ".json"), root / (name + ".png")
    drawing.write_text(json.dumps(dict(red=red, spill=spill)))
    spec = json.loads(drawing.read_text())
    with Image.new("RGB", (16, 16), (12, 12, 12)) as canvas:
        canvas.paste((spec["red"], 0, 0), tuple(box))
        if spec["spill"]:
            canvas.putpixel((0, 0), (13, 12, 12))
        canvas.save(image)
    return str(drawing), str(image)

def detect(image):
    if image.getpixel((7, 7))[0] < 50:
        return []
    return [dict(label="square", confidence=0.9, box=box)]

detect.detector_hash = "sha256:" + hashlib.sha256(b"red-square-v1").hexdigest()
```

The search passes a validated plan to `evaluate(plan)`. For each source,
the host starts from a fresh baseline and runs `execute_operation_program`.
The executor calls `observe()` for current inputs, then `apply(outputs)` to
advance state and return a finite score. Store each artifact by step.
Step 0 represents the optional initial score. Ties keep the earlier best.
A non-improving step can skip the rest of its stage. The next stage sees
the latest state, even when an earlier artifact scored better.

```python
from operator import add
from xscientist.research_operation_program import execute_operation_program
from xscientist.research_operation_search import run_visual_operation_search
from xscientist.research_visual_semantics import (
    lock_visual_semantics, evaluate_visual_semantics,
)

def stage(delta, repeat):
    node = dict(id="shift", op="add", args=["red", delta])
    graph = dict(nodes=[node], outputs={"next_red": "shift"})
    return dict(graph=graph, repeat=repeat, stop_on_no_gain=True)

def respond(system, request, schema):
    program = dict(stages=[stage(40, 3), stage(-65, 1)])
    return json.dumps(dict(result=dict(
        hypothesis="A coarse increase followed by a correction may reduce error.",
        program=program,
    )))

def evaluate(plan):
    levels, images = [70], [baseline]

    def apply(outputs):
        level = outputs["next_red"]
        if type(level) is not int or not 0 <= level <= 255:
            raise ValueError("invalid red level")
        images.append(render(root, f"step-{len(images)}", level)[1])
        levels.append(level)
        return abs(130 - level)

    run = execute_operation_program(
        plan, expected_program_hash=plan["program_hash"], operations={"add": add},
        observe=lambda: {"red": levels[-1]}, apply=apply,
        initial_score=60, direction="minimize",
    )
    assert levels == [70, 110, 150, 85] and run["selected_step"] == 1
    assert run["trace"][1]["skipped_repeats"] == 1
    paths = dict(source=source, baseline=baseline, candidate=images[run["selected_step"]])
    spec = dict(source_hash=pin(source), baseline_hash=pin(baseline),
                candidate_hash=pin(paths["candidate"]), min_confidence=0.5,
                min_iou=0.35, targets=[dict(part="patch", label="square", box=box)])
    protocol = lock_visual_semantics(spec, detector=detect)
    report = evaluate_visual_semantics(
        protocol, paths, detector=detect, expected_protocol_hash=protocol["protocol_hash"]
    )
    return {pin(source): dict(score=run["best_score"], protocol=protocol, report=report)}

with TemporaryDirectory() as folder:
    root = Path(folder)
    source = render(root, "source", 130)[1]
    baseline = render(root, "baseline", 70)[1]
    search = run_visual_operation_search(
        brief="Reduce absolute error in square intensity.", program_steps=4,
        rounds=1, inputs=["red"], outputs=["next_red"], arities={"add": 2},
        controls={pin(source): 60}, direction="minimize", respond=respond,
        evaluate=evaluate,
    )
    assert search["status"] == "completed" and search["selected"]
```

Search `spent` counts cohort evaluations. Executor `spent` counts executed
steps per source. The host must bound rendering time, memory and output
size separately. Store the validated `program_hash` independently for
replay and pin operation implementations, input data and scoring rules.
A callback exception aborts execution. The host owns cleanup and recovery
of any side effects.

## Repair a lost visual match

`run_local_repair` takes equal-size RGB8 JPEG or PNG paths for `source`,
`baseline` and `candidate`, independent SHA-256 pins for their encoded bytes,
an identified detector and a trusted `repair(request)` callback. It looks for
source objects matched by the baseline but missed by the candidate.
A miss is evidence for investigation. It cannot establish object absence.

The default confidence floor is 0.5 and the minimum intersection over union
is 0.35. The verifier requires 1–32 source anchors. It requests at most
three targets, pads their boxes by two pixels, clips them to the image and
limits their combined area to 75% of all pixels. The callback runs at most
once. Each target's `box` is a half-open rectangle with exclusive right and
bottom edges. Preserve every RGB channel outside the union of those boxes.
With `max_outside_fraction=0.0`, even one changed pixel outside fails.

```python
from xscientist.research_local_repair import run_local_repair

def trial(root, spill):
    paths = {role: render(root, role, red)[1] for role, red in
             (("source", 130), ("baseline", 70), ("candidate", 20))}
    pins = {role: pin(path) for role, path in paths.items()}

    def repair(request):
        if request["targets"][0]["box"] != [4, 4, 12, 12]:
            return None
        artifact, image = render(root, "repair", 120, spill)
        return dict(request_hash=request["request_hash"],
                    artifact=artifact, artifact_hash=pin(artifact),
                    image=image, image_hash=pin(image))

    result = run_local_repair(
        paths, expected_hashes=pins, detector=detect, repair=repair
    )
    if spill:
        assert "outside_region" in result["reasons"]
        assert result["selected"] == "candidate"
        assert result["selected_hash"] == pins["candidate"]
    else:
        assert result["accepted"] and result["selected"] == "repair"
        assert result["recovered"] == 1 and result["lost"] == 0
        assert result["metrics"]["outside_pixels"] == 0

for spill in (False, True):
    with TemporaryDirectory() as folder:
        trial(Path(folder), spill)
```

Write a new artifact and render it to a separate file without changing the
inputs. The host must verify that the image actually came from that artifact.
The verifier checks file hashes, caps the artifact at 98,304 bytes by
default, rejects a pixel copy of the source and allows at most 0.05 dB
PSNR loss relative to the candidate. Every requested region must change,
each requested match must recover and all earlier candidate matches must
survive. Unrequested misses can remain. Inspect `before` and `after`.

A skipped repair (`None`), callback failure or failed acceptance check
selects the original candidate. Use `selected_hash` to identify the chosen
image and retain `request`, `reasons`, `metrics` and `report_hash` for review.
Changed input identities or a changed detector abort verification. Selection
does not restore files, prove standalone execution or promote a scientific claim.

### Repair smaller regions inside a detected object

When a full box would replace useful geometry, opt into
`run_micro_repair`. It uses the same three pinned images, detector and
receipt as `run_local_repair`. The callback must render a fresh artifact
from the **original candidate** at every attempt. Use
`request["attempt"]` (starting at 1) in the output filenames and apply
each half-open `box` in `request["targets"]`. Several rectangles may
refer to the same `part`. No annotated boxes are needed.

```python
from xscientist.research_micro_repair import run_micro_repair

def try_details(paths, pins, detector, render_tiles):
    return run_micro_repair(
        paths, expected_hashes=pins, detector=detector, repair=render_tiles,
        max_attempts=4, max_targets=3, max_target_fraction=0.5,
        max_region_fraction=0.25, max_psnr_drop_db=0.05, byte_budget=98304,
    )
```

The planner rounds the source detection inward to whole pixels, partitions
it into up to four rows and four columns, and ignores tiles whose candidate
and baseline pixels agree. Each remaining tile records the squared RGB
difference between renders, the projected reductions in RGB and edge
error relative to the source, and its priority. The ranking rewards
changes that improve reconstruction and discounts expected RGB loss.
These estimates only guide the host. Acceptance uses the rendered pixels.

Successive attempts consider the top 1, 2, 4 and 8 tiles per object.
The planner skips duplicate proposals and requests at most 32 rectangles
per attempt. By default their union covers at most 25% of the image and
50% of each proposed object's interior, including overlapping tiles.
Even one changed pixel outside the requested union fails. Every requested
tile must change, every requested object must recover and existing
candidate matches must survive. The same byte and PSNR checks apply.

The first passing attempt wins. The report retains the individual
`attempts` in order, each with its own request, measurements and hash.
The next request binds the previous report hash. A zero
`selected_attempt` means the original candidate remains selected.
If no usable region fits, the callback never runs.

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

## Continue invention across development batches

Use `start_continual_search` and `advance_continual_search` to let the
coordinator invent one program per fresh development batch. Every existing
program is remeasured on the new sources before the coordinator proposes
a change. The prompt includes gains, average downside, localization,
confidence and coverage by public group, along with the last three
experiments' diagnoses. It omits image identifiers, paths, target labels
and individual receipts. Groups with only one source are omitted.

```python
from xscientist.research_continual_search import (
    start_continual_search, advance_continual_search,
)

# seed is a validated program. Pin this checkpoint outside the working copy.
state = start_continual_search(
    seeds=[seed], brief=brief, inputs=seed["inputs"], outputs=seed["outputs"],
    arities=seed["arities"], max_nodes=seed["max_nodes"],
    program_steps=seed["max_steps"], batches=4, metric="rgb_psnr_db",
)
pin = state["state_hash"]

for controls, groups, evaluate in development_batches:
    state = advance_continual_search(
        state, expected_state_hash=pin, controls=controls, groups=groups,
        evaluate=evaluate, respond=respond,
    )
    pin = state["state_hash"]
    # Persist this checkpoint and pin before starting another batch.
    if state["status"] != "completed":
        break
    candidate = state["catalog"][-1]
    evidence = state["trace"][-1]
```

Supply a fresh dictionary of source hashes to control scores on each call.
Optional `groups` uses the same keys and public bucket names. The responder
and evaluator have the same signatures as in visual operation search.
The host must keep the detector, thresholds, operators, baseline
implementation and scoring rule fixed. Identical renders of the same
source must have the same score and detections. The host is responsible
for authenticating receipts, withholding evaluation inputs, and checking
source independence beyond file hashes.

`spent` counts whole-cohort evaluations, including replays and failed
callbacks. With one seed and four successful batches the budget is
2 + 3 + 4 + 5 = 14 evaluations. At most 32 programs fit in a search
including its seeds. Canonical schedules prevent repeats under renamed
nodes or equivalent stage splitting. To reject equivalent behavior on
host probes, pin `preflight=True` at creation and supply `feasible` on
each advance. A failed batch stops the search. The returned trace
retains dispatch and receipt hashes and the previous checkpoint hash.

The catalog records every successfully measured proposal for future
retesting, including failures. The trace's `selected` is the best eligible
program on that batch or `None` for the control. Re-evaluate later additions
on earlier development batches before comparing the full catalog.
Freeze any transfer policies separately before measuring holdout outcomes.

## Invent a neighborhood operator

When a development diagnosis points to a missing spatial operation, ask for
its definition and a program that exercises it together. `invent_operator`
takes the original host arities, a validated incumbent, earlier definitions
and a nonempty dictionary of aggregate failures. It sends the brief and
diagnostics to `respond(system, request, response_format)`. Omit holdout
scores, labels, source identities and private data from these inputs.

This small NumPy example uses a saved response in place of a provider. It
tests a change in horizontal contrast on a signed residual field. Replace
`respond` with the model callback for a live proposal.

```python
import json
import numpy as np
from xscientist.research_operation_program import (
    validate_operation_program, execute_operation_program,
)
from xscientist.research_operator_invention import (
    invent_operator, bind_invented_operators,
)

def program(operation):
    node = dict(id="detail", op=operation, args=["residual"])
    graph = dict(nodes=[node], outputs={"signal": "detail"})
    return dict(stages=[dict(graph=graph, repeat=1, stop_on_no_gain=False)])

arities = {"abs": 1}
seed = validate_operation_program(
    program("abs"), inputs=["residual"], outputs=["signal"],
    arities=arities, max_nodes=4, max_steps=1,
)

def respond(system, request, response_format):
    op = dict(name="east", source="identity", reducer="sum", taps=[
        dict(dx=1, dy=0, weight=1), dict(dx=0, dy=0, weight=-1),
    ])
    return json.dumps(dict(result=dict(
        hypothesis="An eastward difference may separate nearby vertical edges.",
        operator=op, program=program("east"),
    )))

proposal = invent_operator(
    brief="Recover vertical boundaries in a signed residual field.",
    failures={"lost_vertical_edges": 3, "sources": 8},
    incumbent=seed, prior=[], arities=arities, respond=respond,
)
trusted = proposal["invention_hash"]  # Store separately before execution.
registry = bind_invented_operators(
    proposal, operations={"abs": np.abs}, expected_invention_hash=trusted,
)
plan = proposal["plan"]
fields = []

def apply(outputs):
    fields.append(outputs["signal"])
    return 0.0

run = execute_operation_program(
    plan, expected_program_hash=plan["program_hash"], operations=registry,
    observe=lambda: {"residual": np.array([[0., 1., 1.]])},
    apply=apply,
)
np.testing.assert_array_equal(fields[0], [[1., 0., 0.]])
```

Each tap reads `field[y + dy, x + dx]`, clamping indices to the image
boundary, and multiplies the sample by its weight. The operator combines
these samples per pixel with `sum`, `median`, `min` or `max`. A sum uses
the supplied weights without normalization. A source of `identity` reads
the input directly. Naming an earlier operator applies it first.

- Use 2–12 distinct integer offsets with coordinates in [−6, 6]. Each
  nonzero weight has magnitude at most 4, with total magnitude at most 16.
- A program can spend at most 192 taps per pixel including every ancestor
  call and scheduled repeat. The library holds up to 16 inventions with
  dependency chains up to eight deep. The full registry fits 64 names.
- At execution each new operator consumes a finite, real 2D NumPy array of
  at most 1,048,576 elements. Input and output magnitudes cannot exceed
  one million. The host bounds the costs of its other operations and renders.

For another round, verify the saved invention and pass its `operators` as
`prior`. Keep the original host arities and callables. Use the seed or an
earlier plan as incumbent. The program hash binds the operation names and
arities. Pin the invention hash to include the bodies and dependency chain,
and retain the host implementation versions. Renaming or reordering taps
does not create a new stencil. Inspect `operator_hashes`, `max_taps` and
`dispatches` for the structural identities, cost bound and request hashes.

The example's constant score only checks execution. In a trial, have
`apply` render and measure each intervention. Run the new program and
incumbent on the same development sources under equal limits. Include the
full cost of added operations and send the next proposal the observed
failures. Keep the registry fixed within each continual search. An expanded
registry starts a new contract. Use [paired delivery measurements](RESEARCH_TRIALS.md#measure-net-benefit-after-delivery)
to test whether new methods improve outcomes.

## Invent a vector representation

Give the research agent aggregate failures on development photos, such as a
high fallback count on fine textures and a loss of subject matches. A model
can change the vertices, orientation, spacing, offset and priority of a
dictionary of polygon motifs. Use the same proposal provider as other
research methods. Pass only development diagnostics to the model.

```bash
xscientist research methods representation-propose --model "$MODEL" \
  --brief "Recover thin edges within the remaining SVG budget" \
  --failures failures.json --prior programs.json --json > proposal.json
```

Use an empty array for the initial history. Append each accepted
`proposal["program"]` to it in chronological order. In Python,
`invent_representation(brief=..., failures=..., prior=..., respond=...)`
accepts an injected structured responder. Invalid or repeated tilings get
bounded correction attempts. A validated program contains at most six
simple polygons and twelve layers. The host alone implements the raster
operations. It can check an existing program with `lock_representation`.

```python
from xscientist.research_image_representation import execute_representation

fit = execute_representation(
    proposal, expected_representation_hash=trusted_hash,
    source=photo_rgb, draft=draft_rgb, interest=source_attention,
    byte_budget=remaining_bytes,
)
candidate = draft_paths[:-6] + fit["paths"] + "</svg>"
```

Pin the representation hash before execution. Supply equally sized RGB8
NumPy arrays, up to 1,048,576 pixels, and optionally a source-only H×W
interest map in [0, 1]. Start from a host path drawing ending in
`</svg>` without clips or named views. Reserve the temporary path ID range
starting at `r900000`. Budget for the whole SVG including later labels and
ownership. The fit estimates color error reduction using approximate
coverage. Measure the actual rendering and recheck subject retention
before accepting it. Use common reconstruction and repair limits across
arms. If a router sees a preliminary rendering, charge that step to both.

## Fall back to a trusted render

When the original photo is available at inference, freeze a known good render
before running a new method. Give the verifier the input photo and two RGB
renders. No human labels or precomputed quality scores enter this decision.

```python
from xscientist.research_visual_fallback import (
    lock_visual_fallback, evaluate_visual_fallback,
)

policy = lock_visual_fallback(
    source_hash=pin(source), baseline_hash=pin(baseline), detector=detector,
    min_gain_db=0.0, min_confidence=0.5, min_iou=0.35,
)
trusted = policy["protocol_hash"]  # Save separately before the trial.
# Render the selected asset, optionally accepting an independently verified edit.
paths = dict(source=source, baseline=baseline, candidate=candidate)
decision = evaluate_visual_fallback(
    policy, paths, detector=detector, expected_protocol_hash=trusted,
    candidate_hash=pin(candidate),
)
chosen = paths[decision["selected"]]
```

Use string paths and the SHA-256 helper above. The candidate must strictly
exceed the locked PSNR margin and retain all source-anchored matches of
the baseline. An exact source copy, a tie, or more than 32 source anchors
retains the baseline. With no high-confidence source anchor, `pixel_only`
records the absence of a semantic check. Invalid pins and invalid detector
output abort verification. The caller retains both versioned artifacts,
verifies rendering and checks `selected_hash` when consuming the choice.

Report pre-fallback and deployed results separately, including the cost
of computing the baseline. An observable reconstruction score can support
this deployment decision. Never substitute a withheld test label.

## Check a render with multiple detectors

Use this gate when the task provides the source image and at least two
detectors. Pin their order, implementations, weights and thresholds. Each
callable must have a distinct `detector_hash`. Check the models' actual
independence separately. Give the baseline and candidate the same rendering,
repair and [semantic encoding](RESEARCH_TRIALS.md#read-object-labels-from-svg-code)
rules. Count the complete files after encoding.

```python
from xscientist.research_visual_consensus import (
    lock_visual_consensus, evaluate_visual_consensus,
)

def choose_render(paths, image_hashes, detectors, baseline_code, candidate_code):
    gate = lock_visual_consensus(
        source_hash=image_hashes["source"], baseline_hash=image_hashes["baseline"],
        detectors=detectors, min_confidence=0.5, min_iou=0.35,
        baseline_bytes=len(baseline_code.encode("utf-8")),
        min_gain_db=0.0, db_per_kib=0.01, max_loss_db=0.02,
        require_anchors=True,
    )
    gate_pin = gate["protocol_hash"]  # Persist independently.
    return evaluate_visual_consensus(
        gate, paths, detectors=detectors, expected_protocol_hash=gate_pin,
        candidate_hash=image_hashes["candidate"],
        candidate_bytes=len(candidate_code.encode("utf-8")),
    )
```

Use the same three path keys and independently verified image hashes as in
the single-detector example. Fix the policy before measuring any challenger.
The example permits at most 0.02 dB of reconstruction loss. The adjusted
gain must strictly exceed `min_gain_db`. It equals the RGB PSNR gain plus
`db_per_kib * (baseline_bytes - candidate_bytes) / 1024`. Omit both byte
counts and leave `db_per_kib` at zero for a quality-only margin. Enforce the
total code cap separately.

Any detector can veto the candidate for losing a baseline match. Losing
a shared match also triggers fallback, even when each detector still finds
a plausible object at a different location. A source copy or more than 32
source anchors in one detector also retains the baseline. Shared objects
require unambiguous same-class matches and pairwise spatial agreement.
With `require_anchors=True`, no shared source object means fallback. By
default the gate can decide without shared objects. `pixel_only` is true
only when every detector lacks source anchors.

Read the overall `selected`, `selected_hash` and `reasons`. The reports in
`models` retain their individual pixel margins. The overall gate replaces
that margin with the size-adjusted comparison while preserving semantic
vetoes. Inspect `objects` by role and `lost_consensus`. Keep an independent
reviewer or withheld annotations outside deployment and report disagreements
even when the gate accepts a smaller file.

## Allocate bytes across the whole drawing

When a drawing is already full, let the investigator propose geometry and
a rule for what to remove. Supply development diagnostics and a chronological
list of earlier joint programs (initially `[]`). Keep the evaluation panel
out of both files.

```bash
xscientist research methods representation-propose --allocate --model "$MODEL" \
  --brief "Recover fine boundaries by replacing low-value paths" \
  --failures failures.json --prior programs.json --json > design.json
# Record design_hash separately before measuring alternatives.
xscientist research methods vector-allocate --design design.json \
  --design-hash "$DESIGN_HASH" --groups groups.json --budget 48000 --json
```

In Python, `invent_vector_design` in `xscientist.research_vector_design`
uses the same arguments as `invent_representation`. Append the returned
`program` to the history. Both the tiling and the utility formula must change.
The bounded expression scores a whole path variant. The solver handles
its cost. The model also sets the usable fraction of the drawing budget
between 0.05 and 1.

The host generates candidates with `execute_representation` on the design's
`geometry`. Measure old paths as well as new detail. For example, compare
error before and after omitting a path while retaining later paints.
Reserve background, metadata and editing overhead first. Pass the remaining
bytes and an ordered array of groups to `execute_allocation` in
`xscientist.research_vector_allocation`, with the design's `allocation`
and the independently saved `expected_allocation_hash`.

With a solid background and source-over paints, the host can compute
these groups directly from rasterized coverage. Supply the RGB8 source
and complete draft. For each color path, pass its serialized byte cost,
RGB bytes, sorted unique flat pixel indices and corresponding nonzero
opacity values as shown below. The two arrays are one-dimensional.

```python
import numpy as np
from xscientist.research_vector_measurement import measure_vector_paths

def footprint(alpha8, rgb, cost):
    indices = np.flatnonzero(alpha8)
    return dict(bytes=cost, rgb=list(map(int, rgb)), indices=indices,
                opacity=alpha8.ravel()[indices] / 255.0)

groups = measure_vector_paths(
    source=photo_rgb, draft=draft_rgb, background=[245, 245, 245],
    paths=existing_in_paint_order, details=proposed_overlays,
)
```

The output has one group per existing path followed by one per new detail.
Each deletion accounts for occlusion by later paths. Each addition is
measured independently on the draft. Two individually expendable paints
can jointly hide a large error. Always rerender after dropping paths.
The limit is 8,192 groups and 4,194,304 nonzero samples in total.

Each group contains 1–32 mutually exclusive variants. Each variant records
`bytes` (positive integer), `gain` (estimated RGB squared error saved over
omission), `area` in pixels, and eight values in [0, 1]. Use `error` for
local RGB RMSE divided by 255, `edge` and `focus` for boundary and attention
strengths, `x` and `y` for position, `hidden` for occlusion, `detail` for
new residual detail and `fidelity` for shape agreement.

Each `selected` index is zero-based within its group. A value of -1 drops
that group. Pin the actual path data and paint order alongside the table.
Overlapping paths can interact, and the solver can use an approximation.
Render and score the assembled SVG again, including the final byte count
and independent checks of object retention.

## Invent a hierarchy of residual shapes

Run `representation-propose --hierarchy` with the model, brief, development
failures and chronological prior arguments above. The investigator proposes
a tiling and a whole-path utility together. At least two different cell
sizes are required. For example, a 24 × 16 cell can divide into two
12 × 16 cells and then four 6 × 8 cells per child. The offsets must agree
modulo the finer cell dimensions. Several motifs can compete at one scale.

The Python entry points are in `xscientist.research_vector_hierarchy`.
Pass the same arguments used by `invent_vector_design` to
`invent_vector_hierarchy`. Save its `design_hash` independently. A flat
design has a different identity even for identical polygons.

```python
from xscientist.research_vector_hierarchy import execute_vector_hierarchy

fit = execute_vector_hierarchy(
    proposal, expected_design_hash=design_pin,
    source=photo_rgb, draft=draft_rgb, interest=source_attention,
    byte_budget=12500,
)
```

The search compares one parent paint, a collection of descendants and
omission. It searches for a shared byte price, then fills remaining space
with disjoint alternatives. This is an approximate allocation. Use
`fit["levels"]` and each selection's level, x and y to locate its cell.
The standalone SVG path fragments in `fit["paths"]` follow selection order.
Reserve six-digit IDs starting at r900000. Measure each proposed paint and
the existing paths before running `vector-allocate` with the same design.
Save the hierarchy separately when the final serializer flattens paths.
Always verify the assembled rendering and its labels.

## Enforce the budget after repair

A repair can fit the scratch budget and still expand its final file.
Use `lock_delivery_budget` and `select_delivery` from
`xscientist.research_delivery_budget`. Render the fully labeled, serialized
baseline and draft and any accepted repair. Bind each SVG to its rendered
image hash and measure SSIM against the same source. For the draft and
accepted repair, supply the full visual consensus report from the same
priced protocol. The host must verify the source files and measurements.

```bash
xscientist research methods delivery-select --evidence delivery.json \
  --policy-hash "$POLICY_HASH" --protocol-hash "$PROTOCOL_HASH" --json
```

The JSON fields are `policy`, `protocol`, `baseline`, `draft` and optionally
`micro` and `repair`. Each alternative contains `svg`, `image_hash` and
`ssim`. Add `gate` for the draft and repair. Pass the original micro-repair
report whenever repair was attempted. A rejected attempt has no repair
entry. The repair cap is the lesser of the absolute cap and the larger
of the baseline and draft sizes plus the allowed growth (zero by default).
Consensus vetoes and lost labels disqualify candidates before ranking by
priced PSNR change plus the weighted SSIM change. Inspect `choices` for
the full byte counts and vetoes. Record actual compute separately.
