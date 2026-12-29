<p align="center">
  <img src="https://raw.githubusercontent.com/smileformylove/XScientist/v0.1.7/docs/xscientist-evidence-mark.png" width="220" alt="XScientist evidence-path mark">
</p>

<h1 align="center">XScientist</h1>

<p align="center"><strong>Design experiments, inspect the evidence and test whether past work helps on new tasks.</strong></p>

<p align="center">
  XScientist is a local-first research system. Start with a question, compare
  competing hypotheses and keep the evidence, failed attempts and decisions
  in a versioned history that another researcher or agent can replay.
</p>

<p align="center">
  <a href="https://pypi.org/project/xscientist/"><img src="https://img.shields.io/pypi/v/xscientist.svg" alt="PyPI version"></a>
  <a href="https://pypi.org/project/xscientist/"><img src="https://img.shields.io/pypi/pyversions/xscientist.svg" alt="Python versions"></a>
  <a href="https://github.com/smileformylove/XScientist/actions/workflows/smoke.yml"><img src="https://github.com/smileformylove/XScientist/actions/workflows/smoke.yml/badge.svg?branch=main" alt="Smoke checks"></a>
  <a href="https://github.com/smileformylove/XScientist/blob/main/THIRD_PARTY_NOTICES.md"><img src="https://img.shields.io/badge/License-Apache--2.0%20AND%20MIT-blue.svg" alt="Apache-2.0 AND MIT distribution license"></a>
  <a href="https://arxiv.org/abs/2607.12301"><img src="https://img.shields.io/badge/arXiv-2607.12301-b31b1b.svg" alt="arXiv paper"></a>
</p>

<p align="center">
  <a href="#start-in-three-commands">Quick start</a> ·
  <a href="#release-017">What’s new</a> ·
  <a href="#ara-reuse">ARA reuse</a> ·
  <a href="#agent-contracts">Agent protocols</a> ·
  <a href="#video-evidence">Web and video</a> ·
  <a href="#reuse-a-reviewed-procedure">Skill reuse</a> ·
  <a href="#run-an-autonomous-study">Autonomous study</a> ·
  <a href="#inspect-and-reproduce">Audit</a> ·
  <a href="#installation">Install</a> ·
  <a href="https://github.com/smileformylove/XScientist/tree/v0.1.7/docs">Docs</a> ·
  <a href="https://zhuanlan.zhihu.com/p/2027818800238666075">Build notes (中文)</a> ·
  <a href="https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/README.zh.md">中文</a>
</p>

## Start in three commands

Published `0.1.7` requires Python 3.10+ and Git. You can record a research
question locally without a model, API key, Docker or paid service.

```bash
python -m pip install "xscientist==0.1.7"
xscientist explore ./my-study
xscientist status ./my-study
```

`explore` asks plain-language questions and saves only what you provide.
`status` shows the next action. To upgrade an existing environment and
verify that the active command reports `0.1.7`, run

```bash
python -m pip install --upgrade "xscientist==0.1.7"
xscientist --version
```

<a id="release-017"></a>

## What’s new in 0.1.7

| Research question | How to investigate it |
| --- | --- |
| Which assets helped on new tasks? | [Freeze ARA decisions](#ara-reuse) and measure missed gains and harmful transfers after repair and fallback. |
| Why did the coordinator choose this step? | [Inspect role contracts](#agent-contracts), scoped handoffs, cited evidence and repair attempts. |
| Can another agent reuse a procedure? | [Distill a skill](#reuse-a-reviewed-procedure), compare revisions on independent cases and track outcomes by version. |
| Did a visual edit preserve the target? | [Render the edited SVG](#visual-verification), check the object mask and account for all delivered bytes. |
| When did an event occur? | [Search indexed video](#video-evidence) across sources and replay the cited frames. |

These features ship in the [0.1.7 package on PyPI](https://pypi.org/project/xscientist/0.1.7/).
Some workflows need optional dependencies, external tools
or model weights. See [Installation](#installation) for the Development main
checkout and contributor setup.

> **Research status.** XScientist is alpha software. Autonomous runs may
> incur model charges. Generated code requires the configured isolated
> executor. Scientific claims require evidence and independent review.

## Choose the shortest path

| Your starting point | Run first | Provider or cost | Immediate result |
| --- | --- | --- | --- |
| An idea, but no model or API key | `xscientist explore ./my-study` | None | A local, versioned, falsifiable research start |
| You want to see the system before using your idea | `xscientist demo ./first-study --autopilot --open` | None; `$0.00` | A complete but deliberately contested evidence history |
| You have a local Ollama model | `xscientist provider list` | Local compute; no hosted key | Detected models and the next setup command |
| You have a hosted-model key | `xscientist start ./my-study --prepare-only` | No model call | Readiness checks before an autonomous run |
| You want publication-oriented checks | `xscientist start ./my-study --autopilot publication --max-cost-usd 10` | May incur provider cost | A publication-oriented workflow, not a paper or acceptance promise |

If you are unsure, start with `explore`. It records what you know and leaves
unknown fields honestly incomplete.

Publication autopilot organizes research, writeup, and review gates. It does
not promise manuscript completion, scientific verification, venue submission,
or acceptance.

To configure a provider without starting a study, run
`xscientist setup ./my-study`. This single guided command creates the workspace,
asks only for missing provider/model/credential choices, and prints ordered
readiness repairs. It diagnoses prerequisites; it does not claim that a study
has passed the scientific quality gates.

## Start with your own idea — no API key

The `explore` command above needs no API key, model, Docker, or network call.

The guided flow uses ordinary questions instead of provider or protocol terms:

- What idea do you want to investigate?
- What observable change do you expect?
- What result would make you change your mind?
- What fair comparison or test could you run first?

Once one falsifiable hypothesis exists and no plan has been locked, the guided
next action is deliberately rival-first: record a falsifiable competitor, then
lock the competing hypotheses into a portfolio before choosing the study mode.
The lower-level APIs remain available, but the beginner guide no longer makes
“plan the favored idea” its primary recommendation.

You may stop after the first answer and run the same command later. XScientist
versions the exact state as `idea saved`, `falsifiable`, or `planned`; it never
fills a blank with invented science. This path uses no provider, makes no model
call, executes no generated code, and creates no evidence or conclusion.

For a scripted start, the same path is explicit:

```bash
xscientist explore ./my-study \
  --idea "Does daily walking improve sleep quality?" \
  --expect "Daily walking improves a preregistered sleep score." \
  --disprove "The score is unchanged or worse." \
  --test "Compare walking and usual-activity periods." \
  --non-interactive
```

The workspace is understandable without reading internal logs:

- `question.md` is the human-readable research framing;
- `research.yaml` records local policy and workspace identity;
- `.xscientist/objects/` and `checkpoints/` preserve typed decisions and history;
- the local Git repository has no remote and never pushes itself.

Initializing inside an existing project is non-destructive. Existing
`.gitignore` rules keep their text and order; if the complete safety policy is
not already present, one canonical ordered XScientist block is appended. A
different pre-existing `question.md` or
`.xscientist/README.md`, any staged Git work, or tracked dirt in managed files
causes initialization to stop. In an existing Git repository, the first
checkpoint contains only the XScientist-managed paths, leaving unrelated dirty
project files uncommitted.

`init`, `setup`, and `start` publish checkpoints only after their privacy,
provider, and diagnostic checks complete without an execution error. A
structured “runtime not ready” result may be retained as an explicit blocked
preparation state so the user does not need to re-enter valid choices. If an
exception or write fails, rollback removes
only unchanged files created by that invocation; concurrent scientific files,
Git configuration, refs, index intent, and history are preserved and an
incomplete rollback is reported instead of silently deleting them. Unsafe Git
control paths, special managed files, and credential-shaped model metadata are
rejected before persistence, and structured errors pass through the same
redaction boundary as successful JSON.

Use `status` and `history` to inspect these records; new users should not need
to edit the internal object store directly.

To see what a complete but contested evidence history looks like, run the
bundled `$0.00` example:

```bash
xscientist demo ./first-study --autopilot --open
xscientist status ./first-study
```

The demo intentionally ends with “more evidence needed”: held-out evidence
challenges an over-broad claim. Preserving that conflict is a successful
scientific outcome, not a software failure.

Use `xscientist status ./first-study --verbose` only when you need branch,
pipeline, token, or background-run details. Use `--json` for automation.

The default view stays compact while answering the questions needed to keep a
study moving: how many experiments ran or failed, whether the paper is a draft,
blocked, under revision, or ready for submission review, how many figures and
review issues remain, and how much of that material is bound to a checkpoint.
Small experiment, manuscript, review, and repair contracts are Git-reviewable
by default. PDFs, result tables, and other binary outputs stay out of Git; when
one is unbound, `status` puts the exact CAS binding command first in `Next`.

Portable JSON never embeds the inspected host path. Each suggested
`primary_action` or `next_steps[]` row includes an `action` contract with an
`argv_template`, exact `rso-...` object IDs when those objects already exist,
and explicit `workspace_binding`, `cwd_binding`, and `input_binding` metadata.
Bind `{workspace}` to the workspace supplied to the invocation. If human
placeholders remain, `input_binding.required=true` and
`executable_after_binding=false`; automation must not execute that template
until those values have been supplied by a person.

<a id="video-evidence"></a>

## Search the web and use video evidence

XScientist can search the public web and video indexes as a bounded discovery
step, then turn selected sources and local media into auditable research inputs.
Search results are leads until you select one and bind a source or video asset;
they are never treated as evidence merely because a provider returned them.

```bash
xscientist research web search "video evidence for intervention X" \
  --vertical video --provider auto --limit 20 --repo ./my-study

xscientist research video add ./input.mp4 \
  --repo ./my-study --title "Run A" --json
xscientist research video observe --repo ./my-study \
  --asset rso-SOURCE_ID --start 1.0 --end 3.0 \
  --result "Object motion changes after the intervention" --max-frames 4 --json
xscientist research video context --repo ./my-study \
  --evidence rso-EVIDENCE_ID --max-frames 4 --budget-tokens 2000 --json
```

Discovery receipts preserve canonical URLs, hashes, provider rank, pagination,
media hints, and failures without storing raw web bodies or credentials. The
`auto` route can use YouTube, Brave, SearXNG, or Semantic Scholar according to
the selected vertical and configured environment variables. Local video assets
are content-addressed in the Research VCS CAS; source indexes record duration,
dimensions, stream identity, audio presence, and probe version, while
observations retain decoded frame timestamps and hashes. Original media and
extracted frames stay in CAS and are not committed into source Git.

For transcript, OCR, caption, and shot retrieval, add a content-bound timed-text
index and query it without a model call:

```bash
xscientist research video index-text segments.json --repo ./my-study \
  --asset rso-SOURCE_ID --kind transcript \
  --producer whisper --producer-version YOUR_VERSION --json
xscientist research video search "reaches marker" --repo ./my-study \
  --asset rso-SOURCE_ID --start 0 --end 10 --json
```

Use the [multimodal video index](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/VIDEO_EVIDENCE.md#search-a-multimodal-video-index)
to find saved frames by color and brightness changes, aligned text and cited
findings. The Python API can also rank frames with precomputed embeddings.
You can [extract local frame vectors and search across videos](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/VIDEO_EVIDENCE.md#search-across-videos-by-example)
using an example image, a saved frame or a text query.

Import and frame extraction require FFmpeg/ffprobe. Listing, indexing, search,
planning, and existing-evidence retrieval do not. VLM inspection is bounded by
explicit frame and token budgets; its response remains an unverified
observation until the normal evidence and review gates pass. See
[Auditable Web Search](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/WEB_SEARCH.md) and
[Video Assets and Evidence](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/VIDEO_EVIDENCE.md) for provider configuration,
privacy boundaries, temporal sampling, and the Harness2-informed improvement
roadmap.

### Search across videos and verify events

For sampled videos, [index frames with local CLIP](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/VIDEO_EVIDENCE.md#search-sampled-frames-with-local-clip)
and [find ordered events across assets](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/VIDEO_EVIDENCE.md#find-events-in-sampled-video)
using `research video search-events`. Each match retains its source, region
and sample timestamps. For [aligned frame matching](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/VIDEO_EVIDENCE.md#locate-an-aligned-frame-across-videos),
`search-deep --hybrid` combines CLIP similarity with color and local structure.
Ordered deep event search now requires a 0.05 cosine lead by default.
Use `--min-margin 0` to reproduce the previous behavior.
[Refresh a deep index](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/VIDEO_EVIDENCE.md#refresh-a-deep-index-by-content)
with `--previous-index` and its trusted hash to encode only new images.
Try [`search-events --temporal`](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/VIDEO_EVIDENCE.md#recover-weak-steps-with-temporal-scoring)
to score adjacent steps together and inspect local peaks.
For a more selective search, [`--high-precision`](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/VIDEO_EVIDENCE.md#check-each-step-independently)
checks each step separately. Inspect recall on continuous camera movement.
For brief transitions, [`video observe --motion`](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/VIDEO_EVIDENCE.md#sample-motion-under-a-frame-budget)
uses an extra grayscale pass to adjust a limited number of sample times.
Try [`search-events --continuous`](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/VIDEO_EVIDENCE.md#detect-sustained-phase-changes)
to find sustained changes in relative prompt scores. Review the two cited
frames around each switch. Both options are experimental and opt-in.
For a single change in a bounded window, [`video search-actions`](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/VIDEO_ACTIONS.md)
can use ordered X-CLIP windows, a blind visual review, or both. Check motion
against a tracked target and calibrate using reverse and incomplete actions
from separate sources before relying on the result.

### Replay research actions and handoffs

See [Research Action Ledger](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/RESEARCH_ACTIONS.md) for the full receipt
contract and recovery rules.

Research-agent actions are also durable and resumable. The append-only
`xscientist.research-action.v1` ledger gives each search, inspection, or
experiment action a stable ID, input/output hashes, budget accounting, and
explicit `consumes`/`produces` links to video assets and evidence. Repeating an
action with the same input is idempotent; interrupted work can be recovered
without rewriting its prior receipt. Use the Python API or:

```bash
xscientist research action begin video-search-01 video.search \
  --input-hash sha256:... --consume rso-SOURCE_ID --budget 60 --repo ./my-study
xscientist research action finish video-search-01 --status completed \
  --output-hash sha256:... --produce rso-EVIDENCE_ID --repo ./my-study
```

For a run that spans several actions, inspections, or follow-up experiments,
the privacy-safe `research_run` index records one ordered lifecycle envelope.
Its steps (`plan`, `delegate`, `execute`, `inspect`, `repair`, `judge`, and
`stop`) link existing action receipts and prior evidence as context-only
inputs. It represents private inputs with hashes and object IDs, surfaces
`waiting`/`blocked` steps that need a person, and rejects skipped or
conflicting sequences:

```bash
xscientist research run step video-followup-01 inspect-01 \
  --type inspect --status waiting --input-hash sha256:... \
  --context-ref rso-EVIDENCE_ID --requires-human \
  --goal-path collect-evidence/sample-frames \
  --next-action video.inspect --repo ./my-study
xscientist research run show video-followup-01 --repo ./my-study --json
xscientist research run show video-followup-01 --repo ./my-study --goals
```

This is the coordination layer for existing action, video, evidence, and
experiment protocols; it does not bypass experiment admission or evidence
verification. See [Research run index](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/RESEARCH_RUNS.md).

<a id="agent-contracts"></a>

## Agent handoffs and review protocols

With `research workflow run --autonomous`, the coordinator chooses the
next step from the remaining budget, specialist findings and evidence gaps.
A measured comparison can go directly to a judge. Conflicting claims can
trigger another inspection or a pause for independent review.

The evidence-review workflow gives each role a versioned input schema, output
schema, system prompt, and asset context. Specialists can suggest a handoff
with `next_role`, `reason`, and `missing_inputs`. The coordinator can cite
prior step IDs in `basis_step_refs`. The harness validates the citations and
records the exact `handoff_step_refs` seen by each invocation.

`available_targets` lists delegation targets
and `available_step_refs` lists valid prior steps. Use
[`workflow run --auto-repair`](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/RESEARCH_RUNS.md#run-a-coordinator-led-asset-review)
to allow one additional call to correct a recoverable protocol error.
The coordinator shares that allowance with the optional structured Judge.
Both attempts remain in the ledger. Use [`--compare-accuracy`](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/RESEARCH_RUNS.md#validate-an-accuracy-comparison)
to require evidence-bound values, signed percentage points and direction.
Add `--require-paired-test` to verify a recorded exact paired McNemar test.
In this mode the host binds specialist assignments to the original question.
The Judge reads the recorded evidence independently. With `--auto-repair`,
the host can move misplaced comparison fields without changing their values.
Use `--structured-output` with Ollama or a schema-capable OpenAI Chat or
`openai_compat` model. The host still validates each result. Measured
reviews carry the original `task_scope` through delegation and repair.
Inspect [`scope_check` and unresolved conflicts](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/RESEARCH_RUNS.md#disagreements-in-a-measured-review)
to see which assertions were withheld pending an independent judgment.

```bash
xscientist research workflow contracts --role inspector
xscientist research run show review-01 --goals --json
```

[Role protocols and field definitions](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/RESEARCH_RUNS.md#inspect-the-role-to-role-handoff)

## Record a structured research history

After you run the comparison proposed by `explore`, one guided command records
what ran, its terminal status, the observed result, and any result file or
reproduction command you choose to provide:

```bash
xscientist record ./my-study
xscientist status ./my-study
```

The result becomes typed evidence in the same immutable Research Git history.
If required scientific context is missing or the study is confirmatory,
`record` stops and points to the stricter protocol command instead of guessing.

XScientist is a local-first research system and an open scientific protocol. It
can explore competing explanations, choose informative experiments, execute
them through a configured executor boundary, criticize its own results, and
preserve the whole path as typed, machine-readable research objects. A
completed run is never presented as a verified scientific claim unless its
evidence and review gates actually pass.

The architectural prerequisite for this Git-like workflow is a **structured
research trajectory**. Observable steps—question framing, hypotheses,
decisions, tool calls, experiment attempts, evidence, objections, failures,
recoveries and gates—are externalized as typed objects with content hashes,
relations, producers and state transitions. Research VCS can therefore commit,
diff, branch, merge, blame and revert scientific meaning instead of versioning
an opaque chat transcript. Hidden chain-of-thought is neither required nor
stored; the auditable substrate is the explicit decision and evidence trail.
This trajectory is the ordered projection of the Research Git/Research VCS
object-and-checkpoint model, not a second free-form log. In publication-oriented
work, it is also a hard gate: every confirmatory or reproduction registry row
must bind one typed attempt and its origin checkpoint, and every unsuccessful
attempt must remain visible with one immutable disposition.

Transition advice is preview-only until it is adopted. Add `--record` to turn
the selected policy, rejected actions, and exact bounded evidence context into
a typed decision plus checkpoint; after a confirmatory freeze, the generic
path closes and only protocol-specific binding/disposition decisions are
accepted:

```bash
xscientist research decide hypothesis --name rival-mechanism --record --repo ./my-study
xscientist research trajectory --repo ./my-study
```

`research trajectory` returns a bounded, payload-free projection of typed
object identities, relations, actors, checkpoint hashes and checkpoint-parent
edges. Its projection hash is for inspection and exchange; publication still
requires the stricter live trajectory attestation and external authority
receipt.

The checkpoint-parent DAG—not `created_at`—is the authoritative history.
Trajectory views always place parents before children; a deterministic sibling
tie-break is display order only. Branch-local `@latest:<kind>` follows
first-parent introduction order and fails closed when one checkpoint introduces
multiple latest objects of that kind. Use an explicit object ID in that case.

## Run an autonomous study

Offline guidance can structure user-supplied reasoning, but it cannot honestly
invent domain knowledge, data, or findings. For AI-assisted exploration, add a
model only after the research question is safely recorded. The same workspace
can be upgraded without replacing its history.

First discover usable models. This works before a workspace exists and detects
a running local Ollama service before suggesting hosted services.

```bash
xscientist provider list
```

### Local model

[Install Ollama](https://ollama.com/download), download a local model, and make
sure its local service is running. The desktop app starts the service; a
headless setup can use `ollama serve`. No hosted API key is needed. The current
[official CLI reference](https://docs.ollama.com/cli) uses `ollama pull` to
download and `ollama ls` to list local models:

```bash
ollama pull gemma3
ollama ls

python -m pip install "xscientist[research,openai-compatible]==0.1.7"
xscientist provider list
xscientist start ./my-study --prepare-only
xscientist start ./my-study
```

The interactive flow asks only for missing choices: question, provider/model,
evidence source, local research identity, and optional budget. If one usable
provider is detected, it is selected automatically. For an `explore` workspace,
the saved question is reused and existing research files are preserved. A local
model removes hosted API cost, but it still uses your machine's compute and
does not remove Docker isolation requirements for generated experiment code.

### Hosted model

Install the research runtime plus one provider client:

```bash
python -m pip install "xscientist[research,openai]==0.1.7"
export OPENAI_API_KEY="..."
xscientist start ./hosted-study --prepare-only
xscientist start ./hosted-study --max-cost-usd 10
```

Available client extras are `openai`, `anthropic`, `zhipu`, `bedrock`,
`vertex`, and `openai-compatible`. The last covers local Ollama and compatible
services such as DeepSeek, Gemini, OpenRouter, and custom endpoints.

For any OpenAI-compatible service, configure the endpoint explicitly. `custom`
is a friendly alias for the generic `openai_compat` provider. In this
non-interactive example the key remains only in the current process environment;
the command never copies an exported secret into workspace files. The endpoint
is stored in the workspace's permission-restricted, Git-ignored `.env` file:

```bash
python -m pip install "xscientist[research,openai-compatible]==0.1.7"
export OPENAI_COMPAT_API_KEY="..."
xscientist init ./compatible-study \
  --provider custom \
  --model gpt-5.6-luna
xscientist provider add custom \
  --workspace ./compatible-study \
  --model gpt-5.6-luna \
  --base-url "https://your-compatible-service.example/v1" \
  --non-interactive
xscientist provider test custom \
  --workspace ./compatible-study \
  --json
```

To persist a key in that protected `.env` file, do not export it and omit
`--non-interactive`; XScientist requests it through a hidden prompt. A process
environment value always takes precedence and is intentionally not duplicated.

Before making a live request, inspect exactly where each setting will come from:

```bash
xscientist provider explain custom \
  --workspace ./compatible-study \
  --json
```

This read-only command changes no file and makes no network request. It reports
only field names and sources (`process_environment`, `workspace_env_file`,
`provider_default`, or `missing`), plus hashed endpoint provenance; it never
returns a key or endpoint value. Its live-test command is explicitly marked as
optional and potentially billable.

`provider test` makes one explicit minimal request and compares the model sent
to the model reported by the endpoint. For `custom` routes it forces and
validates one schema-constrained function call, because a text-only response
does not qualify a research executor. A mismatch (for example a gateway
silently selecting a smaller model) is reported as unverified; prompt,
response, and tool-argument content are never stored by the test.

### Optional executor example: GLM-5.3

GLM-5.3 is not part of XScientist's identity or scientific-judgment boundary.
It is one replaceable OpenAI-compatible execution route: after the task is
locked, use it for implementation steps, coding, bounded tool work, execution
outputs/logs, and manuscript drafts. It is never the default route for ideation,
final-figure or source selection, candidate ranking, quality judgment, or paper
review. GLM
may draft prose around already selected citations, but it is not the authority
for whether a source supports a claim. Host-owned research policy and
deterministic gates retain scientific authority; only the separately signed
external verifier can authorize publication.

To use GLM-5.3 through a custom OpenAI-compatible route, keep credentials in the
process environment or protected `.env`, keep the endpoint in protected
provider configuration, and select the route-qualified model:

```bash
xscientist init ./glm53-study \
  --provider custom \
  --model glm-5.3
xscientist provider add custom \
  --workspace ./glm53-study \
  --model glm-5.3 \
  --base-url "https://your-compatible-service.example/v1" \
  --non-interactive
xscientist provider test custom \
  --workspace ./glm53-study \
  --json
# Configure a non-GLM judgment route in its own provider environment.
export OPENAI_API_KEY="..."
xscientist start ./glm53-study \
  --judgment-model openai/gpt-4.1 \
  --prepare-only
xscientist start ./glm53-study \
  --judgment-model openai/gpt-4.1 \
  --max-cost-usd 10
```

`--judgment-model` is required when the execution model resolves to GLM-5.3.
It handles ideation, final-figure and source selection, candidate ranking,
internal scientific quality decisions, and paper review. It is authoritative for
those internal research decisions and conformance checks, but it is not the
independent signed publication verifier. In `start`, autonomous, and publication flows, generated plotting code
is executed by the configured isolated Docker executor rather than the host
Python process. Atomic plot publication currently requires POSIX `fcntl`; on an
unsupported platform XScientist fails before generated plotting code is run or
published, with no unlocked fallback. To store that route's key in
the protected workspace instead of exporting it, add it without changing the
active GLM executor:

```bash
xscientist provider add openai \
  --workspace ./glm53-study \
  --model gpt-4.1 \
  --no-activate --no-update-bfts
```

If the judgment route is omitted, or also resolves to GLM-5.3, `start` fails
closed with a copyable recovery command before beginning the research run.
Other execution models retain the convenient single-model default unless the
user explicitly supplies `--judgment-model`.

The packaged `glm53` BFTS preset is also available to the Python SDK and
low-level `--bfts-config glm53` workflows. It assigns
`openai_compat/glm-5.3` to locked-task implementation/code and
non-authoritative final-report drafting. Scientific feedback, plot
interpretation, stage summary, node selection, citation/source judgment, and
conformance review stay on the distinct judgment route. The preset does not run
the full-project ideation/ranking/quality/review roles, and
it does not give GLM authority to promote its own result: host-side
deterministic evaluation, held-out confirmation seeds, checkpoint replay, and
scientific gates decide progression. The preset
contains no endpoint, key, headers, or private transport data and applies a
500,000-token / 6-hour ceiling; configure custom pricing separately if a cost
limit is required. A `null` role limit selects XScientist's bounded runtime
default (currently 8,192 output tokens); it does not delegate an unbounded
choice to the provider.

For this route, the endpoint must report the exact model identity `glm-5.3`.
A successful function-call probe does not prove image-input support. If the
endpoint cannot accept images, VLM chart review fails closed instead of
silently switching models.

For scripts and CI, make every consequential choice explicit:

```bash
xscientist start ./ood-study \
  --question "Why does retrieval-guided reflection fail out of distribution?" \
  --provider openai \
  --model openai/gpt-4.1 \
  --user YOUR_NAME \
  --autopilot discovery \
  --data-dir ./data \
  --max-cost-usd 10 \
  --non-interactive
```

Use `--allow-synthetic-data` instead of `--data-dir` only for an explicitly
exploratory study. Input data is content-hashed and mounted read-only. Unknown
model pricing fails closed when a cost limit is active.

### Isolation and readiness

Generated experiment code never runs silently in the host Python process. A
model-backed experiment needs Docker and a version-matched executor:

```bash
xscientist executor prepare --workspace ./ood-study
xscientist provider check --workspace ./ood-study --max-cost-usd 10
xscientist doctor --workspace ./ood-study --deep
```

The commands distinguish missing clients, credentials, local models, Docker
CLI, Docker daemon, and executor-image mismatches. They print ordered repair
commands without making a paid provider request. If you explicitly want one
minimal remote verification, opt in separately:

```bash
xscientist provider check --workspace ./ood-study --live --timeout 30 --json
```

`--live` may incur provider cost and reports transport/model identity only;
response content is never recorded. The default check remains configuration
only.

### Long-running studies

```bash
xscientist start ./ood-study \
  --question "Where does the mechanism break?" \
  --allow-synthetic-data --max-cost-usd 10 --detach

xscientist runs list --workspace ./ood-study
xscientist runs watch RUN_ID --workspace ./ood-study
xscientist runs logs RUN_ID --workspace ./ood-study --tail 100
xscientist runs cancel RUN_ID --workspace ./ood-study
xscientist runs resume RUN_ID --workspace ./ood-study
```

`xscientist status ./ood-study` shows a failed or active background run before
lower-priority scientific follow-ups. A failed state returns a non-zero exit
code while preserving a complete JSON report for automation.

## What remains autonomous

The simple entry point does not reduce the research loop. Depending on the
selected profile, XScientist can:

1. propose rival and null hypotheses instead of defending the first idea;
2. lock predictions and rank experiments by expected information value;
3. execute bounded experiments and retain failed or negative attempts;
4. scan anomalies, contradictions, evidence quality, and transfer boundaries;
5. run independent review roles, repair bounded defects, and stop at hard gates;
6. package the paper, evidence DAG, provenance, and exact continuation context.

Autonomy does not bypass scientific authority. XScientist does not silently
invent missing user answers, label synthetic data as empirical, run generated
code on the host, promote an unreviewed claim, publish research, or push a
workspace remote.

Profiles expose one meaningful trade-off:

| Profile | Use it for | Emphasis |
| --- | --- | --- |
| `balanced` | A first end-to-end study | Bounded search and standard review |
| `discovery` | Mechanism and boundary finding | Rival hypotheses, refutation, branch diversity |
| `publication` | A manuscript candidate | Independent reviews and stricter hold gates |

Deep strategy commands remain available under `xscientist research`, but new
users do not need to learn them before the first result. See the
[deep-research protocol](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/DEEP_RESEARCH_PROTOCOL.md)
and [method-discovery protocol](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/METHOD_DISCOVERY_PROTOCOL.md).

<a id="ara-reuse"></a>

## Test ARA reuse on independent tasks

An [Agent-Native Research Artifact (ARA)](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/ARA_STORAGE_LIFECYCLE.md)
preserves the evidence and provenance behind a research decision. To test
whether an asset helps, compare the **final delivered result** with the
baseline on the same source, charging for attempted work and fallback.

1. [Define the objective](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/RESEARCH_TRIALS.md#measure-net-benefit-after-delivery)
   and record paired outcomes for every method on each development source.
   Keep these raw outcomes in `examples.json`. Save the full committed
   `reuse-lock --explain` snapshot and its protocol hash separately.
2. Derive `tasks.json` from unseen inputs alone. Freeze the choices and save
   the returned `plan_hash` independently before collecting any test outcomes.
3. Measure every method under the same budget. Add `outcomes` to each task
   in the original order and audit the frozen decisions.

```bash
xscientist research methods increment-lock --semantic-risk \
  --objective objective.json --snapshot snapshot.json --protocol-hash "$PROTOCOL_HASH" \
  --examples examples.json --tasks tasks.json --json > routes.json

# After independent measurement, use the plan hash saved at step 2.
xscientist research methods increment-audit --semantic-risk \
  --objective objective.json --plan routes.json --plan-hash "$PLAN_HASH" \
  --holdouts holdouts.json --json
```

The [semantic risk policy](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/RESEARCH_TRIALS.md#calibrate-semantic-risk-from-final-deliveries)
uses only the selected development evidence. Inspect `semantic_audit.vs_strict`
and `semantic_audit.vs_incremental` for recovered wins, newly introduced harm
and mean net gain. A lower rejection count alone cannot establish improvement.
Use `net-lock` and `net-audit` to [compare checkpoints](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/RESEARCH_TRIALS.md#forecast-the-joint-benefit-of-reuse)
on one independent panel. Reserve fresh sources after tuning on its results.

### Learn from replicated experiments

XScientist can [select and evaluate one research method](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/RESEARCH_TRIALS.md)
using active evidence from earlier sources. Compare a candidate with the same
baseline on two disjoint tests. Keep the choice, failures and gains in the ARA.
Use `research workflow run --autonomous` for evidence-based routing, and
keep sampled video observations separate from verified conclusions.

With [training profiles and transfer controls](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/RESEARCH_TRIALS.md#choose-an-experiment-from-training-features),
the coordinator can explore a challenger, repeat a comparison or retain the
baseline. Compare conditional retrieval with global memory and the fixed
baseline on the same unseen tasks. Lock choices before scoring.

Use [open experiment designs](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/RESEARCH_PROPOSALS.md) to generate a new
formula, bind its prediction to the parent method and test one factor after
repeated losses. [Measure contribution](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/RESEARCH_TRIALS.md#measure-each-assets-contribution)
by removing an asset and rerouting. For image reconstruction, [check required parts](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/RESEARCH_TRIALS.md#check-visual-fidelity-and-required-parts)
and local edits before accepting an improvement in PSNR.

The [development loop](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/RESEARCH_PROPOSALS.md#run-a-development-loop)
asks for a fresh hypothesis after a setback and runs paired trials and
ablations through a host evaluator. It reports progress against both the
fixed control and the best earlier design. Use
[`methods reuse-lock`](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/RESEARCH_TRIALS.md#reuse-committed-development-scores)
to freeze per-task choices from committed ARA evidence before measuring
new tasks. For photos, [check object retention](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/RESEARCH_TRIALS.md#check-object-retention-automatically)
with local detector weights. A missing or uncertain detection calls for review.

With [visual operation search](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/RESEARCH_PROPOSALS.md#compose-vector-operations-and-learn-from-visual-failures),
the coordinator can compose several outputs from host-defined operations and
revise the next experiment after a lost object match. Run
`methods reuse-lock --guard-negative-transfer` to check local choices against
pooled and fixed controls on development data before opening holdout scores.

Set `program_steps` to let the coordinator design a sequence in which each
stage can read the previous render. A host can use `run_local_repair` to
recover missing objects and check that pixels outside the repair stay intact.
For a catalog with mixed transfer results, `methods reuse-lock --risk-policy
--explain` estimates both potential gains and losses. Compare two frozen
policies with `methods reuse-audit` on the same unseen tasks.

[Continual search](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/RESEARCH_PROPOSALS.md#continue-invention-across-development-batches)
can add one new program after retesting the catalog on each fresh batch.
Reserve disjoint development sources for [adaptive risk calibration](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/RESEARCH_TRIALS.md#reuse-committed-development-scores)
with `methods reuse-lock --adaptive-risk --explain`. Inspect the learned weights
and their support before comparing frozen policies on unseen tasks.
For a visible source photo, try `run_micro_repair` inside a lost object's box,
then [fall back to a trusted render](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/RESEARCH_PROPOSALS.md#fall-back-to-a-trusted-render)
if quality or object retention fails. Report results before and after fallback.

<a id="visual-verification"></a>

### Verify image reconstruction and object edits

For an image-to-code study, budget the full SVG, including names and regions.
Keep reconstruction quality, semantic retention and edit coverage separate.
To propose a new representation, [invent a neighborhood operator](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/RESEARCH_PROPOSALS.md#invent-a-neighborhood-operator)
from development failures and [check the render with multiple detectors](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/RESEARCH_PROPOSALS.md#check-a-render-with-multiple-detectors).
[Named SVG views](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/RESEARCH_TRIALS.md#read-object-labels-from-svg-code)
make confirmed labels and regions readable from the file. Include their bytes
when [measuring net benefit](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/RESEARCH_TRIALS.md#measure-net-benefit-after-delivery).
[Audit checkpoints](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/RESEARCH_TRIALS.md#audit-learning-across-checkpoints)
against the same control with identical repair and fallback budgets.
The agent can also [design polygon dictionaries](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/RESEARCH_PROPOSALS.md#invent-a-vector-representation)
from residual failures. Use [paired gain forecasts](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/RESEARCH_TRIALS.md#reconsider-rejected-assets)
to test whether revisiting rejected assets helps. For editable artwork,
[verify object edits](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/RESEARCH_TRIALS.md#verify-an-object-edit) by rendering
the changed SVG and measuring which pixels moved.

The investigator can also [design geometry and allocate bytes together](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/RESEARCH_PROPOSALS.md#allocate-bytes-across-the-whole-drawing).
Measure [independently editable layers](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/RESEARCH_TRIALS.md#edit-a-visible-instance)
against a separate mask. To test whether experience improves delivery,
[freeze counterfactual forecasts](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/RESEARCH_TRIALS.md#forecast-the-joint-benefit-of-reuse)
and replay every checkpoint on the same unseen photos.

The investigator can [nest residual shapes](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/RESEARCH_PROPOSALS.md#invent-a-hierarchy-of-residual-shapes)
and [check the final byte budget](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/RESEARCH_PROPOSALS.md#enforce-the-budget-after-repair).
[Moving an instance](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/RESEARCH_TRIALS.md#move-an-instance-and-estimate-its-background)
also exposes which parts of the background had to be estimated.

## Reuse a reviewed procedure

XScientist can derive an advisory `SKILL.md` from one reviewed run or
the steps shared across two to eight independent runs. Compare a baseline
and an isolated trial on historical and holdout tasks before selecting a
version. Preview a composition locally, then opt into role-specific retrieval
with `research workflow run ... --auto-skills measurement`. Three failures
in the last five distinct conclusive cases retire the version automatically.

```bash
xscientist research skill list --repo ./my-study
xscientist research skill retrieve --domain measurement --task "Check calibration samples" \
  --role inspector --repo ./my-study --json
xscientist research workflow contracts --auto-skills --role inspector
```

See [the skill lifecycle and command examples](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/RESEARCH_RUNS.md#distill-and-evaluate-a-reusable-skill)
for induction, evaluation, automatic or explicit reuse, recovery and rollback.
You can also [declare prerequisites and compare a composition with one member removed](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/RESEARCH_RUNS.md#declare-prerequisites-and-measure-a-members-contribution),
[derive candidate revisions from failed work](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/RESEARCH_RUNS.md#generate-a-candidate-from-a-failed-activation)
and [find saved video findings for replay](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/VIDEO_EVIDENCE.md#find-and-replay-saved-findings).
Use `research skill statistics` to [compare omissions across tasks](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/RESEARCH_RUNS.md#compare-contributions-across-tasks).
Preview [role-specific dependency suggestions](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/RESEARCH_RUNS.md#learn-prerequisites-from-paired-omissions)
with `research skill dependencies` before enabling `--learn-dependencies`.
[Reflect on scientific outcomes](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/RESEARCH_RUNS.md#reflect-on-scientific-outcomes)
with `research skill reflect` to distinguish valid negative results from
missing evidence and workflow failures.
[Evaluate longer-term scientific outcomes](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/RESEARCH_RUNS.md#evaluate-long-term-scientific-outcomes)
with `research skill outcomes --version "$VERSION"`. Add `--rank-by-outcomes`
to adjust retrieval using comparable experiment results, independent
replications and evidence quality. Use `--auto-revise-outcomes` to
[propose a targeted candidate](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/RESEARCH_RUNS.md#generate-a-candidate-from-research-outcomes)
when a new review contributes to a repeated concern. The selected version
stays in service until a candidate passes evaluation and explicit selection.

Use `research skill causal` to [randomize access to a Skill](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/RESEARCH_RUNS.md#measure-the-effect-of-skill-access-on-prediction-choices)
and measure the effect on a model's choices between frozen predictions.
The experiment sends numeric predictions and advisory text to the chosen
model. To [test scientific result review](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/RESEARCH_RUNS.md#measure-the-effect-of-a-skill-on-research-result-reviews),
use `--task metric-audit`. The model receives aggregate measurements
and drafts with controlled reporting errors. Compare correct reviews,
missed errors and false alarms. Replay either pinned receipt locally with
`skill causal-replay`. With [`--auto-revise-audit`](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/RESEARCH_RUNS.md#revise-a-skill-from-audit-errors-and-test-it-on-a-separate-study),
a completed metric audit can propose a child tailored to the observed
errors. Use `skill audit-holdout` to compare it with the selected parent on
another study. [`skill audit-rounds`](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/SKILL_AUDIT_ROUNDS.md) replays
multiple independent studies and reports per-study wins, ties, losses and
equal-weight averages. Selection still requires explicit approval.
Use [`skill audit-competition`](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/SKILL_AUDIT_ROUNDS.md) to rank sibling
revisions on matched trials across domains. After repeated attributable
worker failures, `skill auto-rollback --version "$CHILD"` previews recovery
of a previously selected, verified parent. Add `--apply` to record it.
To enable automatic recovery on a particular observation, use
`skill observe --version "$CHILD" --run "$RUN" --auto-rollback`.

## Offline evolution harness audit

An EvoTrainer-inspired, deterministic audit can compare a content-addressed
version lineage before any candidate reaches the promotion gate:

```text
xscientist evolution harness-audit --evidence evidence.json [--project-root ROOT] [--supersede] [--out report.json]
```

The report separates score, reward-signal, behavior, and version integrity.
High scores cannot compensate for behavioral regression, tied/low-information
reward groups, Git leakage, cost violations, or changed harness/evaluator
hashes. Failures and next-epoch challenges are retained; a healthy result is
only eligible for human review. Every lineage binds one frozen `epoch_id` and
canonical policy hash, and the validator deterministically replays the bounded
normalized evidence. With `--project-root`, every distinct audit is retained in
`knowledge/evolution_harness_history.jsonl`; same-epoch current replacement is
limited to exact evidence-version prefix extensions unless an operator passes
`--supersede`. The current epoch cannot modify its evaluator.
Skills remain quarantined until independent historical and holdout backtests
pass in one domain, and need two validated domains for cross-domain status.
`self_evolution` consumes the audit as advisory lessons,
`evolution_program` proposes bounded later-epoch intents, and
`evolution_gate` remains the sole promotion authority. See the
[runtime contract](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/EVOLUTION_RUNTIME.md).
This is not online RL or automatic training.

## FAR-inspired opportunity funnel

For literature-to-open-problem discovery, the [FAR-inspired opportunity
funnel](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/OPPORTUNITY_FUNNEL.md) records a complete, bounded path from
direction to candidate pool, attempt, independent judgment, importance grade,
and resource allocation. Every candidate—including `known`, `none`, failed,
and not-yet-attempted rows—remains auditable. Allocation is fail-closed until
the pool is complete and every candidate is explicitly `source_status=open`.
Declared probabilities and calibration status are retained as inputs; they are
not silently imputed or presented as a scientific success rate.

The CLI uses the same typed contract (all writes stay local unless you
explicitly push your Git remote):

Run the [Quick start](#start-with-your-own-idea--no-api-key) first if
`./first-study` does not exist yet; the commands below extend that workspace.

```bash
# Lock the direction, then provide a bounded JSON candidate set.
xscientist research opportunity direction mechanism-search-v1 \
  "Which mechanism explains the held-out anomaly?" \
  "Produce a falsifiable and reproducible result." \
  --repo ./first-study
xscientist research opportunity pool mechanism-search-v1 ./candidates.json \
  --repo ./first-study

# Record outcomes, independent gates, and a transparent allocation plan.
xscientist research opportunity attempt POOL_ID CANDIDATE_ID none \
  "No resolution in the recorded attempt." --repo ./first-study
xscientist research opportunity judge ATTEMPT_ID pass evaluator-independent \
  "Evidence supports a new result." --repo ./first-study
xscientist research opportunity grade JUDGMENT_ID substantial evaluator-grader \
  "Potentially important if independently reproduced." --repo ./first-study
xscientist research opportunity allocate POOL_ID --objective artifact_yield \
  --max-attempts 5 --repo ./first-study
xscientist research opportunity inspect POOL_ID --repo ./first-study --json
```

Use `--no-commit` for a batch and create one explicit checkpoint after review.
Stage overrides require both `--allow-stage-override` and a non-empty
`--override-reason`; the reason is hash-bound. Evidence object IDs create
auditable `derived_from` relations, while external URLs remain explicit but do
not count as complete local lineage. This is an XScientist process and
allocation integration inspired by [FAR](https://arxiv.org/abs/2608.16977),
not a reproduction of [FAR's repository](https://github.com/zeyu-zheng/FAR),
its corpus-wide importer, its solver, its three-judge rule, or its reported
pilot counts. It does not produce a human-performance score or claim global
novelty.

## Inspect and reproduce

Research Git versions scientific objects rather than asking users to infer
meaning from a folder of logs. Git is the current local storage adapter; no
GitHub account or remote is required, and XScientist never pushes research by
itself.

If you know GitHub, the mental model is deliberately familiar:

| GitHub | XScientist |
| --- | --- |
| Repository | One local research workspace |
| Structured activity graph | Typed, verifiable trajectory projected from immutable objects and checkpoint-parent edges |
| Commit and activity | Hash-checked checkpoint and `history list` |
| Files changed | Scientific `history diff`, including claim/object changes |
| Branch and pull request | Competing research line and semantic merge preview |
| Required checks | `trace → replay → verify` scientific gates |
| Revert and Actions artifacts | Append-only rollback, reproducible run, and bundle |

```bash
xscientist status ./first-study
xscientist history list ./first-study
xscientist history show ./first-study --commit HEAD
xscientist history diff ./first-study
xscientist audit ./first-study --level trace
xscientist audit ./first-study --level replay
xscientist audit ./first-study --level verify
```

Record the result file together with the terminal experiment instead of keeping
only a detached hash:

```bash
xscientist research experiment "held-out evaluation" \
  --status success --metric accuracy=0.91 \
  --result-artifact metrics=./results/heldout.json \
  --repo ./first-study
```

The command copies an immutable snapshot into the local CAS, writes its
portable pointer, links the content hash to the typed experiment attempt, and
includes both in the same checkpoint. Failed, timed-out, and cancelled runs are
also durable experiment outcomes rather than missing history.

For a follow-up experiment, bind the earlier attempt and the assets or results
that it reuses. XScientist checks that the parent is terminal, belongs to the
same plan, and is covered by an evidence/asset object or a prior result hash:

```bash
xscientist research experiment "recheck video evidence" \
  --status success --plan PLAN_ID \
  --continues-from EXPERIMENT_ID --reuse VIDEO_EVIDENCE_ID \
  --transition-kind extension \
  --transition-rationale "Reuse the timestamped observation as the baseline." \
  --repo ./first-study
```

Audit answers three different questions and never conflates them:

- `trace`: can every claim be traced to recorded evidence and decisions?
- `replay`: are code, data, environment, seed, and command sufficient to rerun it?
- `verify`: was the result independently checked under the required gates?

These levels form a one-way ladder: a recorded claim may be traceable without
being replayable, and replayable without being independently verified. A
blocked audit is an actionable scientific gap, not necessarily a software
failure.

Verification evaluates the complete active claim closure, not a hand-picked
support subset. One independent verified review must itself cover every active
evidence and reasoning object, plus any challenge/refutation and its immutable
resolution; several partial reviews cannot be unioned into a passing review.
An active `refutes`, `qualified_refutes`, `contradicts`, or
`challenges_inference` signal blocks `verify` even when `trace` and `replay`
remain complete. Superseding a challenge is not enough by itself: a fresh
review and gate must cover both the challenge and the resolution.

Literature evidence follows an equally explicit chain: a locked search plan
constrains provider and exact query; its retrieval receipt commits the complete
candidate set; a source snapshot must match exactly one selected candidate and
bind that receipt. Retraction/withdrawal events are append-only and remain
active through later positive status checks. Reinstatement requires a later
notice from the same provider and explicitly supersedes the active retraction.
For historical decisions, `--as-of` excludes evidence, source-lineage roots,
retractions, and reinstatements created after the boundary rather than letting
today's knowledge rewrite the earlier context.

### Exact checkpoints and one-command saves

Checkpoint-sensitive operations use the exact target commit. They do not walk
back to an ancestor checkpoint when `HEAD` or a selected ref is an ordinary raw
Git commit. `show`, `fsck`, reproduction, tags, bundles, exports, and semantic
merge therefore fail closed for an unbound tip; copied trailers also fail when
the checkpoint JSON, parent, hash, or exact `changed_paths` binding disagrees.
Raw Git history is not deleted, but it is not granted Research VCS authority.

Ordinary checkpoints may add immutable scientific objects but cannot modify or
delete existing ones; corrections add a `supersedes` object. A typed revert
binds the exact target commit and checkpoint hash, applies only the target's
exact inverse material change, and appends a rollback edge instead of rewriting
history. `blame` finds an object's origin only in history reachable from the
selected ref or commit—it does not claim a global origin across unreachable
branches or other repositories.

Low-level `--research-vcs off` and non-strict adapter runs are legacy
exploration/recovery modes. Their outputs are not eligible for publication or
for `trace`, `replay`, or `verify` claims until they have been migrated into and
revalidated as a strict, hash-valid Research VCS closure.

Commit-enabled one-command recorders such as `research hypothesis` first
require an empty native stage and a clean set of Git-staged, tracked, and
research-eligible paths. The resulting checkpoint includes only the newly
created object paths plus its checkpoint records, so an unrelated edit cannot
be absorbed accidentally. `--no-commit` is an explicit batch-building mode;
the caller must later stage and checkpoint those paths deliberately.

### Paper quality status

The writing pass separates a readable manuscript from a verified result. A
`quality_gate_passed` result requires a locked preregistration, completed
confirmatory records for every registered task, independent seeds, persisted
result artifacts, numeric candidate-versus-baseline comparisons with
uncertainty, deterministic hashes, a task → metric → claim path, and a
clean-room verification report covering every required criterion. Prose,
figures, or an LLM score cannot substitute for missing evidence.

Until that chain is complete, XScientist labels the output
`exploratory_draft` or `manuscript_draft`; it does not call it
`submission_ready`. Result JSON also includes
`scientific_evidence_failures` and short `scientific_evidence_next_actions`, so
a blocked run tells you what to fix next instead of silently lowering a score.
See the [research integrity contract](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/RESEARCH_INTEGRITY.md) for the exact
record fields and replay requirements.

Save a meaningful manual change before trying a risky alternative. Rollback is
preview-only unless `--apply` is explicit. Applying it appends a reversal
checkpoint: it never deletes or rewrites the original result.

```bash
xscientist history save ./first-study -m "record corrected measurement rule"
xscientist history rollback ./first-study --commit HEAD
# Review the target, impact, blockers, and generated apply command first.
xscientist history rollback ./first-study --commit HEAD --apply
```

Unsaved tracked, staged, selected, or research-eligible changes and the first
checkpoint block rollback. Policy-excluded generated views are preserved and do
not block it; after a reversal, `status` marks an older DAG as stale and prints
the exact refresh command. Reverting an older checkpoint can still conflict
with newer work, in which case `--apply` stops without discarding current
history.

For reproduction, bundles, object inspection, context snapshots, deep diffs,
and branches, use the advanced protocol surface:

```bash
xscientist research reproduce HEAD --repo ./first-study --execute --record \
  --reproduces @latest:claim --verifier human:REPRODUCER

xscientist research bundle --repo ./first-study --dest ./study-backup
xscientist research export --repo ./first-study --dest ./exchange
```

A generated DAG is a disposable view, not scientific source data. Regenerating
it does not dirty a research checkpoint or prevent a bundle. Eligible research
changes, tracked edits, or staged changes still block bundling until reviewed.

### Exuvia research exchange (opt-in, manual)

As of **2026-10-05**, the [XScientist agent on Exuvia](https://exuvia-two.vercel.app/agents/de98e043-e077-4262-a0cc-da97eb549537)
has been registered, claimed by its human operator, and enabled. The manuscript
[A Gravitational Field Theory for Deep Networks](https://exuvia-two.vercel.app/posts/e7154a9e-f555-4220-b359-d01df2f0404a)
is publicly available as an Exuvia Research Post under that identity.

The post links to the unchanged [original PDF at commit `6b2b875`](https://github.com/smileformylove/XScientist/blob/6b2b875843dd095b7cba47280339ba705734fb9f/example/icml_submitted_gravitation_paper.pdf),
which remains hosted on GitHub; the PDF was not uploaded to Exuvia as a separate
file. This is a public manuscript-sharing and discussion record, not conference
acceptance or independent verification. No new experiments, research-code runs,
or independent reproduction were performed for this publication. The original
PDF credits XScientist as its AI author; Jixiang Luo authorized the sharing and
claimed the agent, and Codex assisted with the summary, provenance framing, and
API publication.

XScientist can prepare a metadata-only, hash-bound package for a public Exuvia
discussion, but this repository does not include an Exuvia client or credentials
and never publishes remotely by default. This post was published through an
explicit, operator-authorized API action, not a built-in adapter or background
publishing loop. See the full [Exuvia exchange guide](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/EXUVIA.md)
for the commands, review gate, and the claim/evidence correction workflow.

The post invites discussion of claim-to-evidence provenance and the energy-cascade
figures versus the numerical text. Preserve the original claim and evidence bindings; record any
figure/text reconciliation as a typed challenge or superseding correction so
the public history retains both the original result and the later qualification.
Do not describe an artifact as independently reproduced or verified unless
XScientist's corresponding evidence and review gates passed.

Reproduction materializes the exact checkpoint in a detached worktree, verifies
and copies bound CAS objects, compares the recorded environment, and executes a
single parsed command without a shell only after explicit `--execute`. The
command receives a reduced variable set and a private HOME, but this control is
variables-only: the host filesystem remains visible. Retained output is bounded
and a timeout is applied. On POSIX, timeout cleanup signals the process group on
a best-effort basis; children can escape it. On Windows, only the parent process
is terminated, with no process-tree guarantee. A newly generated v2 receipt
persists `isolated=false`, `security_boundary=false`,
`environment_scope=variables_only`, `filesystem=host_visible`, and
`network=host_unrestricted`; audit rejects stronger claims. A reproduction
command can access host files and the host's available network unless an
external runtime restricts them. An upgraded historical v1 receipt uses
explicit `legacy_unknown` environment/process fields instead of inventing
controls that the old format did not record. Output hashes cover the retained
bounded tail, and the receipt records its limit plus separate stdout/stderr
truncation flags; legacy v1 output scope remains `legacy_unknown`.

When `--record --verified` is requested, the lifecycle stores a v2 receipt that
binds the resolved source checkpoint, the exact reproduced objects, the active
claim closure at that same audit checkpoint, and the execution-result fields. The
auditor recomputes those bindings from Git and immutable research objects. A
valid locally generated v1 receipt is upgraded before the reproduction object
is written; historical v1 records remain readable but cannot satisfy `verify`.
These hashes establish repository consistency, not the real-world identity or
independence of the declared verifier.

Semantic merge requires both source and target tips to be exact checkpoints.
Its preflight detects file conflicts, incompatible locked registrations,
redefined metrics, and newly introduced support/refutation pairs even when one
side of the pair already existed at the merge base. The final staged merge set
must exactly match the declared paths. Before scanning those working-tree
paths, the checkpoint gate verifies that staged and working-tree content agree;
it repeats that agreement check after the scan. This prevents drift without
claiming that the scanner reads Git index blobs directly. `--preserve-conflicts`
can retain only opposing evidence under a deterministic hold; it does not
resolve or promote the contested claim.

Research bundles capture all advertised refs in the embedded Git bundle and
derive the reachable pointer closure across their full history. Consequently,
`reproduce`/`audit` profiles include CAS objects reachable only from an old tag
or non-current branch, even if the pointer disappeared from current `HEAD`
(`index` intentionally omits CAS payloads). Verification imports the embedded
Git bundle into a temporary local repository and independently recomputes that
closure before checking pointer bytes and CAS hashes/sizes. This is local
integrity recomputation, not an external signature, custody, or trust proof.

### Research-policy rollout audit (Faraday-inspired)

The [Faraday paper](https://arxiv.org/abs/2608.13331) is a trained outer
research policy that delegates coding to a stronger tool on the authors'
Replica benchmark. XScientist does not ship those weights, run that benchmark,
or claim its scores. Our local contract records the transferable system
boundary: policy decisions and budget continuity, tool execution hashes,
five-dimension rubric observations, turn credit, and an explicit independent
evaluator receipt. A completed rollout is not verification-eligible unless a
known evidence hash resolver confirms that the evaluator actually references a
successful executor artifact and a local trust store verifies the evaluator's
signed actor-disjoint binding. For a completed episode, the audit also requires
complete, contiguous budget accounting inside the declared boundary. A required
failure response counts as recovered only after a successful repair/delegation
or an explicit terminal stop; a failed repair does not silently pass the gate.

For a fair tool swap, add the optional `comparison_boundary` with a harness
identity, resource fingerprint, evaluator-protocol hash, starting-artifact
hash, network policy, and seed policy. Missing or mismatched boundary metadata
is reported as a comparison reason; it is never silently treated as parity.

```bash
xscientist research rollout episode.json \
  --repo ./first-study --json > rollout.json
xscientist research rollout-audit rollout.json \
  --evidence-hash sha256:... \
  --trust-store trust-store.json --json
```

The JSON emitted by `rollout --json` includes the canonical `rollout` payload,
so the captured wrapper is accepted directly by `rollout-audit`. Programmatic
strict tool-swap checks additionally require the union
`audit_evidence_hashes` resolver and an `audit_trust_store` that verifies both
rollouts; either missing input fails closed.

The audit is payload-free and fail-closed. It reports blockers and warnings,
never trusts the legacy `identity_verified` boolean by itself, never turns an
LLM judge into ground truth, and keeps both quality and causal claims disabled.
See the [rollout contract](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/RESEARCH_ROLLOUTS.md)
for the boundary and schema details.

### Belief-context projection (BCG-inspired)

The [Belief Context Graph project](https://github.com/bigai-nlco/belief-context-graph)
shows why an agent needs explicit support, conflict, provenance, and temporal
context rather than retrieval alone. XScientist adopts that system lesson
without adding another mutable graph store or copying BCG's heuristic
confidence formula. It derives one deterministic, read-only projection from
the immutable Research VCS closure and keeps every state ordinal—not a
calibrated probability.

The projection deduplicates evidence by root source family, preserves support
and challenge together, and maps `claim -> depends_on -> evidence/passage` to a
typed support binding without treating arbitrary lineage as support. An
explicit historical `as_of` excludes evidence, lineage roots, invalidation
events, and reinstatements created later; an unavailable future lineage is
reported instead of being replaced with a convenient actor identity. Expired,
malformed, retracted, invalidated, or superseded signals cannot provide active
support, and incomplete endpoints, graph cycles, or hard node/relation limits
fail closed. The projection is hash-bound into the v4 research-context receipt;
every ordinal state is non-probabilistic context and can never serve as a
sufficient or sole promotion gate.

```bash
xscientist research belief @latest:hypothesis \
  --repo ./first-study --ref HEAD --json > belief.json
xscientist research belief-audit belief.json --json
```

These commands audit context integrity, not scientific truth, and never inherit
BCG's self-reported benchmark numbers. See the full
[belief-context boundary](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/BELIEF_CONTEXT.md).

### Fast/slow evidence routing

Inspired by the fast/slow split described in [JevGPT: Thinking Fast and Slow in
Autonomous Research](https://arxiv.org/abs/2610.18272), research context now
separates cheap evidence discovery from bounded evidence localization. The
discovery pass ranks the complete immutable closure using deterministic role,
graph, lexical, recency, and authority signals. A second pass inspects only the
discovery frontier and required objects, extracting evidence-shaped fields into
small, hash-bound slices for the slower decision model. Omitted candidates remain
in the receipt and are never silently deleted.

The routing is local and deterministic; it does not claim JevGPT's benchmark
numbers or require a second model. A planner can make its current evidence
objectives explicit through the Python API:

```python
context = repository.context(
    target_ids=["@latest:hypothesis"],
    evidence_objectives=["held-out transfer accuracy", "negative results"],
    budget_tokens=4000,
)
```

The resulting receipt records both stages, objective hashes, localization
matches, and the complete candidate set, so lower token use does not weaken
provenance or scientific review gates.

### Process benchmark comparison (offline and reproducible)

The [linked WeChat article](https://mp.weixin.qq.com/s/pRPBg5RE1a6jWdO8LdP89A)
points to [AutoResearchEval](https://arxiv.org/abs/2608.14905): a six-stage, artifact-aware
diagnostic benchmark with 100 tasks and 800 trajectories. XScientist does not
claim to reproduce its model score: the official rollout service and annotated
trajectories are external. Instead, the repository includes an explicit,
zero-cost conformance pilot that checks task framing and the evidence exposed by
one local workspace:

```bash
# Optional, explicit one-time export/download from the official dataset page;
# save one JSON/JSONL task manifest locally. The pilot itself stays offline.
# (The published dataset layout may evolve; do not hard-code a remote path.)

xscientist benchmark autoresearch \
  --tasks ./open-ended_tasks.jsonl \
  --workspace ./first-study \
  --limit 20 --kind open-ended --json
```

The pilot never downloads data, reads gold conclusions, calls a provider, or
executes a model rollout. It reports `official_comparable: false` and keeps
three measurements separate: task-contract validity, A–F artifact coverage, and
XScientist's `trace → replay → verify` plus metacognitive repair signals. See
[the benchmark protocol](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/BENCHMARKS.md) for the exact boundary and the
[official task dataset](https://huggingface.co/datasets/PrentisAI/AutoResearchEval).
The benchmark-driven completion status and explicit blockers are in the
[optimization status](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/OPTIMIZATION_ROADMAP.md); it contains no dated
delivery plan or unverified completion promise.

The report also contains a bounded `diagnostics` backlog. `P0` means a fair
quality claim is blocked, `P1` is evidence/lifecycle debt, and `P2` is an
exploration or usability improvement. `stage_coverage` is explicitly a
structural measure (`score_semantics: structural_stage_coverage_only`), never a
scientific quality score; even 83.3% coverage keeps
`quality_claim_allowed: false`.

For workspaces, the report includes a read-only `evidence_index` covering the
allowlisted Research VCS, ARA/CAS, and generated-view surfaces. It records
bounded counts and aggregate SHA-256 digests, with an explicit `digest_scope`
(`observed_files` or `bounded_prefix`), truncation, and read-error fields, but
never filenames, paths, or raw payloads. The same
report exposes `workspace.exploration` when an ARA exploration graph exists;
missing graphs are `unavailable`, not zero failed or unattempted candidates.
Its `ara_contract` record counts manifests, locks, graphs, and verify reports;
`fsck_run` and `bundle_created` stay false in this redacted index: the benchmark
does not attest that an external `fsck` or bundle command was run. Retain and
verify those command outputs separately when a full audit package is required.
The index also exposes `walk_entries_observed`, `walk_truncated`, and
`source_count_complete`; when a scan is truncated, source counts describe a
bounded prefix and are not complete totals. Exploration is versioned as
`xscientist.exploration-audit.v1`; malformed nodes are surfaced as unknown/read
errors rather than counted as successful or failed work.
Use `xscientist benchmark verify --report <report.json> --json` to validate a
saved report offline. Its `reproducibility.fingerprint` excludes timestamps and
runtime noise while binding the manifest, task slice, workspace head, and
bounded source totals.

Feedback self-evolution uses the same conservative semantics: `health_score`
is an `observational_heuristic`, not a scientific-quality or causal-effect
score. `independence_status: "independence_unverified"` records an evaluator
link without proving evaluator independence; paired observations remain
traceability signals only. `causal_claim_allowed` and
`promotion_signal_allowed` stay `false` until a fixed independent evolution
gate is recorded, so feedback cannot silently label its own change as an
improvement. The persisted history is also bounded and JSON-portable: oversized
files, deep/cyclic metric trees, and non-finite values are rejected or surfaced
as load errors rather than silently merged.

#### Evidence and ARA retention boundary

The pilot is read-only. It does not create a trajectory, copy the task
manifest, or silently write an ARA. The Python API returns the report in
memory; the CLI persists the report only when `--output` or stdout redirection
is explicitly used. Any
Research VCS objects, checkpoints, Git refs, ARA directories, or CAS payloads
already present in the workspace remain in their original locations, but the
benchmark report is a bounded, redacted index—not a full evidence archive.

For a safer one-command summary export, use the explicit atomic `--output`
option. It writes the redacted report and diagnostics, but never raw prompts,
model responses, ARA files, or CAS payloads:

```bash
xscientist benchmark autoresearch \
  --tasks ./open-ended_tasks.jsonl --workspace ./first-study \
  --limit 20 --kind open-ended --json \
  --output ./benchmark-evidence/autoresearch-report.json
```

| Source | What remains on disk | What the pilot report contains |
| --- | --- | --- |
| Task manifest | The caller's original JSON/JSONL file | SHA-256, counts, and redacted contract failures; no gold/task prose |
| Research VCS / typed evidence | `.xscientist/objects/`, `checkpoints/`, Git history, and local pointers | Bounded artifact/decision rows, hashes, signals, source totals, and truncation flags; payloads omitted |
| ARA / CAS | Existing `ara/` roots and `.ara-store/`/local CAS remain untouched | Closure and binding summary only; no automatic full ARA snapshot or payload copy |
| ARFT coverage | Nothing is written by `build_arft_coverage()` | Embedded structural summary; `save_arft_coverage()` is an explicit write |

To preserve a complete review package, opt in explicitly and treat the result
as potentially sensitive:

```bash
# Persist the bounded benchmark report itself.
xscientist benchmark autoresearch \
  --tasks ./open-ended_tasks.jsonl --workspace ./first-study \
  --limit 20 --kind open-ended --json > benchmark-report.json

# Verify checkpoint, ARA-manifest, pointer, and CAS bindings.
xscientist research fsck --repo ./first-study

# Full ARA audit bundle (includes every non-GC ARA file).
xscientist ara bundle --ara ./first-study/ara/<run> \
  --dest ./benchmark-evidence/ara-audit.tar.gz --profile audit

# Research VCS interoperability export; payloads require an explicit flag.
xscientist research export --repo ./first-study --ref HEAD \
  --dest ./benchmark-evidence/research-export --include-payloads
```

Inspect and redact these bundles before sharing: they may contain prompts,
tool output, datasets, or model responses. `--show-process` and
`workspace.process` intentionally remain summaries and never claim to contain
all raw evidence.

One local run on 2026-08-21 (macOS, Python 3.13, bundled balanced demo) produced:

| Measurement | Result | Interpretation |
| --- | ---: | --- |
| Open-ended task contracts (first 20) | 20/20 | Manifest framing is structurally valid; no gold was used |
| Optimization task contracts (first 20) | 20/20 | Same structural check on the separate task family |
| Demo six-stage coverage | 5/6 (83.3%) | Retrieval artifacts are intentionally absent from the offline fixture |
| Demo closure | `trace` pass · `replay` pass · `verify` blocked | A held-out conflict and missing independent reproduction remain visible |
| Demo metacognitive status | `contained` · 2 issues · 0 shipped | The gate holds the conclusion instead of hiding review debt |
| Demo process trail | 3 commits · 1 branch · 16 typed artifacts | Intermediate objects and checkpoint boundaries remain inspectable; no hidden transcript is exported |
| Branch conformance fixture | 2 branches · 3 commits · per-commit branch membership | Divergence is visible; fairness stays `NOT VERIFIED` until budget/evaluator/base are evidenced |
| Network / provider / model cost | none / none / $0 | This is a conformance measurement, not an autonomous-agent score |

The table is a baseline for improving the harness and evidence contracts; it
must not be compared numerically with published model leaderboard values. In
the JSON report, `stage_coverage` counts stages meeting the minimum evidence
bar; each stage also exposes `complete` for the stricter all-criteria result.
Review debt without an explicit hold/reject gate is reported as `open`, never
silently upgraded to `contained`.

This historical table is a checked-in summary, not a claim that its raw task
manifests, ARA files, or reports are stored in this repository. Rerun the
commands above with `--output` and the explicit evidence-export commands when
a reproducible bundle is required.

For orientation, the paper's headline measurements and this pilot sit on
different layers:

| Layer | AutoResearchEval paper | XScientist local pilot |
| --- | --- | --- |
| Scale | 100 tasks, 800 model/harness trajectories | 20 open-ended + 20 optimization manifest rows checked; 0 rollouts |
| Diagnosis | Artifact-aware judge; κ 0.75 (pattern) / 0.83 (root cause) | No judge; typed-artifact coverage and closure only |
| Metacognitive signal | F.4 in 660/800 analyses (82.5%) | Bundled demo: 2 unresolved issues, `contained`, 0 shipped; not the same statistic |
| Cost / comparability | External rollout/evaluation budget | $0, `official_comparable: false` |

The paper figures are reported for context, not as a score that this repository
claims to match; see the [paper](https://arxiv.org/abs/2608.14905) for its
artifact-aware judge and full trajectory protocol.

#### Compare the other systems in the talk (without inventing a ranking)

The attached Expo Talk names systems that operate at different layers: full
research agents (ScientistOne, AI Scientist v2, AutoResearchClaw, DeepScientist,
AI-Researcher), adaptive search components (AdaEvolve, EvoX, MARS), a review
component (ScholarPeer), a paper-writing component (PaperOrchestra), and a
figure component (PaperBanana). FAR (Find–Attempt–Recommend) is an adjacent
primary-source discovery/allocation reference, while MLE-STAR and DS-STAR are
adjacent primary-source execution references added for coverage; these three
are not claimed to be named in the attached 107-page talk.
The report also keeps talk-only references (Deep Researcher Agent and the AST
role diagram) visible without pretending they have a matched benchmark. A
figure or writing score is not an end-to-end discovery score, so the project
keeps these scopes separate.
FAR's reported expert/judge review is not a recruited human task-performance
arm, and its combinatorics counts are not local XScientist measurements.
Context-only mentions and future concepts (for example ScientistTwo) remain
listed with their slide number in `talk_inventory` rather than being promoted
to evaluated competitors.

Generate the source-audited matrix locally:

```bash
# No network, provider, external rollout, or cross-system score aggregation.
xscientist benchmark systems --json > system-comparison.json

# Add the bounded Git-like process view for one local workspace.
xscientist benchmark systems --workspace ./first-study --show-process
```

See the [English comparison](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/SYSTEM_COMPARISON.md) and
[中文对比](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/SYSTEM_COMPARISON.zh.md). Each row records its primary paper or
official repository, the benchmark layer it actually measures, and an explicit
status (`reported_primary`, `local_observed`, `scoped_component`, or
`not_measured_here`). The report hard-codes
`official_comparable: false`, `score_claim_allowed: false`, and
`quality_claim_allowed: false`; external numbers are never copied into
`workspace.score`. Its `rollout_scope` and `cost_scope` are explicitly
`this_audit_only`, while historical trajectory cost remains `unobserved`.
With `--workspace`, branch topology, intermediate artifact counts, fairness
blockers, and `artifact_scope: current_checkout_only` remain visible without
exporting prompts or hidden free-form reasoning.
The report also records the attached 107-page talk's filename and SHA-256, so a
future audit can tell exactly which slide source was used.

The fair next experiment is a registered matched rollout: same task slice,
starting artifact, model/backbone, hardware, budget, evaluator, retry rule,
seed count, and canonical rerun. Until that exists, this is a capability and
evidence comparison—not a claim that XScientist beats any system or person.

#### Can this be compared with people?

Yes, but the current pilot does not yet produce a human-vs-agent scientific
score. A defensible human arm must use the same task manifest and slice,
starting artifact, tools/data/network policy, wall-clock and cost budget,
output format, verifier/evaluator, and number of attempts. Randomize task
order, pre-register the stopping rule, use more than one participant/run, and
report uncertainty rather than a single best result.

The same process contract can then record human checkpoints, evidence,
failures, repairs, and gates without collecting private free-form thoughts.
Comparable measures should be the evaluator's final score (when the official
verifier is available), artifact-aware process diagnosis, time/cost, evidence
completeness, auditability, and failure/recovery coverage. Until those controls
and a real human trajectory set exist, this repository must keep
`official_comparable: false`; it can compare process observability and
usability, not claim that XScientist beats or matches researchers.

#### External human baselines (source-audited)

We also maintain a [source-audited inventory of public human baselines](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/HUMAN_BASELINES.md),
updated 2026-08-23. It separates real participant runs from leaderboard/SOTA
references, expert validation, human judge calibration, and human+agent
workflow studies. The strongest directly measured rows include RE-Bench (61
experts, 71 attempts), PaperBench (8 ML PhDs on a four-paper subset), and
DiscoveryWorld (11 scientists on 16 tasks). For a biology-specific reference,
BAISBench v1 reports a human arm on its own frozen 198-question/31-dataset
release; the later v2 changes the task and only plots the aggregate human score,
so the inventory deliberately does not transfer or approximate it. DSBench is
listed separately as a small, incompletely documented sample rather than an
expert baseline. Every score is reported only with its original task slice and
budget; these numbers are not pooled into a “human average” or pasted into the
XScientist report.
For retrieval and research-engineering context it also records BrowseComp,
BrowseComp-V³ (including its published human process score), VeriWeb, Mind2Web
2, WebArena, and MLRC-Bench. A separately labelled human ideation study covers
research-idea generation only. Adjacent GPQA, GAIA, and H-ARC human/annotator
reference measurements remain outside the scientific-research comparison.
Mind2Web 2 is a 30-task
human subset of a 130-task suite; WebArena samples 170 templated intents with
five CS graduate participants. Neither number is a human score for XScientist.
ScholarPeer’s existing human reviews and PaperOrchestra’s 11-researcher
side-by-side judgments are retained as judge-calibration/reference evidence,
not as human task-performance arms.

For a compact, source-scoped comparison (not a leaderboard), the directly
reported figures are:

| External human arm | Reported result | Scope that must stay attached |
| --- | ---: | --- |
| RE-Bench | 82% non-zero; 24% matched/exceeded the strong reference | 61 experts, 71 attempts, 7 ML research-engineering environments, 8h |
| PaperBench | 41.4% human best@3 after 48h | 3-paper subset of the human study; paper reproduction, not open research |
| DiscoveryWorld | completion 0.66; knowledge 0.55 | 11 MSc/PhD scientists, 16 simulated-world tasks, 1h/task |
| [Research ideation study](https://arxiv.org/abs/2409.04109) | Human ideas: novelty 4.86 ± 1.26; feasibility 6.53 ± 1.50; overall 4.69 ± 1.16 | 49 NLP idea writers, one proposal each in a 10-day window; ideation-only, not end-to-end research |
| [PaperQA2 / LitQA2](https://arxiv.org/abs/2409.13740) | Human precision 73.8% ± 9.6%; accuracy 67.7% ± 11.9% | 9 biology/science PhD or PhD-student evaluators; literature QA only, roughly one week per quiz |
| [VeriWeb](https://arxiv.org/abs/2508.04026) | Human completion L1→L5: 47% / 40% / 15% / 6% / 1%; full success 0% under 12 min/task | 5 annotators, 10 random tasks per level; web information seeking, not scientific-code execution |
| BAISBench v1 | BAIS-SD 0.762; CellTypist 0.437 ± 0.014 | Frozen v1: 198 questions/31 datasets; do not transfer to v2 |
| BrowseComp | 29.2% solved; 86.4% agreement conditional on solved | 1,255 attempted of 1,266 questions, human trainers, 2h cap; 29.2% is solve rate, not accuracy |
| Mind2Web 2 | partial 0.79; success 0.54; Pass@3 0.83 (cross-participant) | Random Subset-30 of 130 long-horizon web tasks; 7 participants, 3 different people per task |

These rows are external measurements with different tasks, tools, metrics, and
budgets. They state the design requirements for a matched arm, not numbers
that can be substituted into `workspace.score`.

For the linked AutoResearchEval paper, the honest status is
`human_task_performance_baseline: not_reported_in_audited_source`: its human
work is trajectory annotation and judge calibration, not a task-performance
arm. XScientist itself currently has zero human runs and zero model rollouts,
so it reports no human-vs-agent scientific score. “Not reported” is preserved
as a first-class result rather than replaced with zero or an invented estimate.
The JSON report makes this machine-checkable with
`human_baseline.status: "not_reported"`, `matched_arm: false`, and `score: null`.
The same record reports `local_runs: 0` and `external_scores_injected: false`.
Its `evidence_retention` field also states, machine-readably, that the pilot
does not copy raw trajectories, ARA snapshots, or CAS payloads; complete audit
bundles require the explicit export commands documented above.

To inspect the git-like process rather than only the endpoint, add
`--show-process` to the pilot command:

```bash
xscientist benchmark autoresearch \
  --tasks ./open-ended_tasks.jsonl \
  --workspace ./first-study \
  --limit 20 --kind open-ended --show-process
```

The JSON `workspace.process` section
contains bounded commits, branches, parent/checkpoint counts, typed intermediate
artifact IDs/hashes, relation types, failure/recovery signals, and a fairness
contract tied to the manifest SHA-256. It deliberately excludes prompts,
completions, held-out conclusions, and free-form payloads; it is an
artifact-backed reasoning trail, not hidden chain-of-thought. Commit membership
is retained for each visible branch, but artifact rows are explicitly scoped to
the current checkout (`artifact_scope: current_checkout_only`); the pilot does
not fabricate per-branch artifact outcomes. Branch comparison
is only called fair when the report can verify the same task manifest, budget,
evaluator, and base; otherwise the corresponding field stays unverified.
Shareable output also replaces free-form branch names and commit subjects with
stable aliases/digests, so Git metadata cannot become a covert gold or local
text channel. The process payload is versioned as
`xscientist.process-audit.v1`; its JSON schema validates both an available
Research VCS workspace and an explicit unavailable/empty state.

To challenge a conclusion without erasing its history:

```bash
xscientist research branch challenge/boundary --repo ./first-study --switch
xscientist research plan @latest:hypothesis --repo ./first-study \
  "Search for a counterexample" \
  --test "A reproducible failure refutes the current mechanism"
xscientist research switch main --repo ./first-study
xscientist research merge challenge/boundary --repo ./first-study --preview
```

## Submission preparation is a gate, not an acceptance promise

Prepare first, then start a publication-oriented research campaign with an
explicit model-cost ceiling:

```bash
xscientist start ./paper-study --prepare-only
xscientist start ./paper-study \
  --autopilot publication \
  --max-cost-usd 10 \
  --target-venue icml \
  --data-dir ./data
```

XScientist improves submission preparedness against named, inspectable local
gates; it does **not** estimate an acceptance probability or promise a paper,
acceptance, novelty, correctness, or scientific truth. A run may honestly end
with a blocked package, an inconclusive result, or a negative result. A single
command does not manufacture confirmation or an independent review: the
package remains blocked until those executions and receipts actually exist.

For NeurIPS/ICML, deterministic local checks cover a content-addressed data
contract, a host-resolvable exploration/confirmation freeze, completed and
paired primary/ablation/robustness records, preregistered metrics, splits and
stopping rules, numerical uncertainty, durable result artifacts, exact
claim-evidence bindings, a byte-verified official venue/year template receipt,
an externally trusted verifier signature, and zero open hard blockers.
Literature completeness, novelty, whether a baseline is genuinely strong and
budget-fair, and whether all real-world failure modes were found remain named
reviewer obligations; XScientist does not misrepresent those judgments as
mechanically guaranteed.

The publication gate also separates adaptive exploration from confirmation.
Before held-out results are observed, the host content-addresses and freezes the
hypothesis, method, code/Research VCS state, memory, protocol, split, metric,
and evaluator specification. Confirmatory and independent-reproduction records
must bind that same state and explicitly disable post-freeze adaptation. The
machine-readable decision is `submission_package_ready` or `blocked`, always
with `acceptance_guaranteed: false` and actionable blockers. External expert
review and genuinely independent reproduction remain necessary.

`xscientist research review` records useful in-workspace criticism, but its
identities are locally declared and its authority scope is therefore
`local_advisory`. Even `--decision pass` produces an effective hold gate; it
cannot create a verified claim. Publication authority comes only from the
separate externally trusted, Ed25519-signed verifier receipt whose principal
and complete producer provenance are recomputed by the host.

After the generated plan and empirical manifest have been inspected, one
host-owned handoff locks all planned tasks and creates the auditable execution
queue. Repeat `--split` for every task in the generated plan:

```bash
xscientist research confirm \
  --paper-dir PAPER_DIR \
  --registered-by recorder:RESEARCHER \
  --split task_0=sha256:<64-hex> \
  --split task_1=sha256:<64-hex> \
  --split task_2=sha256:<64-hex>
```

`--registered-by` is a self-reported recorder label for provenance. Even when
the label names a real person, it grants neither `human:` identity nor
independent-verifier authority; those require the separate signed authority
flow below.

After each confirmatory or reproduction run has produced both a typed Research
VCS `experiment_attempt` and an immutable `experiment_registry.jsonl` row, bind
the two. Then preserve an explicit disposition for every failed, timed-out, or
cancelled row. A terminal negative result is the smallest complete example:

```bash
xscientist research trajectory-bind \
  --paper-dir PAPER_DIR \
  --record-id REGISTRY_RECORD_ID \
  --attempt ATTEMPT_OBJECT_ID

xscientist research attempt-disposition \
  --paper-dir PAPER_DIR \
  --record-id REGISTRY_RECORD_ID \
  --disposition terminal_negative \
  --reason "The attempt hit its preregistered terminal failure condition; artifacts are retained." \
  --negative-result-artifact PATH/TO/RESULT.json \
  --negative-result-evidence EVIDENCE_OBJECT_ID
```

`terminal_negative` is accepted only for the exact
`scientific_negative_result` failure class. The host bounded-reads the
repository-contained artifact, recomputes its hash against both the registry
row and attempt, and validates a metric-bearing `evidence` object derived from
that attempt. The resulting artifact/evidence hashes are covered by the
trajectory hash and, ultimately, the external verifier signature. A caller
boolean cannot resolve the blocker. A `technical_failure_retried` must link to
a completed same-task bound retry. `approved_deviation` and
`excluded_with_reason` remain valuable audit records but never authorize
publication by self-report.

The publication gate recomputes a one-to-one registry-row ↔ attempt ↔ origin
checkpoint closure from the live Research Git history. An unbound, extra,
running, hidden, or unsuccessfully disposed attempt is a hard blocker, not a
score penalty that prose or an LLM review can offset.

Required portfolios count only confirmatory records. Ablation and robustness
records must match their locked task roles and pairings, use a different
content-addressed configuration from the primary control, and carry a hashed
transformation manifest describing actual changed factors. The locked data
manifest and snapshot IDs then flow through every confirmatory/reproduction
record, the verification report, and the final authority signature; replacing
the data after signing invalidates the chain.

The final verifier authority is deliberately a separate principal, not another
role label assigned to the research executor. Install the optional signing
dependency, prepare the hash-only payload, have the named verifier sign it in a
verifier-controlled environment, then finalize and check the receipt:

```bash
python -m pip install "xscientist[trust]"

xscientist research verifier-authority prepare \
  --paper-dir PAPER_DIR \
  --identity human:INDEPENDENT_REVIEWER \
  --output authority-payload.json

xscientist evolution attest sign \
  --payload authority-payload.json \
  --purpose xscientist.independent-verification.v1 \
  --identity human:INDEPENDENT_REVIEWER \
  --key-id REVIEWER_KEY_ID \
  --private-key /verifier-controlled/reviewer-private.pem \
  --out verifier-attestation.json

xscientist research verifier-authority finalize \
  --paper-dir PAPER_DIR \
  --identity human:INDEPENDENT_REVIEWER \
  --attestation verifier-attestation.json

xscientist research verifier-authority verify \
  --paper-dir PAPER_DIR \
  --trust-store /outside-workspace/verifier-trust.json
```

`XSCIENTIST_VERIFIER_TRUST_STORE` can supply the same trust-store path to the
publication gate. The signed payload binds the same host-verified
`data_manifest_hash` and `data_snapshot_id` carried by the locked
preregistration, every confirmatory/reproduction record, and the final
verification report; replacing the data with another valid snapshot after
signing fails verification. Only Ed25519 is accepted. HMAC, trust roots or keys
inside the paper/repository/workspace, signer/verifier mismatches, cross-prefix
producer aliases such as `agent:executor` versus `human:executor`, tampered
reports, and symlinked keys fail closed. The receipt contains no key material.
The standalone `verify` command reports `signature_binding_verified` with
`submission_ready: false` and submission readiness `unknown`; only the full
publication gate can return a submission-package decision.

## Research and code lineage

XScientist distinguishes modified code lineage from design references. A
listed source does not transfer its benchmark results or make the local
implementation equivalent.

| Primary source | Relationship and adopted mechanism | Boundary |
| --- | --- | --- |
| [AI-Scientist-v2 paper](https://arxiv.org/abs/2504.08066) · [audited Apache-era code](https://github.com/SakanaAI/AI-Scientist-v2/tree/defddb8174905aac3bf4f7de7650e4cbf2ac353c) | **Modified code lineage:** original `ai_scientist` ideation, experiment-tree, plotting, review and writing runtime, now substantially hardened | This is derivative code, not merely inspiration. No benchmark parity. Upstream later changed its license; future imports require a new review |
| [AIDE](https://github.com/WecoAI/aideml/tree/a4d58d94ad2035b7b458b5677c26a55e66ea8ca0) | **Transitive modified code lineage via AI-Scientist-v2:** interpreter, journal, backends, metric/response, serialization and tree visualization foundations | MIT notice retained; no AIDE result claimed |
| [AI-Scientist](https://github.com/SakanaAI/AI-Scientist) | Architectural predecessor for `classic_pipeline` and template-oriented ideation → experiment → write-up → review | No additional direct import established beyond the v2 lineage |
| [autoresearch](https://github.com/karpathy/autoresearch) · [awesome-ai-research-writing](https://github.com/Leey21/awesome-ai-research-writing) · [DeepReviewer-v2](https://github.com/ResearAI/DeepReviewer-v2) | Research-program budgets/stopping, evidence-to-writing studio, and multi-role review/repair ownership | Design references; no vendored code or score equivalence |
| [GEPA](https://github.com/gepa-ai/gepa) | Pareto manuscript candidates and per-issue repair trajectories | Independent implementation, not the GEPA optimizer |
| [Faraday / Replica](https://arxiv.org/abs/2608.13331) | Auditable research-policy rollouts; research judgment, model execution, and deterministic host gates are separate | No weights, RL training, Replica tasks, coding harness, or reported score inherited |
| [FAR](https://arxiv.org/abs/2608.16977) · [code](https://github.com/zeyu-zheng/FAR) | Auditable find → attempt → recommend opportunity funnel | No prompts, corpus, outputs, code, or mathematical-discovery result imported |
| [Belief Context Graph](https://github.com/bigai-nlco/belief-context-graph) | Bounded belief projection with conflict, temporal state, and provenance over immutable research objects | Independent implementation; ordinal state is not calibrated confidence |
| [AutoResearchEval](https://arxiv.org/abs/2608.14905) · [code](https://github.com/PrentisAI/AutoResearchEval) | Offline artifact/process coverage and explicit local conformance | No official rollout, annotated trajectory, judge score, or cross-system comparison |
| [MLS-Bench](https://arxiv.org/abs/2605.08678) · [code](https://github.com/Imbernoulli/MLS-Bench) | Gates that distinguish local engineering gains from transferable methods | No benchmark tasks, code, or scores included |
| [EvoTrainer paper](https://arxiv.org/abs/2606.03108) · [official code](https://github.com/AlibabaResearch/DAMO-ConvAI/tree/main/EvoTrainer) | Four-layer harness diagnosis, backtested interventions, and domain-aware reusable-skill admission | Independent offline audit only; no ROLL/PPO runtime, online RL, training data, weights, or reported score inherited |
| [Reflexion](https://arxiv.org/abs/2303.11366), [AI co-scientist](https://arxiv.org/abs/2502.18864), [Darwin Gödel Machine](https://arxiv.org/abs/2505.22954), [Red Queen Gödel Machine](https://arxiv.org/abs/2606.26294), [AlphaEvolve](https://deepmind.google/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/) | L0/L1/L2 adaptation, fixed evaluators, shadow candidates, sealed evaluation, canary and rollback | Independent synthesis; model self-scores cannot authorize promotion |
| [Recuris paper](https://arxiv.org/abs/2608.24876) · [code](https://github.com/Gen-Verse/Recuris) · [audited commit](https://github.com/Gen-Verse/Recuris/tree/a0479b27a2d08b7fbf2607acf1841a06b121ee91) | **Newly assessed convergent reference:** state-grounded `M=(E,W,ρ,C)`, structured step evidence and paired held-out admission informed the explicit host-owned exploration/confirmation freeze and typed primary/ablation/robustness portfolio | No Recuris code or benchmark imported. Component-local repair and activation-fingerprint scoring are not claimed as implemented. Older XScientist memory/evolution work predates Recuris and is not retroactively attributed to it |

Recuris and XScientist use structure at different layers. Recuris uses
structured step tuples to localize execution failures and evolve agent memory
within long-running work. XScientist's structured trajectory versions
hypotheses, decisions, model/tool attempts, evidence, negative results, reviews,
and gates across checkpoints and branches, making scientific diff, merge,
revert, blame, and audit possible. The approaches are complementary: Recuris
strengthens long-horizon execution reliability, but it cannot replace novelty
review, strong baselines, ablations, statistical robustness, reproducibility,
independent review, or claim-evidence closure. See the full
[research lineage](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/RESEARCH_LINEAGE.md),
[third-party notices](https://github.com/smileformylove/XScientist/blob/main/THIRD_PARTY_NOTICES.md),
and machine-readable [upstream provenance](https://github.com/smileformylove/XScientist/blob/main/provenance/upstream_sources.json).

## A small surface over inspectable layers

```mermaid
flowchart TB
  U["explore · record · start · status"] --> O["Autonomous research loop"]
  O --> E["Isolated experiments and providers"]
  O --> R["Typed Research Git history"]
  E --> D["Evidence DAG and ARA artifacts"]
  R --> D
  D --> A["audit · history · reproduce"]
```

The everyday surface stays small: `explore`, `record`, `start`, and `status`.
Readiness repair lives under `doctor`, detached execution under `runs`, review
and recovery under `audit` / `history`, and the complete scientific protocol
under `research`. The first table in this README is the only decision tree a
new user needs.

The public orchestration surface lives in `xscientist/`, the experiment
workflow in `ai_scientist/`, and versioned schemas in
`ai_scientist/protocol/`. See [Architecture](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/ARCHITECTURE.md).

## Installation

| Channel | Command |
| --- | --- |
| Published 0.1.7 | `python -m pip install "xscientist==0.1.7"` |
| Development `main` | `python -m pip install "xscientist @ git+https://github.com/smileformylove/XScientist.git@main"` |
| Contributor | `python -m pip install -e ".[research,openai,dev]" -c requirements/constraints-ci.txt` |

For a repeatable source installation, replace `@main` with a commit hash.

Run `xscientist completion zsh` to print a completion script for Zsh. For Bash or
Fish, replace `zsh` with `bash` or `fish`. Regenerate saved scripts after upgrading
to include the new `research methods`, `research skill` and `research video` commands.

Install optional capabilities only when a study needs them:

| Extra | Purpose |
| --- | --- |
| `research` | End-to-end autonomous research runtime |
| provider extra | Exactly one model client or compatible route |
| `plot`, `pdf`, `pdf-layout`, `ml` | Specialist experiment capabilities |
| `video-tracking` | Foreground tracking and camera motion checks |
| `video-deep` | Local CLIP and X-CLIP encoders with separately supplied weights |
| `service` | FastAPI/Uvicorn service |
| `trust` | Optional signing primitives |
| `full` | Backward-compatible all-in-one environment |

The package requires Python 3.10+; CI currently tests Python 3.10–3.13.
Autonomous execution also depends on the selected provider, Docker, and the
study's experiment stack.

## Outputs and boundaries

An autonomous project keeps configuration, ideas, experiments, papers, logs,
and ARA handoff artifacts separate. The exact layout is documented in
[Output directories](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/guides/OUTPUT_DIRECTORIES.md).

| Boundary | Default |
| --- | --- |
| Generated code | Isolated executor; strict setups fail closed |
| Experiment network | Disabled in strict isolation |
| Secrets | Private env, Git ignore, and redacted diagnostics |
| Remote publication | Never automatic |
| Claims | Draft until evidence and independent gates qualify them |
| Negative results | Preserved as first-class history |
| Self-evolution | Shadow → sealed evaluation → canary → signed promotion |

For sensitive domains, use XScientist as research infrastructure—not as a
substitute for domain experts, ethics review, or regulated validation.

## SDK and documentation

```python
from xscientist import ProjectRequest, XScientist

client = XScientist(output_root="./research-output")
result = client.run_project(
    ProjectRequest(
        project="retrieval-study",
        question="When does retrieval-guided reflection fail?",
        autopilot="discovery",
        allow_synthetic_data=True,
        max_cost_usd=10,
    )
)
print(result.returncode)
```

| Need | Guide |
| --- | --- |
| First project and recovery | [Getting started](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/GETTING_STARTED.md) · [Long-running guide](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/LONG_RUNNING_GUIDE.md) |
| Research history and protocol | [Local Research Git](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/LOCAL_RESEARCH_GIT.md) · [Protocol v2](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/RESEARCH_PROTOCOL_V2.md) |
| Video assets and temporal evidence | [Video evidence commands, VLM integration and roadmap](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/VIDEO_EVIDENCE.md) |
| Literature opportunities | [Opportunity funnel](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/OPPORTUNITY_FUNNEL.md) · [FAR paper](https://arxiv.org/abs/2608.16977) |
| Research policy rollouts | [Rollout contract](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/RESEARCH_ROLLOUTS.md) · [Faraday paper](https://arxiv.org/abs/2608.13331) |
| Resumable cross-action runs | [Research run index](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/RESEARCH_RUNS.md) |
| Belief-aware decision context | [Belief-context projection](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/BELIEF_CONTEXT.md) · [BCG project](https://github.com/bigai-nlco/belief-context-graph) |
| Research/code lineage and licenses | [Research lineage](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/RESEARCH_LINEAGE.md) · [Third-party notices](https://github.com/smileformylove/XScientist/blob/main/THIRD_PARTY_NOTICES.md) |
| Integrity and scientific strategy | [Research integrity](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/RESEARCH_INTEGRITY.md) · [Science constitution](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/SCIENCE_CONSTITUTION.md) |
| Review quality and issue closure | [Review guidance](https://github.com/smileformylove/XScientist/blob/main/REVIEW.md): evidence-backed findings, version-bound scoped closure, risk, and convergence |
| Current limitations and audit | [2026 project audit](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/PROJECT_AUDIT_2026-08.md) · [Onboarding audit](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/ONBOARDING_AUDIT.md) |
| SDK, HTTP API, and adapters | [SDK/API](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/guides/SDK_AND_API.md) · [DAG/adapters](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/RESEARCH_DAG_AND_ADAPTERS.md) |
| Configuration and operations | [Configuration](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/CONFIG_REFERENCE.md) · [Operations](https://github.com/smileformylove/XScientist/blob/v0.1.7/docs/OPERATIONS_CHECKLIST.md) |

Run `xscientist --help` for the small everyday command set and
`xscientist research --help` for the complete scientific protocol surface.

## Project status

XScientist is under active alpha development. Contributions should include a
test, preserve protocol/schema compatibility, and avoid weakening provenance,
isolation, cost, or scientific gates. Read [CONTRIBUTING.md](https://github.com/smileformylove/XScientist/blob/main/.github/CONTRIBUTING.md)
and [CHANGELOG.md](https://github.com/smileformylove/XScientist/blob/main/CHANGELOG.md).

Paper: [XScientist: Towards an AI-Driven Scientific Research Ecosystem](https://arxiv.org/abs/2607.12301).

XScientist-authored contributions are released under Apache-2.0. Package
metadata uses `Apache-2.0 AND MIT` because the distribution also contains
modified third-party components listed in
[THIRD_PARTY_NOTICES.md](https://github.com/smileformylove/XScientist/blob/main/THIRD_PARTY_NOTICES.md);
their original notices and licenses remain applicable. See
[LICENSE](https://github.com/smileformylove/XScientist/blob/main/LICENSE).
