# Getting started

This guide covers XScientist 0.1.7 on PyPI. You need Python 3.10+ and Git.
See [what changed in 0.1.7](https://github.com/smileformylove/XScientist/blob/v0.1.7/README.md#release-017).

## Upgrading an existing installation

Activate the Python environment where you installed XScientist.

```bash
python -m pip install --upgrade "xscientist==0.1.7"
xscientist --version
```

Check that the command prints `0.1.7`. To inspect an existing study, run
`xscientist status ./my-study` with the path to your workspace.

## 1. Install, save your idea, and inspect it

For a first run, you can skip model setup, API keys, and Docker.

```bash
python -m pip install "xscientist==0.1.7"
xscientist explore ./my-study
xscientist status ./my-study
```

`explore` asks for an expected observation, a result that would change your
mind, and a fair first test. Answer only what you know. `status` then shows one
highest-priority next action without inventing evidence or conclusions.

Try the built-in demo to see a complete run without a model provider.

```bash
xscientist demo ./first-study --autopilot
xscientist status ./first-study
```

The demo costs `$0.00`. It ends with “more evidence needed” because a
held-out result challenges the original claim. The study keeps both results
for review.

## 2. Optionally add a model

This example installs the research runtime and the OpenAI client. If you
use a different provider, choose its matching extra.

```bash
python -m pip install "xscientist[research,openai]==0.1.7"
export OPENAI_API_KEY="..."
xscientist start ./my-study --prepare-only
```

The question saved by `explore` is reused. `--prepare-only` creates or updates
the workspace and validates local prerequisites without starting the study.
Resolve the reported blocker before continuing.

When the workspace is ready, set a budget and start the run.

```bash
xscientist start ./my-study --max-cost-usd 10
xscientist status ./my-study
```

A local Ollama model needs no hosted key, but generated experiment code still
requires the configured isolated executor. Provider presence and scientific
verification are separate states.

## 3. Publication-oriented workflow

Check the workspace first, then start publication autopilot with a budget.

```bash
xscientist start ./my-study --prepare-only
xscientist start ./my-study --autopilot publication --max-cost-usd 10
xscientist status ./my-study
```

Publication autopilot organizes research, writeup, and review gates. It does
not promise manuscript completion, scientific verification, venue submission,
or acceptance.

## 4. Search sources and inspect video evidence

Use an initialized [research repository](LOCAL_RESEARCH_GIT.md#start-a-standalone-research-repository)
for this step. Replace `./my-study` with its path. After configuring a
[search provider](WEB_SEARCH.md), run a search capped at 20 results.

```bash
xscientist research web search "video evidence for intervention X" \
  --vertical video --provider auto --limit 20 --repo ./my-study
```

Search results are leads. For a local video, import your file and use the
source ID returned by `video add` in place of `rso-SOURCE_ID` when recording
an observation. Replace the example result with what you saw.

```bash
xscientist research video add ./input.mp4 --repo ./my-study --title "Run A"
xscientist research video observe --repo ./my-study \
  --asset rso-SOURCE_ID --start 1 --end 3 \
  --result "Object motion changes" --max-frames 4
```

Import and extraction need FFmpeg and ffprobe. The content-addressed
store keeps the original media separate from source Git. See
[Auditable Web Search](WEB_SEARCH.md) and
[Video Assets and Evidence](VIDEO_EVIDENCE.md) for provider configuration,
timed-text retrieval, VLM inspection budgets, and privacy boundaries.

## Continue only when needed

- [Monitor, cancel, or resume a long-running study](LONG_RUNNING_GUIDE.md)
- [Save, compare, and recover Research Git checkpoints](LOCAL_RESEARCH_GIT.md)
- [Trace evidence and arrange an independent review](RESEARCH_INTEGRITY.md)
- [Configure providers, executors, and specialist capabilities](CONFIG_REFERENCE.md)

The commands above target `0.1.7`. To try changes added after this release,
install **Development main** in a separate Python environment.

```bash
python -m pip install \
  "xscientist @ git+https://github.com/smileformylove/XScientist.git@main"
```

For repeatable research, replace `main` with the full commit hash you tested.
