# Research Agent Harness v2 design

**Status** Proposed. The available coordinator-led asset review is documented in the [research run guide](RESEARCH_RUNS.md#run-a-coordinator-led-asset-review).

The v1 contracts validate role-specific JSON, target scope, and citations against
visible Research Objects. They fit a bounded evidence review. An execution
workflow also needs explicit deliverables and acceptance criteria, recoverable
handoffs, and a record of which skill, tool, and evidence version affected each
result. A longer prompt cannot supply those guarantees.

## Delegation and completion contracts

Use a versioned message envelope across roles and a separate payload schema for
each role. A workflow run pins the starting checkpoint and role contract
versions. Existing v1 requests and receipts remain readable through their
original contracts.

| Part | Required information and checks |
| --- | --- |
| Invocation | The harness sets `run_id`, `task_id`, `invocation_id`, `parent_invocation_id`, role, contract hash, and attempt number. Responses are correlated to this invocation by the harness. |
| Assignment | The coordinator proposes a goal, input asset refs, dependencies, expected deliverable kinds, and acceptance criteria identified by stable IDs. The harness checks dependency IDs and targets before dispatch, and binds revisions to their predecessors. |
| Context | The harness resolves the eligible asset graph from the pinned checkpoint plus explicit in-run results. Each view carries object ID, content hash, kind, state, and a bounded excerpt and locator when applicable. The context also identifies contradictions, missing sources, and the preceding receipts relevant to this assignment. |
| Grants | The harness attaches the exact eligible skill artifacts, tool versions and schemas, asset scope, and remaining time and call budgets. A model may request a capability or a larger scope through a handoff for approval. |
| Outcome | The role returns `completed`, `partial`, `blocked`, or `failed` with role-specific data. The harness adds receipt references, outcome and usage digests, measured costs, and effect status. `completed` requires the declared outputs to be present and validated. |
| Handoff | Partial and blocked results specify a condition, affected criterion or asset, what can be reused, and whether the caller should retry, revise scope, or ask a person. Unknown external effects require reconciliation before retry. |

The initial input can stay small. The required fields are the ones another
actor needs to make the next decision. Detailed data travels by asset or receipt
reference. A result may reference only the call's inputs, admitted in-run
outputs, and verified receipts in the current scope. JSON Schema validates
structure. The harness validates reachability, content hashes, authority, and
the legal state transition.

| Role | Payload to add beyond v1 |
| --- | --- |
| Coordinator | A transition request with the next assignment or wait condition, the prior receipts it used, and a short decision reason. A plan revision refers to the plan it supersedes. |
| Planner | Subtask IDs, dependency IDs, expected artifact kinds, and criteria with verification methods. |
| Inspector | Each finding carries a criterion ID, source object and locator or tool receipt, and the finding's status as an observation, inference, or open question. Report contradictory and unavailable evidence. |
| Repair Planner | A proposed change references the failed step, observed failure, affected assets, and a verification step. Applying a change is a separate authorized action with its own result. |
| Judge | Each acceptance criterion has `pass`, `fail`, or `insufficient`, with evidence and unresolved conflicts. The harness checks that all required criteria were assessed and that claimed outputs exist. The judgment remains advisory for scientific promotion. |

For example, an inspection can return `partial` because it read the calibration
table but the required repeat is absent. Its handoff identifies the criterion
and the reusable table inspection receipt. The coordinator can delegate a
search for the missing repeat, then ask the judge to assess both assets.

## System prompts and context

Use a shared, versioned system policy plus a versioned role prompt. The policy
defines action verbs, authority boundaries, how to treat external text, evidence
rules, and how to report missing inputs or uncertain effects. The role prompt
defines the objective, method, what constitutes success, and when to yield. The
harness supplies the resolved assignment, bounded context, and activated skill
procedures in the request. Only harness-owned policy and role instructions have
system authority. External sources and tool results are supplied as data. The
output schema is provided out of band to models that support schema-constrained
responses and in the prompt for other models. The harness validates both paths.

For example, the Inspector role prompt can be expanded to the following
procedure, with the required criteria and specific tool grants supplied at run
time.

```text
Inspect the assigned assets against the acceptance criteria.
For every finding, attach the criterion ID and a visible source and locator,
or a tool receipt returned by the harness. Mark observations, inferences,
and open questions explicitly. Report conflicting evidence and gaps even
when the available evidence appears to meet a criterion.
If the supplied context cannot settle a criterion, request a granted read
tool or return a partial result with the missing input. Use only tools and
skills granted to this invocation. Finish with the inspection payload once
each assigned criterion has a finding or a documented gap.
```

Coordinator prompts ask for one legal transition and its supporting receipts.
Judge prompts use the pinned rubric and original evidence alongside any proposed
interpretation. Role proposals carry no execution authority. Prompt and contract
hashes are recorded independently of the context, skill, and tool bindings.

## Skills as versioned assets

Accept Agent Skills packages from a local directory or a Git source pinned to
an immutable revision. Preserve `SKILL.md` metadata and the package's optional
references, assets, and scripts. Use adapters for other formats once their
permissions and executable surface can be represented explicitly. Follow the
format's progressive disclosure by loading name and description for discovery,
the procedure on selection, and individual resources as needed.
[Agent Skills specification](https://agentskills.io/specification#progressive-disclosure)

An install preview resolves the source revision and reports the tree digest,
compatibility, requested capabilities, and executable files. Installing records
the package and provenance in the existing content-addressed store without
running hooks or installing runtime dependencies. A project lock recorded in
Research VCS maps a skill identity to its package digest and project policy.
An active run pins that lock. Updates and rollbacks change the project binding
for future runs and retain older packages needed to inspect past runs.

The runtime distinguishes an installed package from an enabled capability. A
skill's `allowed-tools` metadata is a request. Grants come from the harness at
invocation time. A script becomes executable only through a registered tool
adapter with a pinned runner, input/output schemas, and the approved execution
scope. Agent-proposed skill changes enter the existing evaluation and promotion
path. Use the current run ledger to record `retrieved`, `selected`, and
`activated`. Activation binds an actual action receipt. Paired evaluations
measure utility separately from usage.
[Evolution runtime](EVOLUTION_RUNTIME.md) · [Evolution gate](EVOLUTION_GATE.md)

## Tools through a common dispatcher

Register built-in adapters, configured MCP tools, and explicitly enabled skill
scripts behind the same interface. Each registration has an ID and version or
schema fingerprint, input schema, result schema, effect class, eligible roles,
and resource limits. Register reads, workspace writes, execution, and external
side effects separately so a model can discover exactly what it can call. Use the
existing experiment admission path for research execution. MCP adapters discover
with `tools/list` and dispatch with `tools/call`. If an MCP tool exposes no
`outputSchema`, preserve its response as an opaque tool observation in a typed
harness result and require an explicit converter before using it as a typed
research deliverable. An MCP resource selected for context is captured as a
bounded, source-identified asset view. Connector credentials stay in the host.
[MCP tools](https://modelcontextprotocol.io/specification/2026-07-28/server/tools) · [MCP resources](https://modelcontextprotocol.io/specification/2026-07-28/server/resources)

| Record | Proposed fields |
| --- | --- |
| Installed skill | `skill_id`, `package_digest`, `source_revision`, `source_uri`, `compatibility`, `requested_capabilities`, and `entrypoints` |
| Skill binding | `invocation_id`, `skill_ref`, `package_digest`, `loaded_resources`, `grant_refs`, and `action_ref` once activated |
| Tool request | The role proposes `tool_id`, `arguments`, and `purpose`. The harness binds `call_id`, `invocation_id`, `tool_fingerprint`, `input_refs`, `grant_ref`, and `deadline`. |
| Tool result | `call_id`, `status`, `effect_status`, `output_refs`, `action_ref`, and a typed `error` with `code` and `retryability` when applicable. The harness controls all receipt and effect fields. |

```mermaid
flowchart TD
    V[Research VCS checkpoint and skill lock] --> H[Harness builds scoped input]
    H --> A[Role agent]
    A --> I[Skill or tool request]
    I --> D[Dispatcher validates scope and budget]
    D --> T[Registered tool adapter]
    T --> R[Result assets and action receipt]
    R --> H
    R --> C[Coordinator chooses the next step]
```

1. A specialist requests `use_skill`, `call_tool`, `finish`, or `wait`. The
   coordinator chooses the next inter-role transition. The harness can suspend
   either loop on budget exhaustion or a pending authorization.
2. Before dispatch, validate the tool version, arguments, asset scope, role,
   grant, limits, and effect. Each capability must be within the intersection of
   project policy, task scope, and the role's grants. Include the skill's
   declared permissions when a call is made on behalf of a skill.
3. Atomically claim the call and record a running `research_action` before
   invoking the adapter. Bind a stable call ID to the invocation, tool version,
   and canonical arguments. Different arguments for the same call ID are a
   conflict. Forward the call ID as an idempotency key when supported. After a
   disconnect with an uncertain write or external effect, record the uncertainty
   and reconcile it before allowing another attempt. A changed tool schema
   needs revalidation before dispatch.
4. Validate the actual result and record bounded data or content-addressed
   output refs. Finish the action with outcome, produced assets, and usage. Link
   the terminal action from `research_run`. For experiment outputs, use
   `tool_evidence` to bind the output to an existing experiment attempt.
   Verification and promotion follow the existing scientific authority gates.
   [Research Action Ledger](RESEARCH_ACTIONS.md) · [Tool-evidence rules](https://github.com/smileformylove/XScientist/blob/main/ai_scientist/protocol/SPEC.md#21-local-research-git-binding)

The model receives a bounded result summary and references. The coordinator can
reuse a validated artifact on a new assignment. An audit can reconstruct the
bindings without reissuing a tool call. Computational replay requires the same
inputs, environment, and a tool that supports replay.

## First implementation slice

Implement the v2 assignment and outcome envelopes first. Connect one explicitly
selected local `SKILL.md` package and two native read tools for Research Object
metadata and bounded evidence excerpts. Test the path from installing and
pinning the skill through Inspector findings, criterion-level Judge results, and
the resulting Research VCS receipts. Then connect one configured read-only MCP
tool through the same dispatcher. Add write and execution adapters behind their
existing gates after receipt-based recovery works.

The first slice passes when a saved invocation can reproduce the contract,
prompt, context, skill digest, tool identity, and referenced outputs, and when
tests reject forged refs, out-of-scope calls, changed tool schemas, and duplicate
external effects. Cover a missing-evidence handoff, a tool timeout, and a skill
update that leaves already-pinned runs reproducible.
