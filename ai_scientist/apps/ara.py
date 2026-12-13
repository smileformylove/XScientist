"""CLI: fork or re-execute a node from an ARA (Agent-Native Research Artifact).

Why this exists
---------------
The whole point of ARA (see `ai_scientist/utils/ara_artifact.py`) is that a
downstream agent — human or AI — can pick any node from an exploration graph
and continue from there without decoding the PDF. This script is the concrete
"fork" and "verify" verbs.

Sub-commands
------------
- ``inspect``  — pretty-print a node's summary (metrics, plots, buggy flag).
- ``exec``     — re-execute the node's ``code.py`` in a subprocess and emit a
                 verify report comparing the fresh metric to the recorded one.
- ``fork``     — copy the node's bundle into a fresh directory that a new
                 tree search can seed from. Optionally snapshot the current
                 interpreter's package list into ``env/requirements.freeze``.
- ``freeze``   — snapshot ``pip freeze`` into the ARA's ``env/`` directory.
- ``diff``     — structural diff of two ARAs: manifest hashes, node set
                 delta, per-node hash-change categorisation, pipeline
                 artifacts, prompt overlap.
- ``log``      — commit-log view: manifest revision chain (from
                 manifest.history.jsonl) plus provenance ancestry walk.
- ``refs``     — git-style local refs stored under ``<ara>/refs/``.

Inspection commands are read-only. Explicit lifecycle commands (`pin`,
`verify`, `gc`) may add caller-local refs, reports, plans, or quarantine
records; `fork`, `bundle`, and `compact` write only to caller-supplied
destinations.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ai_scientist.utils.ara_paths import (
    resolve_node_directory,
    resolve_node_file,
    resolve_node_paths,
    validate_node_id,
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_json(path: Path) -> Any | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _load_strict_json(path: Path) -> Any:
    """Load trust-boundary JSON while rejecting duplicates and NaN/Infinity."""

    def reject_duplicate_pairs(pairs):
        parsed: dict[str, Any] = {}
        for key, value in pairs:
            if key in parsed:
                raise ValueError("duplicate JSON key")
            parsed[key] = value
        return parsed

    def reject_constant(value: str):
        raise ValueError("non-finite JSON number")

    try:
        return json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=reject_duplicate_pairs,
            parse_constant=reject_constant,
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"invalid strict JSON: {path.name}") from exc


def _safe_int(value: Any, default: int = 0) -> int:
    """Coerce ``value`` to int; return ``default`` on TypeError/ValueError.

    Manifests can be hand-edited or produced by older codepaths where
    ``counts.nodes`` / ``counts.edges`` may end up as strings or other
    non-numeric junk. ``int("foo")`` would crash describe/list; this
    helper keeps the CLI resilient without silently masking real bugs
    (a wrong-but-numeric value still round-trips faithfully).
    """
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _resolve_ara_root(raw: str) -> Path:
    """Accept either the ARA directory or its manifest.json."""
    path = Path(raw).expanduser().resolve()
    if path.is_file() and path.name == "manifest.json":
        return path.parent
    if path.is_dir() and (path / "manifest.json").exists():
        return path
    raise SystemExit("ARA not found or missing manifest.json at the provided path")


def _load_node(ara_root: Path, node_id: str) -> tuple[dict[str, Any], Path]:
    try:
        node_dir, _, _ = resolve_node_paths(ara_root, node_id)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if not node_dir.exists():
        raise SystemExit(f"Node {node_id} not found under nodes/")
    try:
        graph = _load_strict_json(ara_root / "exploration_graph.json")
    except ValueError as exc:
        raise SystemExit(f"Invalid exploration_graph.json: {exc}") from exc
    if not isinstance(graph, dict):
        raise SystemExit("Invalid exploration_graph.json: expected an object")
    meta: dict[str, Any] = {}
    for node in graph.get("nodes") or []:
        if isinstance(node, dict) and node.get("id") == node_id:
            meta = node
            break
    if not meta:
        raise SystemExit(f"Node {node_id} is not indexed by exploration_graph.json")
    return meta, node_dir


def _node_relationships(
    graph: dict[str, Any], node_id: str
) -> tuple[list[str], list[str]]:
    """Return parents/children from canonical edges with legacy fallbacks."""

    parents: list[str] = []
    children: list[str] = []
    for edge in graph.get("edges") or []:
        if not isinstance(edge, dict):
            continue
        parent = str(edge.get("parent") or "").strip()
        child = str(edge.get("child") or "").strip()
        if child == node_id and parent and parent not in parents:
            parents.append(parent)
        if parent == node_id and child and child not in children:
            children.append(child)
    if graph.get("topology_encoding") != "edges":
        for node in graph.get("nodes") or []:
            if not isinstance(node, dict) or str(node.get("id") or "") != node_id:
                continue
            parent = str(node.get("parent_id") or "").strip()
            if parent and parent not in parents:
                parents.append(parent)
            for child_value in node.get("children") or []:
                child = str(child_value or "").strip()
                if child and child not in children:
                    children.append(child)
            break
    return parents, children


def _parse_metric_from_stdout(stdout: str) -> dict[str, Any]:
    """CLI-side shim — the real implementation lives in
    ``ai_scientist.utils.ara_metric_parser``.
    """
    from ai_scientist.utils.ara_metric_parser import parse_metric_from_stdout

    return parse_metric_from_stdout(stdout)


def _compare_metrics(
    recorded: Any, fresh: dict[str, Any], tolerance: float
) -> dict[str, Any]:
    """CLI-side shim — see ``ai_scientist.utils.ara_metric_parser``."""
    from ai_scientist.utils.ara_metric_parser import compare_metrics

    return compare_metrics(recorded, fresh, tolerance)


def _write_verify_report(ara_root: Path, node_id: str, report: dict[str, Any]) -> Path:
    from ai_scientist.utils.ara_reexec import (
        persist_reexec_verdict,
        write_unique_json_report,
    )

    verify_dir = ara_root / "verify"
    compact = persist_reexec_verdict(ara_root, report)
    path = write_unique_json_report(verify_dir, node_id, compact)
    try:
        from ai_scientist.utils.ara_catalog import rebuild_semantic_catalog

        rebuild_semantic_catalog(ara_root)
    except Exception:
        pass
    return path


# ----------------------------------------------------------------------------
# Sub-commands
# ----------------------------------------------------------------------------


def cmd_inspect(args: argparse.Namespace) -> int:
    ara_root = _resolve_ara_root(args.ara)
    meta, node_dir = _load_node(ara_root, args.node_id)
    graph = _load_json(ara_root / "exploration_graph.json") or {}
    parents, _ = _node_relationships(graph, args.node_id)
    metrics_path = resolve_node_file(node_dir, "metrics.json")
    code_path = resolve_node_file(node_dir, "code.py")
    term_path = resolve_node_file(node_dir, "term_out.log")
    metrics = _load_json(metrics_path) or {}
    print(f"# Node {args.node_id}")
    print("ARA root:      .")
    print(f"Node dir:      {node_dir.relative_to(ara_root).as_posix()}")
    print(f"Step:          {meta.get('step')}")
    print(f"Stage:         {meta.get('stage')}")
    print(f"Buggy:         {meta.get('is_buggy')}")
    print(f"Parent:        {parents[0] if parents else None}")
    print(f"Metric:        {metrics.get('metric')}")
    print(f"Analysis:      {(metrics.get('analysis') or '').strip()[:400]}")
    if code_path.exists():
        print(f"Code size:     {code_path.stat().st_size} bytes")
    if term_path.exists():
        print(f"Term out size: {term_path.stat().st_size} bytes")
    return 0


def cmd_exec(args: argparse.Namespace) -> int:
    from ai_scientist.utils.ara_reexec import reexec_node, validate_reexec_options
    from ai_scientist.utils.privacy import redact_sensitive_text

    ara_root = _resolve_ara_root(args.ara)
    meta, node_dir = _load_node(ara_root, args.node_id)
    try:
        validate_reexec_options(timeout=args.timeout, tolerance=args.tolerance)
    except ValueError as exc:
        print(f"[ara-fork] refused: {exc}", file=sys.stderr)
        return 9
    context_pack_ref = None
    context_error = None
    try:
        from ai_scientist.utils.ara_context import (
            compile_context_pack,
            persist_context_pack,
        )

        context_pack = compile_context_pack(
            ara_root,
            intent="reproduce",
            node_id=args.node_id,
            budget_tokens=4000,
        )
        context_pack_ref = persist_context_pack(
            ara_root,
            context_pack,
            consumer="reproduce_agent",
        )
        if context_pack.get("blockers"):
            context_error = "; ".join(str(item) for item in context_pack["blockers"])
    except (
        Exception
    ) as exc:  # Legacy ARAs remain executable; the report exposes the gap.
        context_error = redact_sensitive_text(str(exc))
    code_path = resolve_node_file(node_dir, "code.py")
    if not code_path.exists():
        print(
            f"Node {args.node_id} has no code.py — nothing to execute.", file=sys.stderr
        )
        return 3

    try:
        report = reexec_node(
            ara_root,
            args.node_id,
            python=args.python,
            cwd=args.cwd,
            timeout=args.timeout,
            tolerance=args.tolerance,
        )
    except ValueError as exc:
        print(f"[ara-fork] refused: {exc}", file=sys.stderr)
        return 9
    report["schema"] = "ara.verify.v1"
    report["timeout_seconds"] = args.timeout
    report["context_pack_ref"] = context_pack_ref
    report["context_error"] = context_error
    report_path = _write_verify_report(ara_root, args.node_id, report)
    print(
        "[ara-fork] verify report: " f"{report_path.relative_to(ara_root).as_posix()}"
    )
    print(
        f"[ara-fork] returncode={report['returncode']} "
        f"timed_out={report['timed_out']} comparison={report['comparison']}"
    )
    if report["timed_out"]:
        return 4
    if report["returncode"] != 0 and not args.allow_nonzero:
        return 5
    if report["input_integrity"]["status"] != "clean":
        return 7
    comparison = report["comparison"]
    if comparison.get("status") != "compared":
        return 6
    if comparison.get("within_tolerance") is False and not args.allow_metric_drift:
        return 6
    return 0


def cmd_fork(args: argparse.Namespace) -> int:
    """Fork a node into a *new, valid ARA* rooted at ``--dest``.

    Design (see ai_scientist/protocol/SPEC.md §7.1): the fork target is
    itself a conformant ARA — one node, its own manifest, its own
    single-entry exploration_graph, and provenance pointing back at the
    parent's ``content_hash``. This means:

      1. `validate_ara(dest)` passes (unlike the older 'copy parent + node/'
         layout that used to fail conformance).
      2. `run_ara_fork.py fork` can be called on the *fork* to make a
         grand-fork — the provenance chain is recursive without special code.
      3. Downstream tools that only speak ARA don't need to learn a second
         "fork layout".
    """
    from ai_scientist.protocol import (
        NODE_IDENTITY_PROFILE,
        PROTOCOL_VERSION,
        hash_node_payload,
    )
    from ai_scientist.utils.deterministic_evaluator import evaluation_hash_binding

    ara_root = _resolve_ara_root(args.ara)
    meta, node_dir = _load_node(ara_root, args.node_id)
    dest = Path(args.dest).expanduser().resolve()
    if dest.exists() and any(dest.iterdir()) and not args.force:
        print(
            f"Destination {dest} not empty (pass --force to overwrite)", file=sys.stderr
        )
        return 2
    dest.mkdir(parents=True, exist_ok=True)

    # 1. Copy the node bundle into <dest>/nodes/<node_id>/ (canonical ARA layout).
    try:
        dest_nodes_dir = resolve_node_directory(dest, args.node_id)
    except ValueError as exc:
        print(f"[ara-fork] refused destination: {exc}", file=sys.stderr)
        return 2
    shutil.copytree(node_dir, dest_nodes_dir, dirs_exist_ok=True)

    # 2. Compute / re-use content hash. If the parent had one, keep it; else
    #    reconstruct from code+metric so the fork is still content-addressable.
    parent_metrics_path = resolve_node_file(node_dir, "metrics.json")
    parent_code_path = resolve_node_file(node_dir, "code.py")
    parent_metrics = _load_json(parent_metrics_path) or {}
    parent_hash = (
        parent_metrics.get("content_hash") if isinstance(parent_metrics, dict) else None
    )
    parent_code = (
        parent_code_path.read_text(encoding="utf-8")
        if parent_code_path.exists()
        else ""
    )
    parent_metric = (
        parent_metrics.get("metric") if isinstance(parent_metrics, dict) else None
    )
    evaluation_binding = evaluation_hash_binding(
        parent_metrics.get("evaluation_report")
        if isinstance(parent_metrics, dict)
        else None
    )
    if not parent_hash:
        try:
            parent_hash = hash_node_payload(
                code=parent_code,
                metric=parent_metric,
                extras=(
                    {"evaluation": evaluation_binding} if evaluation_binding else None
                ),
            )
        except Exception:  # pragma: no cover - defensive
            parent_hash = None

    # The fork node carries is_seed_node=True, so its OWN content_hash must be
    # computed with is_seed=True to agree with the declared role. The parent's
    # hash is still recorded in provenance (source_content_hash /
    # parent_content_hash) as a REFERENCE to the parent — those stay pointing
    # at the parent's original hash.
    try:
        fork_hash = hash_node_payload(
            code=parent_code,
            metric=parent_metric,
            extras={"evaluation": evaluation_binding} if evaluation_binding else None,
            is_seed=True,
        )
    except Exception:  # pragma: no cover - defensive
        fork_hash = parent_hash

    # Rewrite the copied metrics.json so its content_hash matches the fork's
    # declared seed role (the copytree above left the parent's hash in place).
    # We must also refresh content_hash_inputs — the fork_hash was computed
    # with is_seed=True, so the declared inputs need to advertise 'seed' or
    # anyone re-hashing per those inputs gets a different digest (drift).
    if isinstance(parent_metrics, dict) and fork_hash:
        fork_metrics = dict(parent_metrics)
        fork_metrics["content_hash"] = fork_hash
        fork_metrics["identity_profile"] = NODE_IDENTITY_PROFILE
        fork_metrics["execution_identity"] = {}
        fork_metrics["content_hash_inputs"] = [
            "code",
            "metric",
            *(["evaluation"] if evaluation_binding else []),
            "seed",
        ]
        (dest_nodes_dir / "metrics.json").write_text(
            json.dumps(fork_metrics, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )

    parent_manifest = _load_json(ara_root / "manifest.json") or {}
    parent_graph = _load_json(ara_root / "exploration_graph.json") or {}
    parent_node_entry: dict[str, Any] = {}
    for node in parent_graph.get("nodes") or []:
        if isinstance(node, dict) and node.get("id") == args.node_id:
            parent_node_entry = node
            break

    # 3. Emit a single-node exploration_graph for the fork.
    from ai_scientist.utils.ara_graph import (
        graph_with_dag_metadata,
        write_exploration_graph_visualization,
    )

    now_iso = _now_iso()
    from ai_scientist.utils.privacy import (
        redact_sensitive_payload,
        relative_path_reference,
    )

    graph_payload = redact_sensitive_payload(
        graph_with_dag_metadata(
            {
                "schema_version": PROTOCOL_VERSION,
                "protocol_kind": "exploration_graph",
                "generated_at": now_iso,
                "nodes": [
                    {
                        "id": args.node_id,
                        "content_hash": fork_hash,
                        "identity_profile": NODE_IDENTITY_PROFILE,
                        "execution_identity": {},
                        # Match the metrics.json declaration above so ara_diff's
                        # category-flip logic can index the fork's inputs, and so the
                        # fork's node entry matches the schema shape enforced by
                        # export_ara. SEED nodes typically bypass the LLM entirely,
                        # so llm_call_refs defaults to [] — the parent's refs are
                        # part of the *parent's* identity, not the fork's. If a
                        # future fork variant wants to inherit refs, it should add
                        # 'llm_calls' back into content_hash_inputs at the same time.
                        "content_hash_inputs": [
                            "code",
                            "metric",
                            *(["evaluation"] if evaluation_binding else []),
                            "seed",
                        ],
                        "llm_call_refs": [],
                        "context_pack_refs": [],
                        "stage": parent_node_entry.get("stage") or "forked",
                        "step": 0,
                        "parent_id": None,
                        "children": [],
                        "is_buggy": parent_node_entry.get("is_buggy"),
                        "is_seed_node": True,
                        "is_seed_agg_node": False,
                        "metric": parent_node_entry.get("metric")
                        or parent_metrics.get("metric"),
                        "metric_provenance": parent_metrics.get("metric_provenance")
                        or "unavailable",
                        "evaluation_report": parent_metrics.get("evaluation_report"),
                        "plan_excerpt": (parent_node_entry.get("plan_excerpt") or "")[
                            :400
                        ],
                        "exp_results_dir": None,
                        "ctime": parent_node_entry.get("ctime"),
                        "artifacts_dir": f"nodes/{args.node_id}",
                    }
                ],
                "edges": [],
                "source_journals": [],
                "counts": {
                    "nodes": 1,
                    "edges": 0,
                    "buggy": 1 if parent_node_entry.get("is_buggy") else 0,
                },
            }
        )
    )
    (dest / "exploration_graph.json").write_text(
        json.dumps(graph_payload, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    graph_visualization_refs = write_exploration_graph_visualization(
        dest, graph_payload
    )

    # 4. Emit the fork's own manifest — a fully conformant ARA manifest.
    provenance = {
        "parent_ara_root": relative_path_reference(ara_root, base=dest),
        "parent_node_id": args.node_id,
        "parent_content_hash": parent_hash,
    }
    parent_idea = parent_manifest.get("idea") or {}
    fork_manifest = {
        "schema_version": PROTOCOL_VERSION,
        "protocol_kind": "manifest",
        "portability_profile": "ara.portable.v1",
        "conformance_profile": "ara.conformance.v1",
        "created_at": now_iso,
        "source_exp_dir": relative_path_reference(node_dir, base=dest),
        "project_dir": "..",
        "idea": {
            "name": f"fork_of_{parent_idea.get('name') or 'unknown'}_at_{args.node_id}",
            "title": parent_idea.get("title"),
            "raw": {"forked_from": provenance},
        },
        "counts": {
            "nodes": 1,
            "edges": 0,
            "buggy_nodes": 1 if parent_node_entry.get("is_buggy") else 0,
            "journals": 0,
            "claims": 0,
        },
        "references": {
            "exploration_graph_visualization": graph_visualization_refs,
        },
        "missing": [
            "no source journals (fork is a synthetic single-node ARA)",
            "no env/ snapshot (call `run_ara_fork.py freeze` after seeding)",
        ],
        "capabilities": {
            "inspect": "complete",
            "fork": "complete" if bool(parent_code.strip()) else "unavailable",
            "reproduce": "partial",
            "audit": "partial",
            "context": "complete",
        },
        "omissions": [
            {
                "kind": "environment",
                "reason": "fork has no frozen environment snapshot",
                "affects": ["reproduce", "audit"],
            }
        ],
        "provenance": provenance,
    }
    fork_manifest = redact_sensitive_payload(fork_manifest)
    (dest / "manifest.json").write_text(
        json.dumps(fork_manifest, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )

    # Anchor the fork's manifest under the immutability layer (SPEC §7.2) —
    # forks are commit-like, so they need the same lock export_ara writes.
    from ai_scientist.utils.ara_manifest_lock import write_manifest_lock

    write_manifest_lock(dest, fork_manifest)

    # 5. Small compat file — `ara_seed.py` still looks for `fork.json` to
    #    disambiguate fork dirs from arbitrary ARAs. Keep the schema tag but
    #    make its payload minimal (real data lives in `manifest.provenance`).
    fork_meta = {
        "schema": "ara.fork.v1",
        "created_at": now_iso,
        "source_ara": relative_path_reference(ara_root, base=dest),
        "source_node_id": args.node_id,
        "source_content_hash": parent_hash,
        "provenance_hint": provenance,
        "notes": (
            "This directory is itself a conformant ARA (see manifest.json). "
            "`fork.json` is a legacy marker so `ara_seed.py` can tell forks "
            "apart from other ARAs. All authoritative data lives in "
            "`manifest.json` / `exploration_graph.json`."
        ),
    }
    (dest / "fork.json").write_text(
        json.dumps(redact_sensitive_payload(fork_meta), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    try:
        from ai_scientist.utils.ara_catalog import rebuild_semantic_catalog

        rebuild_semantic_catalog(dest)
    except Exception as exc:
        print(
            f"[ara-fork] warning: semantic catalog unavailable: {exc}", file=sys.stderr
        )
    print(f"[ara-fork] forked node {args.node_id} into {dest}")
    return 0


# ---------------------------------------------------------------------------
# diff / log / refs — added in Phase 2 (git-style verbs over ARAs).
#
# These commands are all read-only w.r.t. the source ARAs (refs writes to
# <ara>/refs/, which is caller-local and not part of the content-addressed
# state of the ARA). The heavy lifting lives in ai_scientist.utils.ara_diff,
# ara_log, ara_refs — this file is thin CLI glue.
# ---------------------------------------------------------------------------


def cmd_diff(args: argparse.Namespace) -> int:
    from ai_scientist.utils.ara_diff import diff_ara

    ara_a = _resolve_ara_root(args.ara)
    ara_b = _resolve_ara_root(args.other)
    result = diff_ara(ara_a, ara_b)
    lists = ("nodes_added", "nodes_removed", "nodes_hash_changed")

    # --stat is a whole-ARA one-liner (or single JSON object). It intentionally
    # bypasses --only-node / --limit-nodes — those slice per-node output that
    # --stat doesn't emit. Bailing out here also means the pre-truncation
    # counts we display are the raw diff counts, exactly what a CI dashboard
    # cell wants to render.
    if args.stat:
        return _emit_diff_stat(result, args)

    # --only-node narrows the per-node lists; manifest/references stay aggregate.
    if args.only_node:
        matched = False
        for name in lists:
            kept = [n for n in getattr(result, name) if n.id == args.only_node]
            matched = matched or bool(kept)
            setattr(result, name, kept)
        if not matched:
            print(f"node {args.only_node} not present in either side", file=sys.stderr)
            return 3

    # Snapshot pre-truncation counts so the summary line stays honest.
    summary_counts = {
        k: len(getattr(result, n))
        for k, n in zip(("added", "removed", "changed"), lists)
    }
    truncated = {"added": 0, "removed": 0, "changed": 0}
    if args.limit_nodes is not None and args.limit_nodes >= 0:
        n = args.limit_nodes
        for key, name in zip(("added", "removed", "changed"), lists):
            lst = getattr(result, name)
            if len(lst) > n:
                truncated[key] = len(lst) - n
                setattr(result, name, lst[:n])

    if args.json:
        payload = result.to_dict()
        if any(truncated.values()):
            payload["truncated"] = truncated
        print(json.dumps(payload, indent=2, ensure_ascii=False, default=str))
        return 0

    _render_diff(result, summary_counts=summary_counts, truncated=truncated)
    # Non-zero when there's any material difference — makes it usable in CI.
    if result.manifest.hash_equal and not (
        summary_counts["added"]
        or summary_counts["removed"]
        or summary_counts["changed"]
        or result.references.seed_changed
        or result.references.pipeline_added
        or result.references.pipeline_removed
        or result.references.pipeline_hash_changed
    ):
        return 0
    return 1 if args.exit_code_on_diff else 0


def _emit_diff_stat(result, args: argparse.Namespace) -> int:  # ARADiff
    """One-line (or one JSON object) whole-ARA summary for scripts / CI.

    Text grammar (all lowercase, single spaces):
      ``nodes: +A -R ~C prompts: shared=S only_a=X only_b=Y \
seed_ref_changed=(yes|no) pipeline_changed=N``

    Exit code mirrors the long-form diff: rc=1 when ``--exit-code-on-diff``
    is set AND any node/prompt/reference movement is present; else rc=0.
    """
    added = len(result.nodes_added)
    removed = len(result.nodes_removed)
    changed = len(result.nodes_hash_changed)
    r = result.references
    pipeline_changed = (
        len(r.pipeline_added) + len(r.pipeline_removed) + len(r.pipeline_hash_changed)
    )
    seed_ref_changed = bool(r.seed_changed)
    p = result.prompts

    if args.json:
        print(
            json.dumps(
                {
                    "added": added,
                    "removed": removed,
                    "changed": changed,
                    "prompts_shared": p.shared,
                    "prompts_only_a": p.only_in_a,
                    "prompts_only_b": p.only_in_b,
                    "seed_ref_changed": seed_ref_changed,
                    "pipeline_changed": pipeline_changed,
                },
                ensure_ascii=False,
            )
        )
    else:
        print(
            f"nodes: +{added} -{removed} ~{changed} "
            f"prompts: shared={p.shared} only_a={p.only_in_a} only_b={p.only_in_b} "
            f"seed_ref_changed={'yes' if seed_ref_changed else 'no'} "
            f"pipeline_changed={pipeline_changed}"
        )

    # Manifest-only drift (timestamps etc.) is intentionally NOT surfaced by
    # the one-liner, so it must not trip --exit-code-on-diff either.
    material = bool(added or removed or changed or seed_ref_changed or pipeline_changed)
    return 1 if args.exit_code_on_diff and material else 0


def cmd_log(args: argparse.Namespace) -> int:
    from ai_scientist.utils.ara_log import ara_log, walk_node_ancestry

    ara_root = _resolve_ara_root(args.ara)

    # --node narrows to a single node's in-ARA ancestry (leaf → root).
    # This is the "git log for THIS node" verb, complementing
    # `diff --only-node` and `inspect --node-id`.
    if args.node:
        try:
            chain = walk_node_ancestry(ara_root, args.node)
        except KeyError:
            print(
                f"node {args.node} not present in exploration_graph.json",
                file=sys.stderr,
            )
            return 3
        if args.json:
            print(json.dumps(chain, indent=2, ensure_ascii=False, default=str))
            return 0
        _render_node_ancestry(ara_root, args.node, chain)
        return 0

    log = ara_log(ara_root)
    if args.json:
        print(json.dumps(log.to_dict(), indent=2, ensure_ascii=False, default=str))
        return 0
    _render_log(log)
    return 0


def cmd_verify_lock(args: argparse.Namespace) -> int:
    """Check whether manifest.json still matches its manifest.lock chain.

    This is the headline promise of the immutability layer
    (:mod:`ai_scientist.utils.ara_manifest_lock`): downstream agents who
    trust the ARA's top-level pointer can prove it hasn't been silently
    edited outside the append-only revision API. Exit codes are shaped so
    CI can gate on tampering: ``rc=0`` for ``clean``/``revised``,
    ``rc=2`` for ``tampered`` (real integrity breach), ``rc=3`` for
    ``unlocked`` (missing lock — can't judge). The report itself is
    always printed so the caller can diagnose.

    ``--all --project <path>`` sweeps every ARA under ``<path>/ara/`` and
    aggregates state — tampered wins over unlocked in the exit code.
    """
    from ai_scientist.utils.ara_manifest_lock import verify_manifest_lock

    if args.project:
        # --project without --all is rejected loudly so sweep intent stays explicit.
        if not args.all:
            print("[verify-lock] --project requires --all", file=sys.stderr)
            return 2
        return _verify_lock_all(Path(args.project).expanduser().resolve(), args)

    ara_root = _resolve_ara_root(args.ara)
    report = verify_manifest_lock(ara_root)

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False, default=str))
    else:
        print(f"# verify-lock  {ara_root}")
        print(f"  state:          {report.get('state')}")
        print(f"  base_hash:      {report.get('base_hash')}")
        print(f"  current_hash:   {report.get('current_hash')}")
        print(f"  revision_count: {report.get('revision_count')}")
        print(f"  detail:         {report.get('detail')}")

    state = report.get("state")
    if state in ("clean", "revised"):
        return 0
    if state == "tampered":
        return 2
    return 3  # unlocked / anything else — mirror `refs --get` missing semantics


def _verify_lock_all(project_dir: Path, args: argparse.Namespace) -> int:
    """Sweep <project_dir>/ara/ and aggregate lock state.

    rc rule: tampered (2) > unlocked (3) > pass (0). Empty projects pass.
    """
    from ai_scientist.utils.ara_artifact import ara_root_for_project
    from ai_scientist.utils.ara_manifest_lock import verify_manifest_lock

    ara_base = ara_root_for_project(str(project_dir))
    entries: list[dict[str, Any]] = []
    if ara_base.exists():
        for sub in sorted(ara_base.iterdir()):
            if sub.is_dir() and (sub / "manifest.json").exists():
                r = verify_manifest_lock(sub)
                entries.append(
                    {
                        "ara_root": str(sub),
                        "state": r.get("state"),
                        "revision_count": r.get("revision_count"),
                        "manifest_hash": r.get("base_hash"),
                        "detail": r.get("detail"),
                    }
                )
    if not entries:
        if args.json:
            print("[]")
        print(f"(no ARAs found under {ara_base})", file=sys.stderr)
        return 0
    if args.json:
        print(json.dumps(entries, indent=2, ensure_ascii=False, default=str))
    else:
        print(f"{'STATE':<10} {'REVS':<5} {'HASH_PREFIX':<24} PATH")
        for e in entries:
            locked = e["state"] in ("clean", "revised")
            revs = str(e["revision_count"]) if locked else "-"
            h = _short_hash(e["manifest_hash"]) if locked else "-"
            print(
                f"{e['state'] or '?':<10} {revs:<5} {h:<24} {Path(e['ara_root']).name}"
            )
    if any(e["state"] == "tampered" for e in entries):
        return 2
    if any(e["state"] == "unlocked" for e in entries):
        return 3
    return 0


def cmd_history(args: argparse.Namespace) -> int:
    """Render the manifest revision chain (lock + manifest.history.jsonl).

    Row 0 is synthesised from ``manifest.lock`` — the immutability
    anchor written at export time. Subsequent rows are streamed straight
    from ``manifest.history.jsonl`` in order. Exit codes mirror
    ``verify-lock``: rc=0 when the lock exists (even with zero
    revisions), rc=3 when it doesn't.
    """
    from ai_scientist.utils.ara_manifest_lock import (
        MANIFEST_HISTORY_NAME,
        MANIFEST_LOCK_NAME,
    )

    ara_root = _resolve_ara_root(args.ara)
    lock_path = ara_root / MANIFEST_LOCK_NAME
    if not lock_path.exists():
        print(
            f"[ara-history] {ara_root} is unlocked (no {MANIFEST_LOCK_NAME})",
            file=sys.stderr,
        )
        return 3

    lock = _load_json(lock_path) or {}
    history_path = ara_root / MANIFEST_HISTORY_NAME
    revisions: list[dict[str, Any]] = []
    if history_path.exists():
        try:
            for line in history_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    revisions.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        except OSError:
            revisions = []

    if args.limit is not None and args.limit >= 0:
        revisions = revisions[-args.limit :] if args.limit else []

    rows: list[dict[str, Any]] = [
        {
            "revision": 0,
            "ts": lock.get("created_at"),
            "base_hash": None,
            "new_hash": lock.get("manifest_hash"),
            "producer": None,
            "reason": "(initial export)",
            "changed_fields": [],
        }
    ]
    for r in revisions:
        rows.append(
            {
                "revision": r.get("revision"),
                "ts": r.get("ts"),
                "base_hash": r.get("base_hash"),
                "new_hash": r.get("new_hash"),
                "producer": r.get("producer"),
                "reason": r.get("reason"),
                "changed_fields": r.get("changed_fields") or [],
            }
        )

    if args.json:
        print(json.dumps(rows, indent=2, ensure_ascii=False, default=str))
        return 0

    _render_history(rows)
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    """Dump a single node's full metadata as JSON to stdout.

    Machine-readable complement to ``inspect`` — every field a
    downstream script might want (hash inputs, llm refs, code, tail of
    term_out) in one shot, so pipelines don't have to xargs six files.

    Exit codes mirror ``log --node`` / ``diff --only-node`` / ``refs
    --get``: rc=3 when the requested node id is not present.
    """
    ara_root = _resolve_ara_root(args.ara)
    graph = _load_json(ara_root / "exploration_graph.json") or {}
    meta: dict[str, Any] = {}
    for node in graph.get("nodes") or []:
        if isinstance(node, dict) and node.get("id") == args.node:
            meta = node
            break
    try:
        node_dir = resolve_node_directory(ara_root, args.node)
        metrics_path = resolve_node_file(node_dir, "metrics.json")
        plots_path = resolve_node_file(node_dir, "plots.json")
        code_path = resolve_node_file(node_dir, "code.py")
        term_path = resolve_node_file(node_dir, "term_out.log")
    except ValueError as exc:
        print(f"[ara-show] refused: {exc}", file=sys.stderr)
        return 3
    if not meta and not node_dir.exists():
        print(f"[ara-show] node {args.node} not found in {ara_root}", file=sys.stderr)
        return 3

    metrics = _load_json(metrics_path) or {}
    plots = _load_json(plots_path) or {}
    parents, children = _node_relationships(graph, args.node)

    code_text: str | None = None
    if code_path.exists():
        try:
            code_text = code_path.read_text(encoding="utf-8")
        except OSError:
            code_text = None

    term_tail: str | None = None
    term_size = 0
    if term_path.exists():
        try:
            term_size = term_path.stat().st_size
            raw = term_path.read_bytes()
            tail = (
                raw
                if args.term_tail is None
                else raw[-args.term_tail :] if args.term_tail > 0 else b""
            )
            term_tail = tail.decode("utf-8", errors="replace")
        except OSError:
            term_tail = None
            term_size = 0

    payload = {
        "id": args.node,
        "content_hash": meta.get("content_hash") or metrics.get("content_hash"),
        "content_hash_inputs": (
            meta.get("content_hash_inputs") or metrics.get("content_hash_inputs") or []
        ),
        "llm_call_refs": meta.get("llm_call_refs") or [],
        "is_buggy": meta.get("is_buggy"),
        "is_seed_node": meta.get("is_seed_node"),
        "step": meta.get("step"),
        "parent_id": parents[0] if parents else None,
        "parent_ids": parents,
        "children": children,
        "metric": (
            metrics.get("metric")
            if metrics.get("metric") is not None
            else meta.get("metric")
        ),
        "analysis": metrics.get("analysis"),
        "exec_time": metrics.get("exec_time"),
        "exc_type": metrics.get("exc_type"),
        "code": code_text,
        "term_out_tail": term_tail,
        "term_out_size": term_size,
        "plots": plots.get("plots") or plots.get("plot_paths") or [],
        "plots_generated": plots.get("plots_generated"),
        "vlm_feedback_summary": plots.get("vlm_feedback_summary") or [],
    }
    if getattr(args, "terse", False):
        # Shape-only view — drop the two large text blobs while keeping every
        # other field (including term_out_size) so callers can still see how
        # big term_out was without paging through the bytes.
        payload.pop("code", None)
        payload.pop("term_out_tail", None)
    print(json.dumps(payload, indent=2, ensure_ascii=False, default=str))
    return 0


def cmd_hash_check(args: argparse.Namespace) -> int:
    """Node-level integrity check: recompute each node's content_hash from disk.

    Complements ``verify-lock`` (manifest-level) with per-node coverage — the
    manifest lock protects the pointer to the graph, but individual node
    payloads (``nodes/<id>/code.py`` and ``metrics.json``) live outside the
    hash chain. This verb rehashes each node from its on-disk inputs using
    the exact same binding rule ``export_ara`` used at write time
    (``ai_scientist/utils/ara_artifact.py::_export_nodes_from_journal``) and
    reports drift.

    States:
      * ``clean``         — stored hash matches recompute.
      * ``drift``         — stored hash present but differs from recompute
                            (tampering / silent edit signal).
      * ``missing_code``  — stored hash present but ``code.py`` absent
                            (data loss — cannot recompute).
      * ``unhashed``      — no stored hash on the graph entry (legacy /
                            partial export; not a failure).

    Exit codes (drift beats missing_code so tampering wins in CI):
      * rc=0 all clean (unhashed nodes allowed)
      * rc=1 any drift
      * rc=2 any missing_code (and no drift)

    ``--all --project <path>`` sweeps every ARA under ``<path>/ara/`` and
    aggregates counts + state per ARA — drift beats missing_code in the rc.
    """
    if args.project:
        # --project without --all is rejected loudly so sweep intent stays explicit.
        if not args.all:
            print("[hash-check] --project requires --all", file=sys.stderr)
            return 2
        return _hash_check_all(Path(args.project).expanduser().resolve(), args)

    ara_root = _resolve_ara_root(args.ara)
    entries = _hash_check_ara(ara_root)
    if args.json:
        print(json.dumps(entries, indent=2, ensure_ascii=False, default=str))
    else:
        _render_hash_check(entries)
    if any(e["state"] == "drift" for e in entries):
        return 1
    if any(e["state"] == "missing_code" for e in entries):
        return 2
    return 0


def _canonical_object_hash(payload: dict[str, Any]) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


def _hash_check_ara(ara_root: Path) -> list[dict[str, Any]]:
    """Recompute each node's content_hash from disk and return per-node states.

    Shared between single-ARA ``hash-check --ara`` and the ``--all --project``
    sweep — keeps the classification rules in exactly one place.
    """
    from ai_scientist.protocol import (
        LEGACY_NODE_IDENTITY_PROFILE,
        hash_node_payload,
    )
    from ai_scientist.utils.deterministic_evaluator import evaluation_hash_binding
    from ai_scientist.utils.ara_artifact import verify_ara_authority_attempts

    graph = _load_json(ara_root / "exploration_graph.json") or {}
    entries: list[dict[str, Any]] = []
    authority_verification = verify_ara_authority_attempts(ara_root, graph=graph)
    if authority_verification.get("applicable"):
        graph_authority_ref = graph.get("authority_attempts")
        stored_authority_hash = (
            graph_authority_ref.get("content_hash")
            if isinstance(graph_authority_ref, dict)
            else None
        )
        entries.append(
            {
                "node_id": "@authority-attempts",
                "state": ("clean" if authority_verification.get("valid") else "drift"),
                "stored_hash": stored_authority_hash,
                "computed_hash": authority_verification.get("content_hash"),
                **(
                    {
                        "notes": "; ".join(
                            str(item)
                            for item in authority_verification.get("errors") or []
                        )
                    }
                    if authority_verification.get("errors")
                    else {}
                ),
            }
        )

    for node in graph.get("nodes") or []:
        if not isinstance(node, dict):
            continue
        stored_hash = node.get("content_hash")
        try:
            node_id = validate_node_id(node.get("id"))
            node_dir, code_path, metrics_path = resolve_node_paths(ara_root, node_id)
        except ValueError as exc:
            entries.append(
                {
                    "node_id": node.get("id"),
                    "state": "unsafe_path",
                    "stored_hash": stored_hash,
                    "computed_hash": None,
                    "notes": str(exc),
                }
            )
            continue
        metrics = _load_json(metrics_path) or {}

        # Mirror _export_nodes_from_journal's binding logic exactly.
        llm_refs_raw = node.get("llm_call_refs") or []
        llm_refs = [str(r) for r in llm_refs_raw if r]
        context_refs_raw = node.get("context_pack_refs") or []
        context_refs = [str(r) for r in context_refs_raw if r]
        identity_profile = str(
            node.get("identity_profile")
            or (metrics.get("identity_profile") if isinstance(metrics, dict) else "")
            or LEGACY_NODE_IDENTITY_PROFILE
        )
        execution_identity = (
            node.get("execution_identity")
            or (
                metrics.get("execution_identity") if isinstance(metrics, dict) else None
            )
            or None
        )
        is_seed = bool(node.get("is_seed_node"))
        metric = metrics.get("metric") if isinstance(metrics, dict) else None
        evaluation_binding = evaluation_hash_binding(
            metrics.get("evaluation_report") if isinstance(metrics, dict) else None
        )
        hash_extras: dict[str, Any] = {}
        if evaluation_binding:
            hash_extras["evaluation"] = evaluation_binding
        for field, filename in (
            ("implementation_spec_hash", "implementation_spec.json"),
            ("repair_spec_hash", "repair_spec.json"),
            ("parse_metrics_spec_hash", "parse_metrics_spec.json"),
            ("plot_spec_hash", "plot_spec.json"),
        ):
            declared_hash = node.get(field)
            spec_path = resolve_node_file(node_dir, filename)
            try:
                spec_payload = (
                    _load_strict_json(spec_path) if spec_path.is_file() else None
                )
            except ValueError:
                spec_payload = None
            if isinstance(spec_payload, dict):
                hash_extras[field] = _canonical_object_hash(spec_payload)
            elif declared_hash is not None or spec_path.exists():
                # A stable invalid marker guarantees a mismatch with any hash
                # produced by the exporter while keeping verification bounded.
                hash_extras[field] = "invalid-or-missing"
        authority_ids = node.get("authority_attempt_ids") or []
        authority_hashes = node.get("authority_attempt_terminal_hashes") or {}
        if authority_ids:
            if (
                isinstance(authority_ids, list)
                and len(authority_ids) == len(set(authority_ids))
                and all(isinstance(item, str) for item in authority_ids)
                and isinstance(authority_hashes, dict)
                and set(authority_hashes) == set(authority_ids)
            ):
                hash_extras["authority_attempts"] = [
                    {
                        "attempt_id": attempt_id,
                        "terminal_event_hash": authority_hashes[attempt_id],
                    }
                    for attempt_id in authority_ids
                ]
            else:
                hash_extras["authority_attempts"] = "invalid-authority-binding"

        # Export skips writing code.py when the journal node's code is
        # empty/whitespace, but still stamps a content_hash computed with
        # ``code=""``. So an absent code.py is only data loss if the stored
        # hash does NOT match the empty-code recompute; otherwise it's a
        # legitimate empty-code node and we treat it as clean.
        code_missing = not code_path.exists()
        code_text = ""
        if not code_missing:
            try:
                code_text = code_path.read_text(encoding="utf-8")
            except OSError as exc:
                entries.append(
                    {
                        "node_id": node_id,
                        "state": "missing_code",
                        "stored_hash": stored_hash,
                        "computed_hash": None,
                        "notes": f"code.py unreadable: {exc}",
                    }
                )
                continue

        try:
            computed = hash_node_payload(
                code=code_text,
                metric=metric,
                extras=hash_extras or None,
                llm_call_hashes=llm_refs or None,
                context_hashes=context_refs or None,
                execution_identity=execution_identity,
                is_seed=is_seed,
                identity_profile=identity_profile,
            )
        except Exception as exc:  # pragma: no cover - defensive
            entries.append(
                {
                    "node_id": node_id,
                    "state": "drift",
                    "stored_hash": stored_hash,
                    "computed_hash": None,
                    "notes": f"hash recompute failed: {exc}",
                }
            )
            continue

        if not stored_hash:
            # No stored hash to compare against. Preserve the legacy
            # ``no_code`` label for the code-absent case so the caller can
            # distinguish "legacy graph entry" from "legacy AND code gone".
            state = "no_code" if code_missing else "unhashed"
            note = "code.py absent (no stored hash either)" if code_missing else None
            entry = {
                "node_id": node_id,
                "state": state,
                "stored_hash": None,
                "computed_hash": None if code_missing else computed,
            }
            if note:
                entry["notes"] = note
            entries.append(entry)
            continue

        if stored_hash == computed:
            entries.append(
                {
                    "node_id": node_id,
                    "state": "clean",
                    "stored_hash": stored_hash,
                    "computed_hash": computed,
                }
            )
            continue

        # Recompute differs from stored. If code.py was absent and the
        # empty-code recompute did NOT match, the stored hash implies
        # non-empty code that's now gone from disk — genuine data loss.
        if code_missing:
            entries.append(
                {
                    "node_id": node_id,
                    "state": "missing_code",
                    "stored_hash": stored_hash,
                    "computed_hash": None,
                    "notes": "code.py absent; stored hash implies non-empty code",
                }
            )
            continue

        # Drift — try to explain which category flipped. The graph entry
        # carries an independent copy of the pre-export metric alongside
        # metrics.json's copy (see _export_nodes_from_journal — both are
        # written from the same `raw.get("metric")`). If they've drifted
        # apart, someone edited metrics.json (the primary source we hashed
        # from). Otherwise the drift is on the code side — since metric
        # matches its export-time twin, the only remaining hash input that
        # can have changed is code (llm_call_refs / is_seed_node live on the
        # graph entry and were used verbatim in the recompute).
        graph_metric = node.get("metric")
        if metric != graph_metric:
            note = "metric differs"
        else:
            note = "code differs"
        entries.append(
            {
                "node_id": node_id,
                "state": "drift",
                "stored_hash": stored_hash,
                "computed_hash": computed,
                "notes": note,
            }
        )

    return entries


def _render_hash_check(entries: list[dict[str, Any]]) -> None:
    header = ("NODE", "STATE", "STORED", "COMPUTED", "NOTES")
    rows: list[tuple[str, str, str, str, str]] = []
    for e in entries:
        rows.append(
            (
                e["node_id"],
                e["state"],
                _short_hash(e.get("stored_hash")),
                _short_hash(e.get("computed_hash")),
                e.get("notes") or "",
            )
        )
    if not rows:
        print("(no nodes to check)")
        return
    widths = [
        max(len(header[i]), max(len(r[i]) for r in rows)) for i in range(len(header))
    ]
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    print(fmt.format(*header))
    for r in rows:
        print(fmt.format(*r))


def _hash_check_all(project_dir: Path, args: argparse.Namespace) -> int:
    """Sweep <project_dir>/ara/ and aggregate per-node hash-check state.

    rc rule mirrors single-ARA hash-check: drift (1) beats missing_code (2).
    Empty projects pass with a stderr note (never silent — iter-13 invariant).
    """
    from ai_scientist.utils.ara_artifact import ara_root_for_project

    ara_base = ara_root_for_project(str(project_dir))
    aras: list[dict[str, Any]] = []
    if ara_base.exists():
        for sub in sorted(ara_base.iterdir()):
            if not (sub.is_dir() and (sub / "manifest.json").exists()):
                continue
            entries = _hash_check_ara(sub)
            counts = {
                "clean": 0,
                "drift": 0,
                "missing_code": 0,
                "unhashed": 0,
                "no_code": 0,
            }
            for e in entries:
                counts[e["state"]] = counts.get(e["state"], 0) + 1
            state = (
                "drift"
                if counts["drift"]
                else "missing_code" if counts["missing_code"] else "clean"
            )
            aras.append(
                {
                    "ara_root": str(sub),
                    "nodes": len(entries),
                    "counts": counts,
                    "state": state,
                }
            )
    totals = {
        "aras": len(aras),
        "nodes": sum(a["nodes"] for a in aras),
        "drift": sum(a["counts"]["drift"] for a in aras),
        "missing_code": sum(a["counts"]["missing_code"] for a in aras),
    }
    if not aras:
        if args.json:
            print(json.dumps({"aras": [], "totals": totals}, indent=2))
        print(f"(no ARAs found under {ara_base})", file=sys.stderr)
        return 0
    if args.json:
        print(
            json.dumps(
                {"aras": aras, "totals": totals},
                indent=2,
                ensure_ascii=False,
                default=str,
            )
        )
    else:
        header = ("ARA", "NODES", "CLEAN", "DRIFT", "MISSING", "UNHASHED", "STATE")
        rows = [
            (
                Path(a["ara_root"]).name,
                str(a["nodes"]),
                str(a["counts"]["clean"]),
                str(a["counts"]["drift"]),
                str(a["counts"]["missing_code"]),
                str(a["counts"]["unhashed"] + a["counts"]["no_code"]),
                a["state"],
            )
            for a in aras
        ]
        widths = [
            max(len(header[i]), max(len(r[i]) for r in rows))
            for i in range(len(header))
        ]
        fmt = "  ".join(f"{{:<{w}}}" for w in widths)
        print(fmt.format(*header))
        for r in rows:
            print(fmt.format(*r))
        print(
            f"Total: {totals['aras']} ARAs, {totals['nodes']} nodes, "
            f"{totals['drift']} drift, {totals['missing_code']} missing_code"
        )
    if totals["drift"]:
        return 1
    if totals["missing_code"]:
        return 2
    return 0


def _pick_top_metric_node(nodes: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Pick the best-scored non-buggy node.

    Respects each node's ``metric.maximize`` flag. Nodes with ``is_buggy=True``
    or without a scalar ``metric.value`` are skipped. Returns None when nothing
    qualifies.
    """
    best: dict[str, Any] | None = None
    best_value: float | None = None
    best_maximize: bool = True
    for node in nodes or []:
        if not isinstance(node, dict) or node.get("is_buggy"):
            continue
        metric = node.get("metric")
        if not isinstance(metric, dict):
            continue
        value = metric.get("value")
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            continue
        maximize = bool(metric.get("maximize", True))
        # Compare against the current best using its own maximize direction —
        # a node with maximize=false beats the best iff its value is lower.
        if best is None or (
            float(value) > best_value if best_maximize else float(value) < best_value
        ):
            best, best_value, best_maximize = node, float(value), maximize
    return best


def cmd_describe(args: argparse.Namespace) -> int:
    """Emit a one-shot overview of an ARA.

    Fills the "at-a-glance" gap between ``inspect`` (one node) and
    ``log`` / ``history`` (chains). Prints a compact human-readable
    block by default; ``--json`` returns a machine-readable dict.
    """
    from ai_scientist.protocol import hash_manifest
    from ai_scientist.protocol import analyze_exploration_graph
    from ai_scientist.utils.ara_log import ara_log
    from ai_scientist.utils.ara_manifest_lock import verify_manifest_lock

    ara_root = _resolve_ara_root(args.ara)
    manifest = _load_json(ara_root / "manifest.json")
    if not isinstance(manifest, dict):
        print(
            f"[ara-describe] {ara_root} has no readable manifest.json", file=sys.stderr
        )
        return 3
    graph = _load_json(ara_root / "exploration_graph.json") or {}
    if not isinstance(graph, dict):
        graph = {}
    nodes = [n for n in (graph.get("nodes") or []) if isinstance(n, dict)]
    # The graph is the derived source of truth for topology counts.  Manifest
    # counts are retained only for drift diagnostics because a stale manifest
    # must not make describe disagree with the graph/graph command.
    graph_dag = analyze_exploration_graph(graph)
    valid_nodes: dict[str, dict[str, Any]] = {}
    for node in nodes:
        try:
            node_id = validate_node_id(node.get("id"))
        except ValueError:
            continue
        valid_nodes.setdefault(node_id, node)
    graph_buggy = sum(1 for node in valid_nodes.values() if node.get("is_buggy"))
    counts = manifest.get("counts") or {}
    if not isinstance(counts, dict):
        counts = {}
    buggy = graph_buggy
    node_count = int(graph_dag.get("node_count") or 0)
    edge_count = int(graph_dag.get("edge_count") or 0)
    manifest_count_mismatch: dict[str, dict[str, Any]] = {}
    for manifest_key, actual in (
        ("nodes", node_count),
        ("edges", edge_count),
        ("buggy_nodes", buggy),
    ):
        if manifest_key not in counts:
            continue
        declared = _safe_int(counts.get(manifest_key), default=None)
        if declared is None:
            manifest_count_mismatch[manifest_key] = {
                "manifest": counts.get(manifest_key),
                "graph": actual,
                "reason": "unparseable",
            }
        elif declared != actual:
            manifest_count_mismatch[manifest_key] = {
                "manifest": declared,
                "graph": actual,
                "reason": "value_mismatch",
            }
    seed_count = sum(1 for n in nodes if n.get("is_seed_node"))

    top = _pick_top_metric_node(nodes)
    top_payload = (
        None
        if top is None
        else {
            "id": str(top.get("id")),
            "content_hash": top.get("content_hash"),
            "metric": top.get("metric"),
            "is_buggy": bool(top.get("is_buggy")),
        }
    )

    verify = verify_manifest_lock(ara_root)
    lock_payload = {
        "manifest_hash": verify.get("base_hash"),
        "revision": int(verify.get("revision_count") or 0),
        "state": verify.get("state"),
        "current_hash": verify.get("current_hash"),
    }
    try:
        manifest_hash_current = hash_manifest(manifest)
    except Exception:  # pragma: no cover - defensive
        manifest_hash_current = None

    provenance = manifest.get("provenance") or {}
    if not isinstance(provenance, dict):
        provenance = {}
    seed_hash = provenance.get("seed_hash")
    seed_payload = None
    if seed_hash or provenance.get("parent_ara_root"):
        seed_payload = {
            "hash": seed_hash,
            "parent_ara_root": provenance.get("parent_ara_root"),
            "parent_node_id": provenance.get("parent_node_id"),
            "parent_content_hash": provenance.get("parent_content_hash"),
        }

    log = ara_log(ara_root)
    # all_verified: treat None (couldn't check) as pass — same convention as
    # cmd_log's render — so an unverified but reachable ancestor doesn't get
    # flagged as a failure.
    ancestors_payload = {
        "count": len(log.ancestors),
        "all_reachable": (
            all(a.reachable for a in log.ancestors) if log.ancestors else True
        ),
        "all_verified": (
            all(a.hash_verified is not False for a in log.ancestors)
            if log.ancestors
            else True
        ),
    }
    idea = manifest.get("idea") or {}
    if not isinstance(idea, dict):
        idea = {}
    idea_payload = {"name": idea.get("name"), "title": idea.get("title")}

    if args.json:
        print(
            json.dumps(
                {
                    "ara_root": str(ara_root),
                    "idea": idea_payload,
                    "counts": {
                        "nodes": node_count,
                        "buggy": buggy,
                        "seeds": seed_count,
                        "edges": edge_count,
                        "revisions": lock_payload["revision"],
                    },
                    "count_source": "exploration_graph",
                    "manifest_count_mismatch": manifest_count_mismatch,
                    "graph_diagnostics": {
                        "is_dag": graph_dag.get("is_dag"),
                        "errors": graph_dag.get("error_count"),
                        "warnings": graph_dag.get("warning_count"),
                    },
                    "top_metric_node": top_payload,
                    "seed": seed_payload,
                    "lock": lock_payload,
                    "verify_state": verify.get("state"),
                    "manifest_hash_current": manifest_hash_current,
                    "ancestors": ancestors_payload,
                },
                indent=2,
                ensure_ascii=False,
                default=str,
            )
        )
        return 0

    # Human view.
    print(f"# ARA overview: {ara_root}")
    print(f"Idea:            {idea_payload['name'] or '(unknown)'}")
    if idea_payload.get("title"):
        print(f"Title:           {idea_payload['title']}")
    print(
        f"Nodes:           {node_count}  (buggy: {buggy}, seeds: {seed_count}, edges: {edge_count})"
    )
    if manifest_count_mismatch:
        print(
            "Count warning:   manifest counts differ from exploration_graph.json "
            f"({', '.join(sorted(manifest_count_mismatch))})"
        )
    if top_payload is None:
        print("Top metric:      (no scored nodes)")
    else:
        m = top_payload["metric"] or {}
        name = m.get("name") if isinstance(m, dict) else None
        value = m.get("value") if isinstance(m, dict) else m
        maximize = m.get("maximize") if isinstance(m, dict) else None
        suffix = f"  (name={name}, maximize={maximize})" if name is not None else ""
        print(f"Top metric:      {top_payload['id']}  metric={value}{suffix}")
    if seed_payload:
        parent_ara = seed_payload.get("parent_ara_root") or "(unknown)"
        parent_node = seed_payload.get("parent_node_id") or "(unknown)"
        print(
            f"Seed:            {_short_hash(seed_payload.get('hash'))}  (parent: {parent_ara} / {parent_node})"
        )
    else:
        print("Seed:            (none — root ARA)")
    print(
        f"Latest lock:     {_short_hash(lock_payload['manifest_hash'])}  (rev {lock_payload['revision']}, {lock_payload['state']})"
    )
    print(f"Manifest hash:   {_short_hash(manifest_hash_current)}")
    print(f"Verify state:    {verify.get('state')}")
    if ancestors_payload["count"] == 0:
        print("Ancestors:       0 (root ARA — no provenance)")
    else:
        reach = (
            "all reachable"
            if ancestors_payload["all_reachable"]
            else "some unreachable"
        )
        verify_word = (
            "hash verified" if ancestors_payload["all_verified"] else "hash mismatch"
        )
        print(f"Ancestors:       {ancestors_payload['count']} ({reach}, {verify_word})")
    return 0


def cmd_assess(args: argparse.Namespace) -> int:
    """Emit a machine-readable assessment of ARA provenance and purpose."""
    from ai_scientist.utils.ara_assessment import assess_ara

    root = _resolve_ara_root(args.ara)
    against = _resolve_ara_root(args.against) if args.against else None
    try:
        report = assess_ara(root, against=against)
    except (ValueError, OSError) as exc:
        print(f"ara assessment failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    """Enumerate every ARA under ``<project>/ara/`` with a one-line summary.

    Complements ``verify-lock --all --project <path>`` (lock state only)
    with a richer per-ARA overview: idea, node counts, seed presence, and
    lock state. See ``describe`` for the deeper single-ARA view (this
    intentionally omits the top-metric field to stay one line per ARA).

    Exit rule: always rc=0 on success — this is a list, not a checker.
    Empty projects print a stderr note and emit ``[]`` (JSON) or nothing
    (human), mirroring ``verify-lock --all --project`` (iter-13 fix).
    Broken manifests appear with idea=``?`` and state=``error`` rather
    than failing the whole sweep.
    """
    from ai_scientist.utils.ara_artifact import ara_root_for_project
    from ai_scientist.utils.ara_manifest_lock import verify_manifest_lock

    project_dir = Path(args.project).expanduser().resolve()
    ara_base = ara_root_for_project(str(project_dir))
    entries: list[dict[str, Any]] = []
    if ara_base.exists():
        for sub in sorted(ara_base.iterdir()):
            if not sub.is_dir() or not (sub / "manifest.json").exists():
                continue  # not an ARA — skip _scratch/ / __pycache__/ / .hidden/ / etc.
            manifest = _load_json(sub / "manifest.json")
            if not isinstance(manifest, dict):
                entries.append(
                    {
                        "ara_root": str(sub),
                        "idea": "?",
                        "nodes": None,
                        "buggy_nodes": None,
                        "seed_present": None,
                        "state": "error",
                        "manifest_hash": None,
                        "path": sub.name,
                    }
                )
                continue
            counts = manifest.get("counts") or {}
            if not isinstance(counts, dict):
                counts = {}
            provenance = manifest.get("provenance") or {}
            if not isinstance(provenance, dict):
                provenance = {}
            # Match cmd_describe's convention: parent_ara_root also counts
            # as a seed reference (forks set that instead of seed_hash).
            seed_present = bool(
                provenance.get("seed_hash") or provenance.get("parent_ara_root")
            )
            idea = manifest.get("idea") or {}
            if not isinstance(idea, dict):
                idea = {}
            r = verify_manifest_lock(sub)
            entries.append(
                {
                    "ara_root": str(sub),
                    "idea": idea.get("name") or "?",
                    "nodes": counts.get("nodes"),
                    "buggy_nodes": counts.get("buggy_nodes"),
                    "seed_present": seed_present,
                    "state": r.get("state"),
                    "manifest_hash": r.get("base_hash"),
                    "path": sub.name,
                }
            )
    if not entries:
        if args.json:
            print("[]")
        print(f"(no ARAs found under {ara_base})", file=sys.stderr)
        return 0
    if args.json:
        print(json.dumps(entries, indent=2, ensure_ascii=False, default=str))
        return 0
    _render_list(entries)
    return 0


def _render_list(entries: list[dict[str, Any]]) -> None:
    header = ("IDEA", "NODES", "BUGGY", "SEED", "STATE", "LOCK", "PATH")

    def _fmt_count(v: Any) -> str:
        return "-" if v is None else str(v)

    def _fmt_seed(v: Any) -> str:
        return "-" if v is None else ("yes" if v else "no")

    def _fmt_lock(state: Any, h: Any) -> str:
        return _short_hash(h) if state in ("clean", "revised") else "-"

    rows = [
        (
            e["idea"] or "?",
            _fmt_count(e["nodes"]),
            _fmt_count(e["buggy_nodes"]),
            _fmt_seed(e["seed_present"]),
            e["state"] or "?",
            _fmt_lock(e["state"], e["manifest_hash"]),
            e["path"],
        )
        for e in entries
    ]
    widths = [
        max(len(header[i]), max(len(r[i]) for r in rows)) for i in range(len(header))
    ]
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    print(fmt.format(*header))
    for r in rows:
        print(fmt.format(*r))


def cmd_claims(args: argparse.Namespace) -> int:
    """Enumerate `\\claimref`-derived claim files under ``<ara>/claims/``.

    Fills the "what does this ARA actually assert?" gap between
    ``describe`` (whole-ARA) and ``show`` (one node). Each claim file
    written by :mod:`ai_scientist.utils.claim_registry` carries a link
    to an exploration-graph node; this verb joins that link so a
    downstream consumer can see, per claim, which node's hash/metric
    the assertion is anchored to.

    On-disk shape (per ``claim_registry.write_claims_into_ara``): one
    ``<ara>/claims/<claim_id>.json`` per marker, plus ``_index.json``
    and (optionally) ``coverage.json`` — the latter two are metadata,
    not claims, so they're excluded from enumeration.

    Exit codes mirror ``log --node`` / ``diff --only-node`` / ``refs
    --get``: rc=3 when ``--node`` filters to zero results. Empty
    claims dir (or absent) → rc=0 with a stderr note (matches the
    iter-13 empty-result invariant used by ``list`` and
    ``verify-lock --all``).
    """
    ara_root = _resolve_ara_root(args.ara)
    claims_dir = ara_root / "claims"

    # Build id -> graph node lookup once so we can annotate each claim
    # with the linked node's hash/metric/is_buggy without re-parsing the
    # graph per file. Missing graph = every claim's node fields are null.
    graph = _load_json(ara_root / "exploration_graph.json") or {}
    node_index: dict[str, dict[str, Any]] = {}
    for node in graph.get("nodes") or []:
        if isinstance(node, dict):
            nid = node.get("id")
            if isinstance(nid, str) and nid:
                node_index[nid] = node

    # Coverage report is whole-manuscript severity (see claim_coverage.py) —
    # not per-claim, but downstream consumers benefit from the tag alongside
    # each row, so we copy the single value onto every record when present.
    coverage = _load_json(claims_dir / "coverage.json") or {}
    severity = coverage.get("severity") if isinstance(coverage, dict) else None

    # `_index.json` and `coverage.json` are the registry's own bookkeeping;
    # only user-facing per-claim files (created by claim_registry) count.
    claim_files: list[Path] = []
    if claims_dir.is_dir():
        for p in sorted(claims_dir.glob("*.json")):
            if p.name in {"_index.json", "coverage.json"}:
                continue
            claim_files.append(p)

    if not claim_files:
        if args.json:
            print("[]")
        print("(no claims recorded)", file=sys.stderr)
        return 0

    rows: list[dict[str, Any]] = []
    for path in claim_files:
        payload = _load_json(path)
        if not isinstance(payload, dict):
            continue
        claim_id = str(payload.get("claim_id") or path.stem)
        node_id = payload.get("node_id")
        node_id = str(node_id) if isinstance(node_id, str) and node_id else None
        # Prefer the graph as source of truth (its content_hash is the one
        # downstream tools reference) but fall back to the claim file's
        # embedded copy — write_claims_into_ara snapshots the node under
        # `node`, so an ARA whose graph has since been pruned still shows
        # something meaningful.
        node_meta = node_index.get(node_id) if node_id else None
        if node_meta is None and isinstance(payload.get("node"), dict):
            node_meta = payload["node"]
        if node_meta is not None:
            content_hash = node_meta.get("content_hash")
            metric = node_meta.get("metric")
            is_buggy = node_meta.get("is_buggy")
        else:
            content_hash = metric = is_buggy = None

        rows.append(
            {
                "claim_id": claim_id,
                "claim_hash": payload.get("claim_hash"),
                "node_id": node_id,
                "evidence_refs": payload.get("evidence_refs") or [],
                "node_content_hash": content_hash,
                "node_metric": metric,
                "node_is_buggy": is_buggy,
                "assertion": payload.get("context") or "",
                "tex_file": payload.get("tex_file"),
                "line": payload.get("line"),
                "severity": severity,
            }
        )

    if args.node:
        rows = [r for r in rows if r["node_id"] == args.node]
        if not rows:
            print(f"[ara-claims] no claims link to node {args.node}", file=sys.stderr)
            return 3

    if args.json:
        print(json.dumps(rows, indent=2, ensure_ascii=False, default=str))
        return 0

    _render_claims(rows)
    return 0


def _render_claims(rows: list[dict[str, Any]]) -> None:
    header = ("CLAIM_ID", "NODE", "HASH_PREFIX", "METRIC", "BUGGY", "ASSERTION")

    def _fmt_metric(v: Any) -> str:
        if v is None:
            return "-"
        if isinstance(v, dict):
            val = v.get("value")
            return "-" if val is None else str(val)
        return str(v)

    def _fmt_buggy(v: Any) -> str:
        if v is None:
            return "-"
        return "yes" if v else "no"

    def _fmt_assertion(s: str) -> str:
        s = " ".join((s or "").split())
        return s[:120] + "…" if len(s) > 120 else s

    body: list[tuple[str, str, str, str, str, str]] = []
    for r in rows:
        # An unresolved node_id (present on the claim but absent from the
        # graph) is functionally unlinked for the reader — show `-` so the
        # column matches the null hash/metric/buggy neighbours. JSON keeps
        # the raw reference so a caller can still cross-check.
        linked = r["node_content_hash"] is not None
        body.append(
            (
                r["claim_id"],
                r["node_id"] if linked and r["node_id"] else "-",
                _short_hash(r["node_content_hash"]),
                _fmt_metric(r["node_metric"]),
                _fmt_buggy(r["node_is_buggy"]),
                _fmt_assertion(r["assertion"]),
            )
        )
    if not body:
        return
    widths = [
        max(len(header[i]), max(len(row[i]) for row in body))
        for i in range(len(header))
    ]
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    print(fmt.format(*header))
    for row in body:
        print(fmt.format(*row))


def cmd_provenance(args: argparse.Namespace) -> int:
    """Reverse-lookup: find every ARA under a project that references a hash.

    Complements the immutability/inspection verbs (verify-lock, list, hash-check,
    describe) with a "who has this hash?" query. Given a full ``sha256:<hex>``
    string, this sweeps ``<project>/ara/*/`` and reports every place the hash
    appears: as a manifest_hash (lock), a node content_hash, an entry in a
    node's llm_call_refs, the provenance seed_hash / parent_content_hash, the
    references.seed / references.pipeline_artifacts content_hash, or the target
    of any local ref under ``<ara>/refs/``.

    Always exits rc=0 — this is a lookup, not a check. Callers distinguish
    empty vs match by parsing output (``[]`` for --json).
    """
    from ai_scientist.utils.ara_artifact import ara_root_for_project
    from ai_scientist.utils.ara_refs import list_refs

    target = args.hash
    project_dir = Path(args.project).expanduser().resolve()
    ara_base = ara_root_for_project(str(project_dir))
    hits: list[dict[str, Any]] = []

    if ara_base.exists():
        for sub in sorted(ara_base.iterdir()):
            if not (sub.is_dir() and (sub / "manifest.json").exists()):
                continue
            hits.extend(_provenance_scan_ara(sub, target, list_refs))

    if args.json:
        print(json.dumps(hits, indent=2, ensure_ascii=False, default=str))
    if not hits:
        print(f"(no ARAs reference {target})", file=sys.stderr)
        return 0
    if not args.json:
        _render_provenance(hits)
    return 0


def _provenance_scan_ara(
    ara_root: Path, target: str, list_refs
) -> list[dict[str, Any]]:
    """Scan one ARA and return every hit dict where ``target`` is referenced."""
    out: list[dict[str, Any]] = []

    lock = _load_json(ara_root / "manifest.lock") or {}
    if isinstance(lock, dict) and lock.get("manifest_hash") == target:
        out.append(
            {
                "ara_root": str(ara_root),
                "kind": "manifest",
                "detail": {"revision": lock.get("revision")},
            }
        )

    manifest = _load_json(ara_root / "manifest.json") or {}
    provenance = manifest.get("provenance") if isinstance(manifest, dict) else None
    if isinstance(provenance, dict):
        for key in ("seed_hash", "parent_content_hash"):
            if provenance.get(key) == target:
                out.append(
                    {
                        "ara_root": str(ara_root),
                        "kind": "seed" if key == "seed_hash" else "provenance",
                        "detail": {"field": key},
                    }
                )
        # Multi-parent shape: provenance.parents[] carries one entry per role
        # (code/env/data/...). Only the code-role parent is echoed into the
        # top-level slots by build_provenance, so we must also scan the array
        # to honor the verb contract "find every ARA that references a hash."
        parents = provenance.get("parents")
        if isinstance(parents, list):
            for i, p in enumerate(parents):
                if not isinstance(p, dict):
                    continue
                if p.get("parent_content_hash") == target:
                    out.append(
                        {
                            "ara_root": str(ara_root),
                            "kind": "provenance",
                            "detail": {
                                "field": "parents[]",
                                "index": i,
                                "role": p.get("role"),
                                "parent_node_id": p.get("parent_node_id"),
                            },
                        }
                    )
    references = manifest.get("references") if isinstance(manifest, dict) else None
    if isinstance(references, dict):
        seed_ref = references.get("seed")
        if isinstance(seed_ref, dict) and seed_ref.get("content_hash") == target:
            out.append(
                {
                    "ara_root": str(ara_root),
                    "kind": "seed",
                    "detail": {"field": "references.seed"},
                }
            )
        for entry in references.get("pipeline_artifacts") or []:
            if isinstance(entry, dict) and entry.get("content_hash") == target:
                out.append(
                    {
                        "ara_root": str(ara_root),
                        "kind": "pipeline_artifact",
                        "detail": {
                            "kind": entry.get("kind"),
                            "path": entry.get("path"),
                        },
                    }
                )

    graph = _load_json(ara_root / "exploration_graph.json") or {}
    for node in graph.get("nodes") or []:
        if not isinstance(node, dict):
            continue
        node_id = node.get("id")
        if node.get("content_hash") == target:
            out.append(
                {
                    "ara_root": str(ara_root),
                    "kind": "node",
                    "detail": {"node_id": node_id},
                }
            )
        for ref in node.get("llm_call_refs") or []:
            if ref == target:
                out.append(
                    {
                        "ara_root": str(ara_root),
                        "kind": "llm_call",
                        "detail": {"node_id": node_id},
                    }
                )

    try:
        for r in list_refs(ara_root):
            if r.target == target:
                out.append(
                    {
                        "ara_root": str(ara_root),
                        "kind": "ref",
                        "detail": {"ref_name": r.name},
                    }
                )
    except Exception:  # pragma: no cover - defensive
        pass

    return out


def _render_provenance(hits: list[dict[str, Any]]) -> None:
    header = ("KIND", "DETAIL", "ARA")

    def _fmt_detail(d: dict[str, Any] | None) -> str:
        if not isinstance(d, dict) or not d:
            return "-"
        return ", ".join(f"{k}={v}" for k, v in d.items() if v is not None) or "-"

    rows = [
        (h["kind"], _fmt_detail(h.get("detail")), Path(h["ara_root"]).name)
        for h in hits
    ]
    widths = [
        max(len(header[i]), max(len(r[i]) for r in rows)) for i in range(len(header))
    ]
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    print(fmt.format(*header))
    for r in rows:
        print(fmt.format(*r))


def cmd_refs(args: argparse.Namespace) -> int:
    from ai_scientist.utils.ara_refs import (
        RefError,
        delete_ref,
        get_ref,
        list_refs,
        set_ref,
    )

    ara_root = _resolve_ara_root(args.ara)

    if args.set:
        try:
            path = set_ref(ara_root, args.set[0], args.set[1])
        except RefError as exc:
            print(f"[ara-refs] refused: {exc}", file=sys.stderr)
            return 2
        print(f"[ara-refs] set {args.set[0]} -> {args.set[1]}  ({path})")
        return 0

    if args.get:
        target = get_ref(ara_root, args.get)
        if target is None:
            print(f"[ara-refs] {args.get} not set", file=sys.stderr)
            return 3
        print(target)
        return 0

    if args.delete:
        removed = delete_ref(ara_root, args.delete)
        if not removed:
            print(f"[ara-refs] {args.delete} not set", file=sys.stderr)
            return 3
        print(f"[ara-refs] deleted {args.delete}")
        return 0

    refs = list_refs(ara_root)
    if args.prefix is not None:
        refs = [r for r in refs if r.name.startswith(args.prefix)]
    if args.json:
        print(
            json.dumps(
                [{"name": r.name, "target": r.target} for r in refs],
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0
    if not refs:
        # When a prefix filter is in effect, stay silent so callers can pipe
        # the output to xargs without a spurious "(no refs set)" line.
        if args.prefix is None:
            print("(no refs set)")
        return 0
    width = max(len(r.name) for r in refs)
    for r in refs:
        print(f"{r.name.ljust(width)}  {r.target}")
    return 0


# ---------------------------------------------------------------------------
# Rendering helpers (kept in this file so the CLI stays visually consistent).
# ---------------------------------------------------------------------------


def _render_diff(
    result,
    *,
    summary_counts: dict[str, int] | None = None,
    truncated: dict[str, int] | None = None,
) -> None:  # ARADiff
    # Fall back to counts from result when caller didn't pre-snapshot them.
    counts = summary_counts or {
        "added": len(result.nodes_added),
        "removed": len(result.nodes_removed),
        "changed": len(result.nodes_hash_changed),
    }
    trunc = truncated or {"added": 0, "removed": 0, "changed": 0}
    footer = "  ... {n} more (use --only-node <id> to inspect)"

    print(f"# diff  {result.ara_a}  <->  {result.ara_b}")
    print()
    m = result.manifest
    print("## manifest")
    if m.hash_equal:
        print(f"  hashes match: {m.hash_a}")
    else:
        print(f"  a: {m.hash_a}")
        print(f"  b: {m.hash_b}")
        for field_name, delta in m.field_changes.items():
            print(f"  - {field_name}")
            print(f"      a: {delta['a']}")
            print(f"      b: {delta['b']}")

    r = result.references
    if (
        r.seed_changed
        or r.pipeline_added
        or r.pipeline_removed
        or r.pipeline_hash_changed
    ):
        print()
        print("## references")
        if r.seed_changed:
            print(f"  seed: {r.seed_hash_a}  ->  {r.seed_hash_b}")
        for kind in r.pipeline_added:
            print(f"  + pipeline/{kind}")
        for kind in r.pipeline_removed:
            print(f"  - pipeline/{kind}")
        for entry in r.pipeline_hash_changed:
            print(
                f"  ~ pipeline/{entry['kind']}: {entry['hash_a']}  ->  {entry['hash_b']}"
            )

    print()
    print(
        f"## nodes  (+{counts['added']} "
        f"-{counts['removed']} "
        f"~{counts['changed']} "
        f"={result.nodes_unchanged})"
    )
    for n in result.nodes_added:
        print(f"  + {n.id}  {n.hash_b}")
    if trunc["added"]:
        print(footer.format(n=trunc["added"]))
    for n in result.nodes_removed:
        print(f"  - {n.id}  {n.hash_a}")
    if trunc["removed"]:
        print(footer.format(n=trunc["removed"]))
    for n in result.nodes_hash_changed:
        cats = ",".join(n.changed_categories) or "unknown"
        print(f"  ~ {n.id}  [{cats}]  {n.hash_a}  ->  {n.hash_b}")
    if trunc["changed"]:
        print(footer.format(n=trunc["changed"]))

    p = result.prompts
    print()
    print(
        f"## prompts  a={p.total_a} b={p.total_b} "
        f"shared={p.shared} only_a={p.only_in_a} only_b={p.only_in_b}"
    )


def _render_log(log) -> None:  # ARALog
    print(f"# log  {log.ara_root}")
    print(
        f"  verify: {log.verify.get('state')}  "
        f"({log.verify.get('revision_count')} revisions)"
    )
    print()
    print("## revisions")
    if log.lock:
        print(
            f"  rev 0 (lock)  {log.lock.get('manifest_hash')}  "
            f"{log.lock.get('created_at')}"
        )
    else:
        print("  (no manifest.lock — this ARA predates the immutability layer)")
    for r in log.revisions:
        fields = ",".join(r.changed_fields) or "-"
        reason = f"  # {r.reason}" if r.reason else ""
        print(
            f"  rev {r.revision}       {r.new_hash}  "
            f"{r.ts}  [{fields}] {r.producer or ''}{reason}"
        )

    print()
    print("## ancestry")
    if not log.ancestors:
        print("  (root ARA — no provenance)")
        return
    for a in log.ancestors:
        marker = "reachable" if a.reachable else "unreachable"
        verify = ""
        if a.hash_verified is True:
            verify = "  ✓ hash matches"
        elif a.hash_verified is False:
            verify = "  ✗ hash mismatch"
        print(
            f"  ^{a.depth}  {a.ara_root or '(no path)'}  "
            f"node={a.node_id}  hash={a.content_hash}  ({marker}){verify}"
        )
        if a.seed_hash:
            print(f"       seed_hash={a.seed_hash}")
        if a.detail:
            print(f"       note: {a.detail}")


def _render_node_ancestry(
    ara_root: Path, node_id: str, chain: list[dict[str, Any]]
) -> None:
    print(f"# log --node {node_id}  {ara_root}")
    if not chain:
        print("  (empty ancestry)")
        return
    last_ix = len(chain) - 1
    for ix, entry in enumerate(chain):
        metric = entry.get("metric")
        # Metric may be a dict (canonical journal form) or a bare number —
        # collapse to a compact scalar for the log-style line; --json keeps full shape.
        if isinstance(metric, dict):
            metric_out = metric.get("value", metric)
        else:
            metric_out = metric
        print(
            f"* {entry['id']}  "
            f"{_short_hash(entry.get('content_hash'))}  "
            f"is_buggy={entry.get('is_buggy')}  "
            f"is_seed={entry.get('is_seed_node')}  "
            f"metric={metric_out}"
        )
        if entry.get("note"):
            print(f"    note: {entry['note']}")
        if ix != last_ix:
            print("|")


def _short_hash(h: str | None) -> str:
    if not h:
        return "-"
    # Full form is sha256:<64 hex>. Keep the prefix + first 16 hex + ellipsis.
    if ":" in h:
        prefix, digest = h.split(":", 1)
        return f"{prefix}:{digest[:16]}…" if len(digest) > 16 else h
    return f"{h[:16]}…" if len(h) > 16 else h


def _render_history(rows: list[dict[str, Any]]) -> None:
    header = ("rev", "ts", "base_hash", "new_hash", "producer", "reason")
    widths = {
        "rev": max(3, max(len(str(r["revision"])) for r in rows)),
        "ts": 20,
        "base_hash": 24,
        "new_hash": 24,
        "producer": 30,
    }
    line = (
        f"{header[0]:<{widths['rev']}}  "
        f"{header[1]:<{widths['ts']}}  "
        f"{header[2]:<{widths['base_hash']}}  "
        f"{header[3]:<{widths['new_hash']}}  "
        f"{header[4]:<{widths['producer']}}  "
        f"{header[5]}"
    )
    print(line)
    for r in rows:
        base = "(base)" if r["revision"] == 0 else _short_hash(r["base_hash"])
        print(
            f"{r['revision']:<{widths['rev']}}  "
            f"{(r['ts'] or '-'):<{widths['ts']}}  "
            f"{base:<{widths['base_hash']}}  "
            f"{_short_hash(r['new_hash']):<{widths['new_hash']}}  "
            f"{(r['producer'] or '-'):<{widths['producer']}}  "
            f"{r['reason'] or '-'}"
        )


def cmd_freeze(args: argparse.Namespace) -> int:
    ara_root = _resolve_ara_root(args.ara)
    env_dir = ara_root / "env"
    env_dir.mkdir(parents=True, exist_ok=True)
    dest = env_dir / "requirements.freeze"
    try:
        completed = subprocess.run(
            [sys.executable, "-m", "pip", "freeze"],
            capture_output=True,
            text=True,
            timeout=120,
        )
    except (subprocess.TimeoutExpired, FileNotFoundError) as exc:
        print(f"pip freeze failed: {exc}", file=sys.stderr)
        return 7
    if completed.returncode != 0:
        print(completed.stderr, file=sys.stderr)
        return completed.returncode
    dest.write_text(completed.stdout, encoding="utf-8")
    print(f"[ara-fork] wrote {dest} ({len(completed.stdout.splitlines())} packages)")
    return 0


def _hash_file_bytes(path: Path) -> str | None:
    """sha256 of file bytes as ``sha256:<hex>``; None if unreadable."""
    try:
        return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def cmd_env(args: argparse.Namespace) -> int:
    """Dump a compact JSON summary of ``<ara>/env/*`` — the reproducibility
    fingerprint (bfts_config, model_fingerprint, requirements.freeze).

    Complements ``describe`` (whole-ARA), ``show`` (one node), and
    ``hash-check`` (per-node hash integrity) with a focused view on
    what a downstream agent needs to re-create the run environment.
    Always exits rc=0 — this is a dump, not a check.
    """
    ara_root = _resolve_ara_root(args.ara)
    env_dir = ara_root / "env"

    payload: dict[str, Any] = {
        "ara_root": str(ara_root),
        "env_dir": None,
        "bfts_config": {"present": False, "path": "env/bfts_config.yaml"},
        "model_fingerprint": {"present": False, "path": "env/model_fingerprint.json"},
        "requirements_freeze": {
            "present": False,
            "path": "env/requirements.freeze",
            "note": "run `run_ara_fork.py freeze` to snapshot",
        },
        "other_env_files": [],
    }

    if not env_dir.is_dir():
        print(json.dumps(payload, indent=2, ensure_ascii=False, default=str))
        return 0

    payload["env_dir"] = str(env_dir)
    known_names: set[str] = set()

    # bfts_config: prefer .yaml (per iter-1 SPEC / build_env_snapshot) but
    # fall back to .json for older/hand-authored exports.
    bfts_yaml = env_dir / "bfts_config.yaml"
    bfts_json = env_dir / "bfts_config.json"
    bfts_path = (
        bfts_yaml if bfts_yaml.exists() else (bfts_json if bfts_json.exists() else None)
    )
    if bfts_path is not None:
        try:
            size = bfts_path.stat().st_size
        except OSError:
            size = None
        payload["bfts_config"] = {
            "present": True,
            "path": f"env/{bfts_path.name}",
            "content_hash": _hash_file_bytes(bfts_path),
            "size_bytes": size,
        }
        known_names.add(bfts_path.name)

    # model_fingerprint.json — parsed to lift `models` + `writing_profile`.
    fp_path = env_dir / "model_fingerprint.json"
    if fp_path.exists():
        parsed = _load_json(fp_path) or {}
        spec = parsed.get("spec") if isinstance(parsed, dict) else None
        spec = spec if isinstance(spec, dict) else {}
        payload["model_fingerprint"] = {
            "present": True,
            "path": "env/model_fingerprint.json",
            "content_hash": _hash_file_bytes(fp_path),
            "fingerprint": (
                parsed.get("fingerprint") if isinstance(parsed, dict) else None
            ),
            "models": spec.get("models") or {},
            "writing_profile": spec.get("writing_profile"),
        }
        known_names.add("model_fingerprint.json")

    # requirements.freeze — presence + line_count when small (< 4 KiB).
    freeze_path = env_dir / "requirements.freeze"
    if freeze_path.exists():
        try:
            size = freeze_path.stat().st_size
        except OSError:
            size = None
        entry: dict[str, Any] = {
            "present": True,
            "path": "env/requirements.freeze",
            "content_hash": _hash_file_bytes(freeze_path),
            "size_bytes": size,
        }
        if size is not None and size < 4096:
            try:
                entry["line_count"] = sum(
                    1 for _ in freeze_path.read_text(encoding="utf-8").splitlines()
                )
            except OSError:
                pass
            except UnicodeDecodeError:
                entry["line_count"] = None
                entry["note"] = "file is not valid UTF-8"
        payload["requirements_freeze"] = entry
        known_names.add("requirements.freeze")

    # Anything else in env/ — listed relative to ara_root so the paths match
    # the shape used by the three known-file entries above.
    try:
        for child in sorted(env_dir.iterdir()):
            if child.is_file() and child.name not in known_names:
                payload["other_env_files"].append(f"env/{child.name}")
    except OSError:
        pass

    print(json.dumps(payload, indent=2, ensure_ascii=False, default=str))
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    """Run ARA conformance validation and print a report."""
    # Local import so callers who never validate don't pay the cost.
    from ai_scientist.protocol import validate_ara

    ara_root = _resolve_ara_root(args.ara)
    report = validate_ara(ara_root, strict=args.strict, level=args.level)
    print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    return 0 if report.ok else 8


def cmd_graph(args: argparse.Namespace) -> int:
    """Inspect or materialize the exploration DAG visualization."""
    from ai_scientist.utils.ara_graph import (
        analyze_exploration_graph,
        write_exploration_graph_visualization,
    )

    ara_root = _resolve_ara_root(args.ara)
    graph = _load_json(ara_root / "exploration_graph.json")
    if not isinstance(graph, dict):
        print(
            f"[ara-graph] no readable exploration_graph.json in {ara_root}",
            file=sys.stderr,
        )
        return 3

    dag = analyze_exploration_graph(graph)
    html_path = ara_root / "exploration_graph.html"
    summary_path = ara_root / "exploration_graph.summary.json"

    if args.write_html or args.open:
        refs = write_exploration_graph_visualization(ara_root, graph)
        html_path = ara_root / refs["html"]
        summary_path = ara_root / refs["summary"]

    payload = {
        "ara_root": str(ara_root),
        "is_dag": dag.get("is_dag"),
        "nodes": dag.get("node_count"),
        "edges": dag.get("edge_count"),
        "roots": dag.get("root_ids") or [],
        "leaves": dag.get("leaf_ids") or [],
        "max_depth": dag.get("max_depth"),
        "error_count": dag.get("error_count"),
        "warning_count": dag.get("warning_count"),
        "html": str(html_path) if html_path.exists() else None,
        "summary": str(summary_path) if summary_path.exists() else None,
        "issues": dag.get("issues") or [],
    }

    if args.open:
        import webbrowser

        if not html_path.exists():
            print(
                f"[ara-graph] HTML visualization not found at {html_path}",
                file=sys.stderr,
            )
            return 3
        webbrowser.open(html_path.as_uri())

    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False, default=str))
        return 0 if dag.get("is_dag") else 8

    print(f"# graph  {ara_root}")
    print(f"  dag:       {'yes' if dag.get('is_dag') else 'no'}")
    print(f"  nodes:     {payload['nodes']}")
    print(f"  edges:     {payload['edges']}")
    print(f"  roots:     {', '.join(payload['roots']) or '-'}")
    print(f"  leaves:    {', '.join(payload['leaves']) or '-'}")
    print(
        f"  max_depth: {payload['max_depth'] if payload['max_depth'] is not None else '-'}"
    )
    print(f"  html:      {payload['html'] or '(not written; pass --write-html)'}")
    if payload["issues"]:
        print()
        print("## issues")
        for issue in payload["issues"]:
            print(
                f"  [{issue.get('severity')}] {issue.get('path')}: "
                f"{issue.get('message')}"
            )
    return 0 if dag.get("is_dag") else 8


def cmd_verify(args: argparse.Namespace) -> int:
    """Batch re-execution: pick a handful of nodes and diff fresh vs recorded metrics.

    Delegates to ``ai_scientist.utils.ara_reexec.reexec_ara`` — the CLI's job
    is to expose the knobs and translate exit codes.
    """
    from ai_scientist.utils.ara_reexec import (
        reexec_ara,
        reexec_verdict_compared,
        reexec_verdict_passed,
    )

    ara_root = _resolve_ara_root(args.ara)
    node_ids = args.node_ids if args.node_ids else None
    try:
        summary = reexec_ara(
            ara_root,
            node_ids=node_ids,
            limit=args.limit,
            include_buggy=args.include_buggy,
            python=args.python,
            timeout=args.timeout,
            tolerance=args.tolerance,
        )
    except ValueError as exc:
        print(f"[ara-verify] refused: {exc}", file=sys.stderr)
        return 9
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if summary.get("status") != "ok":
        return 9

    # Batch report paths are relative to the ARA root, not the caller's cwd.
    # Treat a missing or empty report as a failed verification rather than
    # silently turning it into an empty set of verdicts.
    report_path = summary.get("report_path")
    if not isinstance(report_path, str) or not report_path:
        return 10
    resolved_report_path = Path(report_path).expanduser()
    if not resolved_report_path.is_absolute():
        resolved_report_path = ara_root / resolved_report_path
    report = _load_json(resolved_report_path)
    verdicts = report.get("verdicts") if isinstance(report, dict) else None
    if not isinstance(verdicts, list) or not verdicts:
        return 10

    # --allow-drift only relaxes metric agreement. Every selected node must
    # still finish normally and produce an actual recorded-vs-fresh comparison.
    if not all(reexec_verdict_compared(verdict) for verdict in verdicts):
        return 10
    if not args.allow_drift and not all(
        reexec_verdict_passed(verdict) for verdict in verdicts
    ):
        return 10
    return 0


def cmd_bundle(args: argparse.Namespace) -> int:
    """Package an ARA into a portable gzip tarball — the ``git bundle`` analog.

    Pre-flight: unless ``--no-verify`` is set, refuse when
    ``verify_manifest_lock`` reports the ARA is ``tampered`` or ``unlocked``
    — a bundled artifact must be provably intact end-to-end. On success the
    tarball is written atomically (``<dest>.tmp`` → ``os.replace``) so an
    interrupted run never leaves a half-written archive at ``dest``.
    """
    from ai_scientist.utils.ara_manifest_lock import verify_manifest_lock
    from ai_scientist.utils.ara_storage import ARAStorageError, bundle_selection

    ara_root = _resolve_ara_root(args.ara)
    dest = Path(args.dest).expanduser().resolve()

    # Refuse writing back into the ARA itself — that would recurse the tarball
    # into its own input on the next `bundle` call.
    try:
        dest.parent.resolve().relative_to(ara_root)
    except ValueError:
        pass
    else:
        print(
            f"[ara-bundle] refusing: dest {dest} is inside ARA {ara_root}",
            file=sys.stderr,
        )
        return 2

    if not args.no_verify:
        report = verify_manifest_lock(ara_root)
        state = report.get("state")
        if state in ("tampered", "unlocked"):
            print(
                f"[ara-bundle] refusing: state={state}, "
                f"detail={report.get('detail')}. Pass --no-verify to override.",
                file=sys.stderr,
            )
            return 2

    if dest.exists() and not args.force:
        print(
            f"[ara-bundle] refusing: dest already exists at {dest} "
            f"(pass --force to overwrite)",
            file=sys.stderr,
        )
        return 2

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")

    try:
        selection = bundle_selection(
            ara_root,
            profile=args.profile,
            node_ids=args.node,
            claim_ids=args.claim,
        )
    except ARAStorageError as exc:
        print(f"[ara-bundle] refused: {exc}", file=sys.stderr)
        return 2
    if selection["missing_object_refs"] and not args.allow_incomplete:
        print(
            "[ara-bundle] refusing incomplete closure; missing objects: "
            + ", ".join(selection["missing_object_refs"][:8])
            + (" ..." if len(selection["missing_object_refs"]) > 8 else ""),
            file=sys.stderr,
        )
        return 2

    lock = _load_json(ara_root / "manifest.lock") or {}
    bundle_manifest = {
        "schema": "ara.bundle.v1",
        "created_at": _now_iso(),
        "profile": selection["profile"],
        "source_manifest_hash": lock.get("manifest_hash"),
        "selected_nodes": selection["selected_nodes"],
        "selected_claims": selection["selected_claims"],
        "included_paths": selection["paths"],
        "object_refs": selection["object_refs"],
        "missing_object_refs": selection["missing_object_refs"],
        "complete": not selection["missing_object_refs"],
    }

    file_count = 0
    try:
        with tarfile.open(tmp, "w:gz") as tar:
            for relative in selection["paths"]:
                source = ara_root / relative
                if source.is_file():
                    tar.add(
                        str(source),
                        arcname=str(Path(ara_root.name) / relative),
                        recursive=False,
                    )
            bundle_bytes = json.dumps(
                bundle_manifest,
                indent=2,
                ensure_ascii=False,
                default=str,
            ).encode("utf-8")
            info = tarfile.TarInfo(str(Path(ara_root.name) / "bundle.manifest.json"))
            info.size = len(bundle_bytes)
            info.mtime = int(datetime.now(timezone.utc).timestamp())
            info.mode = 0o644
            tar.addfile(info, io.BytesIO(bundle_bytes))
            # Count members after the fact so the log matches the archive.
            file_count = len(tar.getmembers())
    except OSError as exc:
        # Clean up partial temp file so retries start clean.
        try:
            tmp.unlink()
        except OSError:
            pass
        print(f"[ara-bundle] tarball write failed: {exc}", file=sys.stderr)
        return 2

    os.replace(tmp, dest)
    try:
        size_bytes = dest.stat().st_size
    except OSError:
        size_bytes = 0
    print(
        f"[ara-bundle] profile={selection['profile']} complete={bundle_manifest['complete']}"
    )
    print(f"[ara-bundle] wrote {dest} ({size_bytes} bytes, {file_count} files)")
    return 0


def cmd_storage_report(args: argparse.Namespace) -> int:
    """Report physical size, logical duplication, and CAS reachability."""

    from ai_scientist.utils.ara_storage import ARAStorageError, storage_report

    ara_root = _resolve_ara_root(args.ara)
    try:
        report = storage_report(ara_root)
    except ARAStorageError as exc:
        print(f"[ara-storage] {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False, default=str))
        return 0
    print(f"# storage  {ara_root}")
    print(f"Files:             {report['files']}")
    print(f"Physical bytes:    {report['physical_bytes']}")
    print(f"Allocated bytes:   {report['allocated_bytes']}")
    print(f"Logical bytes:     {report['logical_bytes']}")
    print(f"Duplicate bytes:   {report['duplicate_logical_bytes']}")
    objects = report["objects"]
    print(
        "CAS objects:        "
        f"{objects['count']} "
        f"({objects['reachable']} reachable, {objects['unreachable']} unreachable)"
    )
    print(f"Reclaimable bytes: {objects['unreachable_bytes']}")
    if report["by_category"]:
        print("\n## categories")
        for name, row in report["by_category"].items():
            print(
                f"  {name:<20} files={row['files']:<6} "
                f"physical={row['physical_bytes']:<10} logical={row['logical_bytes']}"
            )
    return 0


def cmd_pin(args: argparse.Namespace) -> int:
    """Manage GC roots using the existing caller-local refs namespace."""

    from ai_scientist.utils.ara_refs import RefError, delete_ref, list_refs, set_ref

    ara_root = _resolve_ara_root(args.ara)
    if args.list:
        rows = [r for r in list_refs(ara_root) if r.name.startswith("pins/")]
        if args.json:
            print(
                json.dumps(
                    [
                        {"name": r.name.removeprefix("pins/"), "target": r.target}
                        for r in rows
                    ],
                    indent=2,
                    ensure_ascii=False,
                )
            )
        else:
            for row in rows:
                print(f"{row.name.removeprefix('pins/')}  {row.target}")
        return 0
    if not args.name:
        print("[ara-pin] --name is required for --set/--delete", file=sys.stderr)
        return 2
    ref_name = f"pins/{args.name.strip('/')}"
    if args.set:
        try:
            path = set_ref(ara_root, ref_name, args.set)
        except RefError as exc:
            print(f"[ara-pin] refused: {exc}", file=sys.stderr)
            return 2
        print(f"[ara-pin] {args.name} -> {args.set}  ({path})")
        return 0
    if args.delete:
        if not delete_ref(ara_root, ref_name):
            print(f"[ara-pin] pin {args.name!r} is not set", file=sys.stderr)
            return 3
        print(f"[ara-pin] deleted {args.name}")
        return 0
    print("[ara-pin] choose one of --set, --delete, or --list", file=sys.stderr)
    return 2


def cmd_gc(args: argparse.Namespace) -> int:
    """Plan, quarantine, restore, or explicitly purge unreachable objects."""

    from ai_scientist.utils.ara_storage import (
        ARAStorageError,
        apply_gc_plan,
        create_gc_plan,
        purge_quarantine,
        restore_quarantine,
    )

    try:
        if args.apply:
            result = apply_gc_plan(args.apply)
        elif args.restore:
            result = restore_quarantine(args.restore)
        elif args.purge:
            result = purge_quarantine(
                args.purge,
                grace_seconds=args.purge_grace_seconds,
            )
        else:
            ara_root = _resolve_ara_root(args.ara)
            result = create_gc_plan(
                ara_root,
                grace_seconds=args.grace_seconds,
                write=True,
            )
    except ARAStorageError as exc:
        print(f"[ara-gc] refused: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    return 0


def cmd_compact(args: argparse.Namespace) -> int:
    """Create a compacted successor without mutating the source ARA."""

    from ai_scientist.utils.ara_compact import compact_ara
    from ai_scientist.utils.ara_storage import ARAStorageError

    ara_root = _resolve_ara_root(args.ara)
    try:
        result = compact_ara(
            ara_root,
            args.dest,
            drop_derived=not args.keep_derived,
        )
    except ARAStorageError as exc:
        print(f"[ara-compact] refused: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    return 0


def cmd_hydrate(args: argparse.Namespace) -> int:
    """Restore local object views from the project-level shared CAS."""

    from ai_scientist.utils.ara_storage import ARAStorageError, hydrate_objects

    ara_root = _resolve_ara_root(args.ara)
    try:
        result = hydrate_objects(ara_root, hashes=args.hash)
    except ARAStorageError as exc:
        print(f"[ara-hydrate] refused: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    return 0 if result["complete"] or args.allow_missing else 3


def cmd_catalog(args: argparse.Namespace) -> int:
    """Show or rebuild the disposable semantic query index."""

    from ai_scientist.utils.ara_catalog import (
        catalog_status,
        rebuild_semantic_catalog,
    )

    ara_root = _resolve_ara_root(args.ara)
    try:
        result = (
            rebuild_semantic_catalog(ara_root)
            if args.rebuild
            else catalog_status(ara_root)
        )
    except (FileNotFoundError, OSError, ValueError) as exc:
        print(f"[ara-catalog] {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    return 0 if args.rebuild or result.get("fresh") else 3


def cmd_context(args: argparse.Namespace) -> int:
    """Compile the smallest task-specific view over all stored information."""

    from ai_scientist.utils.ara_context import (
        ARAContextError,
        compile_context_pack,
        persist_context_pack,
        render_context_pack_for_prompt,
    )

    ara_root = _resolve_ara_root(args.ara)
    try:
        decision = None
        decision_json = getattr(args, "decision_json", None)
        if decision_json:
            decision = json.loads(decision_json)
            if not isinstance(decision, dict):
                raise ValueError("--decision-json must contain a JSON object")
        pack = compile_context_pack(
            ara_root,
            intent=args.intent,
            node_id=args.node,
            claim_id=args.claim,
            budget_tokens=args.budget,
            decision=decision,
        )
    except (ARAContextError, FileNotFoundError, OSError, ValueError) as exc:
        print(f"[ara-context] {exc}", file=sys.stderr)
        return 2
    if args.receipt:
        pack["persisted_ref"] = persist_context_pack(
            ara_root,
            pack,
            consumer=pack.get("consumer"),
        )
    if args.json:
        print(json.dumps(pack, indent=2, ensure_ascii=False, default=str))
    else:
        print(render_context_pack_for_prompt(pack, allow_incomplete=True))
    return 0 if pack.get("complete") or args.allow_incomplete else 3


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fork or re-execute a node from an Agent-Native Research Artifact.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    inspect_p = sub.add_parser("inspect", help="Print a node's recorded metadata.")
    inspect_p.add_argument(
        "--ara", required=True, help="Path to the ARA directory or manifest.json"
    )
    inspect_p.add_argument("--node-id", required=True)
    inspect_p.set_defaults(func=cmd_inspect)

    exec_p = sub.add_parser("exec", help="Re-execute a node and compare metrics.")
    exec_p.add_argument("--ara", required=True)
    exec_p.add_argument("--node-id", required=True)
    exec_p.add_argument(
        "--python", default=None, help="Python interpreter (default: current)"
    )
    exec_p.add_argument("--cwd", default=None, help="Override the working directory")
    exec_p.add_argument("--timeout", type=int, default=1800)
    exec_p.add_argument("--tolerance", type=float, default=1e-3)
    exec_p.add_argument(
        "--allow-nonzero", action="store_true", help="Don't fail on non-zero exit"
    )
    exec_p.add_argument(
        "--allow-metric-drift",
        action="store_true",
        help="Don't fail when the fresh metric drifts beyond tolerance",
    )
    exec_p.set_defaults(func=cmd_exec)

    fork_p = sub.add_parser(
        "fork", help="Copy a node bundle to a new directory to seed further work."
    )
    fork_p.add_argument("--ara", required=True)
    fork_p.add_argument("--node-id", required=True)
    fork_p.add_argument("--dest", required=True)
    fork_p.add_argument("--force", action="store_true")
    fork_p.set_defaults(func=cmd_fork)

    freeze_p = sub.add_parser(
        "freeze", help="Snapshot the current interpreter's pip freeze into env/."
    )
    freeze_p.add_argument("--ara", required=True)
    freeze_p.set_defaults(func=cmd_freeze)

    env_p = sub.add_parser(
        "env",
        help="Dump a JSON summary of env/ (bfts_config, model_fingerprint, requirements.freeze).",
    )
    env_p.add_argument("--ara", required=True)
    env_p.set_defaults(func=cmd_env)

    validate_p = sub.add_parser(
        "validate", help="Check an ARA against the protocol schema."
    )
    validate_p.add_argument("--ara", required=True)
    validate_p.add_argument(
        "--strict", action="store_true", help="Promote warnings to errors"
    )
    validate_p.add_argument(
        "--level",
        choices=["index", "trace", "replay", "verify"],
        default="index",
        help="Require an explicit scientific sufficiency level (default: index).",
    )
    validate_p.set_defaults(func=cmd_validate)

    graph_p = sub.add_parser(
        "graph",
        help="Inspect the exploration DAG and optionally write/open exploration_graph.html.",
    )
    graph_p.add_argument("--ara", required=True)
    graph_p.add_argument("--json", action="store_true")
    graph_p.add_argument(
        "--write-html",
        action="store_true",
        help="Regenerate exploration_graph.html and exploration_graph.summary.json.",
    )
    graph_p.add_argument(
        "--open",
        action="store_true",
        help="Regenerate and open exploration_graph.html in the default browser.",
    )
    graph_p.set_defaults(func=cmd_graph)

    verify_p = sub.add_parser(
        "verify",
        help="Batch re-execute selected nodes and diff fresh vs recorded metrics.",
    )
    verify_p.add_argument("--ara", required=True)
    verify_p.add_argument(
        "--node-ids",
        nargs="*",
        default=None,
        help="Specific node ids to verify. Omit for the top-metric picks.",
    )
    verify_p.add_argument(
        "--limit", type=int, default=3, help="Max nodes to pick automatically"
    )
    verify_p.add_argument("--include-buggy", action="store_true")
    verify_p.add_argument("--python", default=None)
    verify_p.add_argument("--timeout", type=int, default=900)
    verify_p.add_argument("--tolerance", type=float, default=1e-3)
    verify_p.add_argument(
        "--allow-drift",
        action="store_true",
        help="Exit zero even when no fresh metric matches the recorded one within tolerance.",
    )
    verify_p.set_defaults(func=cmd_verify)

    diff_p = sub.add_parser(
        "diff",
        help="Structural diff of two ARAs (manifest, nodes, prompts, pipeline).",
    )
    diff_p.add_argument("--ara", required=True, help="First ARA (a)")
    diff_p.add_argument("--other", required=True, help="Second ARA (b)")
    diff_p.add_argument("--json", action="store_true", help="Machine-readable output")
    diff_p.add_argument(
        "--exit-code-on-diff",
        action="store_true",
        help="Exit non-zero when any material difference is found (useful in CI)",
    )
    diff_p.add_argument(
        "--only-node",
        metavar="ID",
        default=None,
        help="Filter node lists to entries with this id (exits rc=3 if absent).",
    )
    diff_p.add_argument(
        "--limit-nodes",
        type=int,
        default=None,
        metavar="N",
        help="Truncate each of added/removed/changed to N entries. Summary "
        "counts remain accurate; JSON output gains a `truncated` field.",
    )
    diff_p.add_argument(
        "--stat",
        action="store_true",
        help="Emit a one-line whole-ARA summary for scripts/CI dashboards "
        "instead of the multi-section report. With --json, emit a single "
        "JSON object of the same counts. --only-node and --limit-nodes "
        "are silently ignored (this flag is a whole-ARA summary).",
    )
    diff_p.set_defaults(func=cmd_diff)

    log_p = sub.add_parser(
        "log",
        help="Commit-log view: manifest revisions + provenance ancestry.",
    )
    log_p.add_argument("--ara", required=True)
    log_p.add_argument("--json", action="store_true")
    log_p.add_argument(
        "--node",
        metavar="ID",
        default=None,
        help="Focus on one node's in-ARA ancestry (parent_id chain, leaf → root). "
        "Exits rc=3 when the id isn't in exploration_graph.json.",
    )
    log_p.set_defaults(func=cmd_log)

    verify_lock_p = sub.add_parser(
        "verify-lock",
        help="Check that manifest.json still matches manifest.lock (immutability audit).",
    )
    # --ara (single) and --project (sweep) are mutually exclusive; argparse
    # itself emits a predictable SystemExit(2) when neither/both are given.
    verify_lock_target = verify_lock_p.add_mutually_exclusive_group(required=True)
    verify_lock_target.add_argument(
        "--ara", help="Path to a single ARA directory or manifest.json."
    )
    verify_lock_target.add_argument(
        "--project",
        help="Project directory whose ara/ subtree will be swept (requires --all).",
    )
    verify_lock_p.add_argument(
        "--all",
        action="store_true",
        help="With --project, emit a per-ARA state summary across <project>/ara/.",
    )
    verify_lock_p.add_argument(
        "--json", action="store_true", help="Emit the raw report dict as JSON."
    )
    verify_lock_p.set_defaults(func=cmd_verify_lock)

    history_p = sub.add_parser(
        "history",
        help="Render the manifest revision chain (lock + manifest.history.jsonl).",
    )
    history_p.add_argument("--ara", required=True)
    history_p.add_argument(
        "--json",
        action="store_true",
        help="Emit rows as a JSON array (full hashes preserved).",
    )
    history_p.add_argument(
        "--limit",
        type=int,
        default=None,
        metavar="N",
        help="Show only the last N revisions (row 0 / base is always shown).",
    )
    history_p.set_defaults(func=cmd_history)

    show_p = sub.add_parser(
        "show",
        help="Dump a node's full metadata as JSON (machine-readable inspect).",
    )
    show_p.add_argument("--ara", required=True)
    show_p.add_argument("--node", required=True, help="Node id to dump.")
    show_p.add_argument(
        "--term-tail",
        type=int,
        default=4000,
        metavar="N",
        help="Limit term_out.log tail to N bytes (default 4000; 0 = empty).",
    )
    show_p.add_argument(
        "--terse",
        action="store_true",
        help="Omit large text blobs (code, term_out_tail) — shape-only view.",
    )
    show_p.set_defaults(func=cmd_show)

    describe_p = sub.add_parser(
        "describe",
        help="Compact human overview of an ARA (idea, counts, top metric, lock, ancestors).",
    )
    describe_p.add_argument("--ara", required=True)
    describe_p.add_argument(
        "--json", action="store_true", help="Emit the overview as a JSON object."
    )
    describe_p.set_defaults(func=cmd_describe)

    assess_p = sub.add_parser(
        "assess", help="Assess ARA origin, supported uses, and optional content comparison."
    )
    assess_p.add_argument("--ara", required=True, help="Local ARA or unpacked ARA bundle")
    assess_p.add_argument("--against", help="Second ARA for a content-based comparison")
    assess_p.set_defaults(func=cmd_assess)

    list_p = sub.add_parser(
        "list",
        help="Enumerate every ARA under <project>/ara/ with a one-line summary.",
    )
    list_p.add_argument(
        "--project",
        required=True,
        help="Project directory whose ara/ subtree will be enumerated.",
    )
    list_p.add_argument(
        "--json",
        action="store_true",
        help="Emit entries as a JSON array (full hashes preserved).",
    )
    list_p.set_defaults(func=cmd_list)

    hash_check_p = sub.add_parser(
        "hash-check",
        help="Recompute each node's content_hash from disk and report drift.",
    )
    hash_check_target = hash_check_p.add_mutually_exclusive_group(required=True)
    hash_check_target.add_argument("--ara")
    hash_check_target.add_argument(
        "--project",
        help="Project directory whose ara/ subtree will be swept (requires --all).",
    )
    hash_check_p.add_argument(
        "--all",
        action="store_true",
        help="With --project, walk every ARA and aggregate per-node states.",
    )
    hash_check_p.add_argument(
        "--json",
        action="store_true",
        help="Emit entries as a JSON array (full hashes preserved).",
    )
    hash_check_p.set_defaults(func=cmd_hash_check)

    claims_p = sub.add_parser(
        "claims",
        help="Enumerate `\\claimref`-derived claim files with linked node metadata.",
    )
    claims_p.add_argument("--ara", required=True)
    claims_p.add_argument(
        "--json",
        action="store_true",
        help="Emit rows as a JSON array (full hashes + full assertion text).",
    )
    claims_p.add_argument(
        "--node",
        metavar="ID",
        default=None,
        help="Filter to claims linked to this node id (rc=3 when none match).",
    )
    claims_p.set_defaults(func=cmd_claims)

    refs_p = sub.add_parser(
        "refs",
        help="git-style local refs stored under <ara>/refs/.",
    )
    refs_p.add_argument("--ara", required=True)
    refs_p.add_argument(
        "--set",
        nargs=2,
        metavar=("NAME", "TARGET"),
        help="Create or update a ref pointing at TARGET (a content hash).",
    )
    refs_p.add_argument("--get", metavar="NAME", help="Print a ref's target and exit.")
    refs_p.add_argument("--delete", metavar="NAME", help="Remove a ref.")
    refs_p.add_argument("--json", action="store_true", help="Machine-readable listing.")
    refs_p.add_argument(
        "--prefix",
        metavar="PATH",
        default=None,
        help="Filter list mode to refs whose name starts with PATH "
        "(git-style; use trailing slash to scope a namespace).",
    )
    refs_p.set_defaults(func=cmd_refs)

    provenance_p = sub.add_parser(
        "provenance",
        help="Reverse-lookup: find every ARA under <project>/ara/ that references a hash.",
    )
    provenance_p.add_argument(
        "--hash", required=True, help="Full content hash string, e.g. sha256:<hex>."
    )
    provenance_p.add_argument(
        "--project",
        required=True,
        help="Project directory whose ara/ subtree will be swept.",
    )
    provenance_p.add_argument(
        "--json",
        action="store_true",
        help="Emit hits as a JSON array (full hashes preserved).",
    )
    provenance_p.set_defaults(func=cmd_provenance)

    bundle_p = sub.add_parser(
        "bundle",
        help="Package an ARA into a portable gzip tarball (git-bundle analog).",
    )
    bundle_p.add_argument(
        "--ara", required=True, help="Path to the ARA directory or manifest.json."
    )
    bundle_p.add_argument(
        "--dest", required=True, help="Output tarball path (e.g. out.tar.gz)."
    )
    bundle_p.add_argument(
        "--force", action="store_true", help="Overwrite --dest if it already exists."
    )
    bundle_p.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip the pre-flight verify_manifest_lock check.",
    )
    bundle_p.add_argument(
        "--profile",
        choices=("index", "fork", "reproduce", "audit"),
        default="audit",
        help="Reachability profile to package (default: audit, compatible with full bundles).",
    )
    bundle_p.add_argument(
        "--node",
        action="append",
        default=None,
        help="Node to include for fork/reproduce profiles; repeatable.",
    )
    bundle_p.add_argument(
        "--claim",
        action="append",
        default=None,
        help="Claim whose evidence node should be included; repeatable.",
    )
    bundle_p.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="Write a bundle even when selected CAS references are unavailable.",
    )
    bundle_p.set_defaults(func=cmd_bundle)

    storage_p = sub.add_parser(
        "storage-report",
        help="Report ARA size, duplicate payloads, and reachable/unreachable CAS objects.",
    )
    storage_p.add_argument("--ara", required=True)
    storage_p.add_argument("--json", action="store_true")
    storage_p.set_defaults(func=cmd_storage_report)

    pin_p = sub.add_parser(
        "pin",
        help="Manage refs/pins/* roots that storage GC must preserve.",
    )
    pin_p.add_argument("--ara", required=True)
    pin_p.add_argument("--name", default=None, help="Pin name below refs/pins/.")
    pin_action = pin_p.add_mutually_exclusive_group(required=True)
    pin_action.add_argument("--set", metavar="HASH", help="Pin a content hash.")
    pin_action.add_argument(
        "--delete", action="store_true", help="Delete the named pin."
    )
    pin_action.add_argument("--list", action="store_true", help="List all pins.")
    pin_p.add_argument("--json", action="store_true")
    pin_p.set_defaults(func=cmd_pin)

    gc_p = sub.add_parser(
        "gc",
        help="Plan or apply recoverable collection of unreachable CAS objects.",
    )
    gc_action = gc_p.add_mutually_exclusive_group(required=True)
    gc_action.add_argument("--ara", help="Create a GC plan for this ARA.")
    gc_action.add_argument(
        "--apply", metavar="PLAN", help="Move a plan's objects to quarantine."
    )
    gc_action.add_argument(
        "--restore", metavar="RECEIPT", help="Restore quarantined objects."
    )
    gc_action.add_argument(
        "--purge", metavar="RECEIPT", help="Permanently purge a quarantine."
    )
    gc_p.add_argument(
        "--grace-seconds",
        type=int,
        default=0,
        help="Only plan unreferenced objects at least this old.",
    )
    gc_p.add_argument(
        "--purge-grace-seconds",
        type=int,
        default=86400,
        help="Minimum quarantine age before permanent purge (default: 86400).",
    )
    gc_p.set_defaults(func=cmd_gc)

    compact_p = sub.add_parser(
        "compact",
        help="Create a compacted successor ARA; the source is never modified.",
    )
    compact_p.add_argument("--ara", required=True)
    compact_p.add_argument("--dest", required=True)
    compact_p.add_argument(
        "--keep-derived",
        action="store_true",
        help="Keep regenerable exploration_graph HTML/summary files.",
    )
    compact_p.set_defaults(func=cmd_compact)

    hydrate_p = sub.add_parser(
        "hydrate",
        help="Restore missing local CAS objects from <project>/.ara-store.",
    )
    hydrate_p.add_argument("--ara", required=True)
    hydrate_p.add_argument(
        "--hash",
        action="append",
        default=None,
        help="Specific object hash to restore; repeatable. Defaults to all referenced hashes.",
    )
    hydrate_p.add_argument("--allow-missing", action="store_true")
    hydrate_p.set_defaults(func=cmd_hydrate)

    catalog_p = sub.add_parser(
        "catalog",
        help="Inspect or rebuild the derived semantic catalog used by context compilation.",
    )
    catalog_p.add_argument("--ara", required=True)
    catalog_p.add_argument("--rebuild", action="store_true")
    catalog_p.set_defaults(func=cmd_catalog)

    context_p = sub.add_parser(
        "context",
        help="Compile a bounded task view for an experiment, decision, writer, reviewer, or executor.",
    )
    context_p.add_argument("--ara", required=True)
    context_p.add_argument(
        "--intent",
        required=True,
        choices=("continue", "write", "audit", "reproduce", "decide"),
    )
    context_p.add_argument("--node", default=None, help="Target node id.")
    context_p.add_argument("--claim", default=None, help="Target claim id.")
    context_p.add_argument(
        "--decision-json",
        help="Decision inputs as one JSON object; used with --intent decide.",
    )
    context_p.add_argument(
        "--budget",
        type=int,
        default=12000,
        help="Approximate token budget; hard execution/evidence closure is never trimmed.",
    )
    context_p.add_argument("--json", action="store_true")
    context_p.add_argument(
        "--receipt",
        action="store_true",
        help="Persist the exact ContextPack and a consumption-ready receipt.",
    )
    context_p.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="Exit zero even when the pack reports reproduction/evidence blockers.",
    )
    context_p.set_defaults(func=cmd_context)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
