"""Read-only ARA identity, declared capabilities, and content comparison."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ai_scientist.protocol import validate_ara
from ai_scientist.protocol.hashing import hash_manifest
from ai_scientist.utils.ara_manifest_lock import verify_manifest_lock
from ai_scientist.utils.ara_paths import validate_node_id

SCHEMA = "xscientist.ara-asset-assessment.v1"
_HASH = re.compile(r"sha256:[0-9a-f]{64}")
_PROFILES = {"index", "fork", "reproduce", "audit"}
_USES = {"inspect": "index", "audit": "trace", "fork": "replay", "reproduce": "replay"}


def _digest(value: Any) -> str | None:
    return value if isinstance(value, str) and _HASH.fullmatch(value) else None


def _read_object(path: Path, *, optional: bool = False) -> dict[str, Any]:
    if path.is_symlink():
        raise ValueError(f"{path.name} must be a regular file")
    if optional and not path.exists():
        return {}
    if not path.is_file():
        raise ValueError(f"{path.name} must be a regular file")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as exc:
        raise ValueError(f"{path.name} is unreadable") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return value


def _directory_report(root: Path) -> tuple[dict[str, Any], dict[str, str]]:
    manifest = _read_object(root / "manifest.json")
    graph = _read_object(root / "exploration_graph.json")
    nodes = graph.get("nodes")
    if not isinstance(nodes, list):
        raise ValueError("exploration_graph.json must contain a node list")

    node_hashes = {}
    for node in nodes:
        if not isinstance(node, dict):
            raise ValueError("exploration graph nodes must be objects")
        node_id = validate_node_id(node.get("id"))
        if node_id in node_hashes:
            raise ValueError("exploration graph contains duplicate node IDs")
        node_hashes[node_id] = _digest(node.get("content_hash"))

    _read_object(root / "manifest.lock", optional=True)
    manifest_hash = hash_manifest(manifest)
    lock = verify_manifest_lock(root)
    base_hash = _digest(lock["base_hash"]) if lock["ok"] else None
    if lock["current_hash"] and lock["current_hash"] != manifest_hash:
        raise ValueError("manifest changed during assessment")

    bundle_path = root / "bundle.manifest.json"
    bundle = _read_object(bundle_path, optional=True)
    transport: dict[str, Any] = {"kind": "directory"}
    if bundle_path.is_file():
        profile = bundle.get("profile")
        if (
            bundle.get("schema") != "ara.bundle.v1"
            or not isinstance(profile, str)
            or profile not in _PROFILES
        ):
            raise ValueError(
                "bundle.manifest.json has an unsupported schema or profile"
            )
        source_hash = _digest(bundle.get("source_manifest_hash"))
        transport = {
            "kind": "bundle",
            "profile": profile,
            "declared_complete": bundle.get("complete") is True,
            "source_manifest_hash": source_hash,
            "source_lock_matches": base_hash is not None and source_hash == base_hash,
        }

    provenance = manifest.get("provenance")
    provenance = provenance if isinstance(provenance, dict) else {}
    parents = provenance.get("parents")
    parent_rows = parents if isinstance(parents, list) else [provenance]
    parent_hashes = sorted(
        {
            digest
            for row in parent_rows
            if isinstance(row, dict)
            and (digest := _digest(row.get("parent_content_hash")))
        }
    )

    validation = validate_ara(root)
    levels = validation.conformance["levels"]
    capabilities = manifest.get("capabilities")
    capabilities = capabilities if isinstance(capabilities, dict) else {}
    declared = {
        use: value
        for use in (*_USES, "context")
        if isinstance(value := capabilities.get(use), str)
        and value in {"complete", "partial", "external", "unavailable"}
    }
    references = manifest.get("references")
    producer = references.get("producer") if isinstance(references, dict) else None
    report = {
        "declared_producer": (
            producer
            if isinstance(producer, str)
            and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", producer)
            else None
        ),
        "manifest_hash": manifest_hash,
        "base_manifest_hash": base_hash,
        "manifest_lock_state": lock["state"],
        "revision_count": lock["revision_count"],
        "transport": transport,
        "provenance": {
            "declared_parent_node_hashes": parent_hashes,
            "supersedes_manifest_hash": _digest(
                provenance.get("supersedes_manifest_hash")
            ),
        },
        "declared_capabilities": declared,
        "conformance": {
            "documents_valid": validation.ok,
            "achieved": validation.conformance["achieved"],
            "uses": {
                use: {
                    "level": level,
                    "met": (
                        validation.ok
                        and levels[level]["ok"]
                        and (bool(nodes) or level != "replay")
                    ),
                    "level_blockers": (
                        ["no_nodes_for_replay"]
                        if not nodes and level == "replay"
                        else levels[level]["blockers"]
                    ),
                }
                for use, level in _USES.items()
            },
        },
        "nodes_without_content_hash": sum(
            value is None for value in node_hashes.values()
        ),
    }
    return report, {
        key: value for key, value in node_hashes.items() if value is not None
    }


def assess_ara(
    source: str | Path, *, against: str | Path | None = None
) -> dict[str, Any]:
    """Assess local ARA metadata and optionally compare independently scoped snapshots."""
    left, left_nodes = _directory_report(Path(source))
    result = {"schema": SCHEMA, "asset": left}
    if against is None:
        return result

    right, right_nodes = _directory_report(Path(against))
    left_hashes = set(left_nodes.values())
    right_hashes = set(right_nodes.values())
    result["against"] = right
    result["comparison"] = {
        "same_manifest": left["manifest_hash"] == right["manifest_hash"],
        "shared_manifest_history_root": (
            left["base_manifest_hash"] is not None
            and left["base_manifest_hash"] == right["base_manifest_hash"]
        ),
        "shared_node_content_hashes": sorted(left_hashes & right_hashes),
        "only_in_asset_node_content_hashes": sorted(left_hashes - right_hashes),
        "only_in_against_node_content_hashes": sorted(right_hashes - left_hashes),
        "same_node_id_different_content": sorted(
            key
            for key in left_nodes.keys() & right_nodes.keys()
            if left_nodes[key] != right_nodes[key]
        ),
        "asset_declares_against_parent_nodes": sorted(
            set(left["provenance"]["declared_parent_node_hashes"]) & right_hashes
        ),
        "against_declares_asset_parent_nodes": sorted(
            set(right["provenance"]["declared_parent_node_hashes"]) & left_hashes
        ),
        "asset_declares_superseding_against": (
            left["provenance"]["supersedes_manifest_hash"] == right["manifest_hash"]
        ),
        "against_declares_superseding_asset": (
            right["provenance"]["supersedes_manifest_hash"] == left["manifest_hash"]
        ),
    }
    return result
