from __future__ import annotations

import json
from pathlib import Path

from ai_scientist.apps import ara
from ai_scientist.protocol.schemas import schema_validator
from ai_scientist.utils.ara_manifest_lock import (
    append_manifest_revision,
    write_manifest_lock,
)


def _write(root: Path, name: str, data: dict) -> None:
    (root / name).write_text(json.dumps(data), encoding="utf-8")


def _asset(root: Path, *, digest: str, parents: list | None = None) -> str:
    root.mkdir()
    manifest = {
        "schema_version": "ara.v1",
        "created_at": "2026-12-13T00:00:00Z",
        "source_exp_dir": ".",
        "idea": {"name": root.name},
        "counts": {"nodes": 1},
        "references": {"producer": "test-adapter"},
        "capabilities": {"inspect": "complete", "reproduce": "external"},
    }
    if parents is not None:
        manifest["provenance"] = {"parents": parents}
    _write(root, "manifest.json", manifest)
    _write(
        root,
        "exploration_graph.json",
        {
            "schema_version": "ara.v1",
            "nodes": [
                {
                    "id": "n1",
                    "content_hash": digest,
                    "identity_profile": "ara.node-identity.v2",
                }
            ],
            "edges": [],
            "counts": {"nodes": 1, "edges": 0},
        },
    )
    lock = write_manifest_lock(root, manifest)
    return json.loads(lock.read_text())["manifest_hash"]


def test_assess_compares_across_producers_without_equating_node_ids(tmp_path, capsys):
    left, right = tmp_path / "base", tmp_path / "from-bundle"
    left_node = "sha256:" + "a" * 64
    right_node = "sha256:" + "b" * 64
    _asset(left, digest=left_node)
    base = _asset(
        right,
        digest=right_node,
        parents=[{"parent_content_hash": left_node, "role": "code"}],
    )
    _write(
        right,
        "bundle.manifest.json",
        {
            "schema": "ara.bundle.v1",
            "profile": "index",
            "source_manifest_hash": base,
            "complete": True,
        },
    )
    assert ara.main(["assess", "--ara", str(right), "--against", str(left)]) == 0
    result = json.loads(capsys.readouterr().out)
    schema_validator("ara_asset_assessment").validate(result)
    assert result["asset"]["transport"]["source_lock_matches"] is True
    assert result["asset"]["declared_capabilities"]["reproduce"] == "external"
    assert result["asset"]["conformance"]["uses"]["inspect"]["met"] is True
    assert result["asset"]["conformance"]["uses"]["reproduce"]["met"] is False
    assert result["comparison"]["shared_node_content_hashes"] == []
    assert result["comparison"]["same_node_id_different_content"] == ["n1"]
    assert result["comparison"]["asset_declares_against_parent_nodes"] == [left_node]
    assert str(tmp_path) not in json.dumps(result)
    assert not (left / "refs").exists()
    assert not (right / "refs").exists()


def test_assess_distinguishes_revision_root_from_current_manifest(tmp_path, capsys):
    asset = tmp_path / "source"
    base = _asset(asset, digest="sha256:" + "c" * 64)

    def change_capabilities(manifest):
        manifest["capabilities"]["inspect"] = "partial"

    append_manifest_revision(
        asset / "manifest.json",
        change_capabilities,
        reason="update declarations",
    )
    _write(
        asset,
        "bundle.manifest.json",
        {
            "schema": "ara.bundle.v1",
            "profile": "audit",
            "source_manifest_hash": "sha256:" + "e" * 64,
            "complete": True,
        },
    )
    assert ara.main(["assess", "--ara", str(asset)]) == 0
    report = json.loads(capsys.readouterr().out)
    schema_validator("ara_asset_assessment").validate(report)
    assert report["asset"]["base_manifest_hash"] == base
    assert report["asset"]["manifest_hash"] != base
    assert report["asset"]["manifest_lock_state"] == "revised"
    assert not report["asset"]["transport"]["source_lock_matches"]
