"""Paired metric checks use real checkpoints, frozen labels and CAS predictions."""

import hashlib
import json
import math
import shutil

import pytest

from ai_scientist.protocol.canonical_json import (
    canonical_content_hash,
    canonical_json_bytes,
)
from ai_scientist.utils.experiment_registry import (
    append_experiment_record,
    build_experiment_record,
)
from ai_scientist.utils.research_integrity import build_preregistration
from tests.test_confirmatory_campaign import _digest, _multi_task_plan
from tests.test_research_workflow import _repo
from tests.test_video_inspection import evidence as sample_video
from tests.test_video_retrieval import study, video_file
from xscientist.research_commands import (
    bind_experiment_trajectory,
    confirm_paper_research,
    save_evidence,
    save_experiment,
)
from xscientist.research_git import create_checkpoint

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="Git is required")
_IDS = ["heldout-A", "heldout-B", "heldout-C", "heldout-D"]
_TRUE = [0, 1, 1, 0]


def _freeze(root, metric):
    data = canonical_json_bytes({"sample_ids": _IDS, "y_true": _TRUE})
    digest = "sha256:" + hashlib.sha256(data).hexdigest()
    files = [{"path": "holdout.json", "size_bytes": len(data), "sha256": digest}]
    snapshot_id = canonical_content_hash({"files": files})
    snapshot = root / ".ara-store" / "datasets" / snapshot_id[7:]
    snapshot.mkdir(parents=True)
    path = snapshot / "holdout.json"
    path.write_bytes(data)
    path.chmod(0o444)
    snapshot.chmod(0o555)
    manifest = {
        "schema_version": "xscientist.data-contract.v1",
        "mode": "content_addressed_snapshot_read_only",
        "ready": True,
        "source_path_disclosed": False,
        "snapshot_id": snapshot_id,
        "file_count": 1,
        "total_bytes": len(data),
        "files": files,
        "scientific_boundary": "Immutable predictions test split",
    }
    manifest["manifest_hash"] = canonical_content_hash(manifest)
    (root / "00_config").mkdir()
    (root / "00_config" / "data_manifest.json").write_bytes(
        canonical_json_bytes(manifest)
    )
    plan, _ = _multi_task_plan()
    for task in plan["tasks"]:
        task["metric"] = metric
    draft = build_preregistration(
        {
            "idea_id": "paired-study",
            "title": "A controlled comparison.",
            "core_hypothesis": "The new method will outperform baseline-a.",
            "failure_criteria": ["No improvement over the declared baseline."],
        },
        plan,
    )
    (root / "research_plan.json").write_bytes(canonical_json_bytes(plan))
    (root / "preregistration.json").write_bytes(canonical_json_bytes(draft))
    create_checkpoint(
        root,
        stage="planning",
        subject="Freeze a comparison",
        only_paths=[
            "00_config/data_manifest.json",
            "research_plan.json",
            "preregistration.json",
        ],
    )
    result = confirm_paper_research(
        str(root),
        registered_by="lead-researcher",
        split_hashes={"task_0": digest, "task_1": _digest("a"), "task_2": _digest("b")},
        data_manifest_hash=manifest["manifest_hash"],
        data_snapshot_id=snapshot_id,
    )
    return result, digest


def paired_study(
    repo,
    *,
    metric="accuracy",
    candidate=(0, 1, 1, 1),
    baseline=(0, 0, 0, 0),
    baseline_changes=None,
    summary_changes=None,
    duplicate=False,
    second_seed=None,
):
    """Return the directly reviewable attempt and its committed evidence."""
    root = repo.path
    locked, split = _freeze(root, metric)
    config = {"candidate_version": "method-v2", "seed": 7}
    values = {}
    paths = {}
    for role, version, predictions in (
        ("candidate", "method-v2", candidate),
        ("baseline", "baseline-a", baseline),
    ):
        output = {
            "task_id": "task_0",
            "metric": metric,
            "dataset_split_hash": split,
            "version": version,
            "seed": 7,
            "sample_ids": _IDS,
            "y_pred": list(predictions),
        }
        if role == "baseline":
            output.update(baseline_changes or {})
        paths[role] = root / ".ara-store" / (role + ".json")
        paths[role].write_bytes(canonical_json_bytes(output))
        errors = [abs(y - p) for y, p in zip(_TRUE, predictions, strict=True)]
        if metric == "accuracy":
            values[role] = errors.count(0) / len(errors)
        elif metric == "mae":
            values[role] = sum(errors) / len(errors)
        else:
            mse = sum(e * e for e in errors) / len(errors)
            values[role] = math.sqrt(mse) if metric.casefold() == "rmse" else mse

    def bind_one(summary, record_id):
        attempt = save_experiment(
            str(root),
            summary=summary,
            status="completed",
            study_phase="confirmatory",
            task_id="task_0",
            plan_id=locked["related"][0].object_id,
            preregistration_id=locked["object"].object_id,
            producer_id="executor:sealed-runner",
            configuration=config,
            seeds=[config["seed"]],
            metrics={metric: values["candidate"]},
            result_artifact_paths=paths,
        )["object"].object_id
        payload = repo.get(attempt)["payload"]
        row = build_experiment_record(
            record_id=record_id,
            dataset="benchmark-v1",
            metric=metric,
            baseline_ref="baseline-a",
            config=config,
            seed=config["seed"],
            result_summary={
                "comparison": {
                    **values,
                    "delta": values["candidate"] - values["baseline"],
                    **(summary_changes or {}),
                }
            },
            artifacts={"artifact_hashes": payload["result_artifact_hashes"]},
            **{
                key: payload[key]
                for key in (
                    "task_id",
                    "status",
                    "study_phase",
                    "preregistration_id",
                    "protocol_fidelity_hash",
                    "adaptive_state_hash",
                    "research_state_hash",
                    "post_freeze_adaptation",
                    "dataset_split_hash",
                    "data_manifest_hash",
                    "data_snapshot_id",
                    "evidence_role",
                    "paired_control_task_id",
                    "intervention_variant",
                    "stress_condition",
                    "producer_id",
                )
            },
        )
        append_experiment_record(root, row)
        bind_experiment_trajectory(
            str(root), record_id=row["record_id"], attempt_id=attempt
        )
        return attempt

    attempt = bind_one("Private candidate summary.", "private-paired-case")
    if duplicate:
        bind_one("Reworded summary of the same case.", "same-measurement")
    if second_seed is not None:
        config = {**config, "seed": second_seed}
        for role, path in paths.items():
            output = json.loads(path.read_bytes())
            paths[role] = path.with_name(f"{role}-{second_seed}.json")
            paths[role].write_bytes(
                canonical_json_bytes({**output, "seed": second_seed})
            )
        bind_one("An independent seed.", "another-seed")
    evidence = save_evidence(
        str(root),
        result_summary="Private evidence.",
        attempt_ids=[attempt],
        metrics={metric: values["candidate"]},
    )["object"].object_id
    return attempt, evidence


def _measure(repo, *refs):
    from xscientist.research_git import _head, _repository_read_lock
    from xscientist.skill_library import _Snapshot
    from xscientist.skill_metrics import measure_skill_metrics

    with _repository_read_lock(repo.path):
        return measure_skill_metrics(
            _Snapshot(repo), head=_head(repo.path), target_refs=refs
        )


def test_different_attempt_ids_do_not_make_an_independent_comparison(tmp_path):
    repo = _repo(tmp_path)
    attempt, evidence = paired_study(repo, duplicate=True)
    attempts = {item["object_id"] for item in repo.objects(kind="experiment_attempt")}
    assert len(attempts) == 2 and attempt in attempts
    rows = _measure(repo, *attempts, evidence)
    assert len(rows) == 3 and all(row["status"] == "improved" for row in rows)
    assert len({row["comparison_hash"] for row in rows}) == 1


def test_recomputes_case_once_for_all_aliases_and_rechecks_sources(tmp_path):
    repo = _repo(tmp_path)
    attempt, evidence = paired_study(repo)
    another = save_evidence(
        str(repo.path),
        result_summary="A second view.",
        attempt_ids=[attempt],
        metrics={"accuracy": 0.75},
    )["object"].object_id
    false = save_evidence(
        str(repo.path),
        result_summary="A conflicting view.",
        attempt_ids=[attempt],
        metrics={"accuracy": 0.99},
    )["object"].object_id
    uncommitted = save_evidence(
        str(repo.path),
        result_summary="A draft.",
        attempt_ids=[attempt],
        metrics={"accuracy": 0.75},
        commit=False,
    )["object"].object_id
    before = repo.objects()
    rows = _measure(repo, attempt, evidence, another, false, uncommitted)
    assert before == repo.objects()
    assert len({row["comparison_hash"] for row in rows}) == 1
    assert {row["subject_ref"] for row in rows} == {
        attempt,
        evidence,
        another,
        false,
        uncommitted,
    }
    for row in rows:
        assert {row["subject_ref"], attempt} <= set(row["source_refs"])
        if row["subject_ref"] in (false, uncommitted):
            assert row["status"] == "unverified" and row["delta"] is None
            assert "metric" not in row
            assert "comparison_scope_hash" not in row
            continue
        assert row["status"] == "improved" and row["delta"] == 0.25
        assert row["direction"] == "higher_is_better" and row["sample_count"] == 4
        assert row["metric_hash"] == canonical_content_hash("accuracy")
        assert row["metric"] == "accuracy"
        assert row["comparison_scope_hash"] == canonical_content_hash(
            [
                "benchmark-v1",
                repo.get(attempt)["payload"]["dataset_split_hash"],
                "accuracy",
                "higher_is_better",
                "baseline-a",
            ]
        )
        assert row["reason_code"] == "paired_predictions_recomputed"
    for private in (
        "Private",
        "method-v2",
        "baseline-a",
        "benchmark-v1",
        "heldout-A",
        "private-paired-case",
        str(repo.path),
        "0.75",
    ):
        assert private not in json.dumps(rows)
    pointer = repo.get(attempt)["payload"]["result_artifacts"]["baseline"]
    stored = (
        repo.path
        / json.loads((repo.path / pointer["pointer_path"]).read_text())["store_relpath"]
    )
    registry = repo.path / "experiment_registry.jsonl"
    for path in (stored, registry):
        original = path.read_bytes()
        path.write_bytes(original.replace(b"0", b"1"))
        (row,) = _measure(repo, evidence)
        assert row["status"] == "unverified" and row["delta"] is None
        path.write_bytes(original)
    dataset = next((repo.path / ".ara-store" / "datasets").glob("*/holdout.json"))
    dataset.chmod(0o644)
    dataset.write_bytes(b"{}")
    assert _measure(repo, attempt)[0]["status"] == "unverified"


@pytest.mark.parametrize(
    ("metric", "candidate", "baseline", "status", "delta"),
    [
        ("mae", (0, 0, 0, 0), (0, 1, 1, 1), "regressed", -0.25),
        ("RMSE", (0, 1, 1, 1), (1, 0, 0, 1), "improved", 0.5),
        ("accuracy", (0, 0, 0, 0), (1, 1, 1, 1), "unchanged", 0.0),
    ],
)
def test_direction_and_ties_are_bound_to_the_locked_measurement(
    tmp_path, metric, candidate, baseline, status, delta
):
    repo = _repo(tmp_path)
    attempt, evidence = paired_study(
        repo, metric=metric, candidate=candidate, baseline=baseline
    )
    rows = _measure(repo, evidence, attempt)
    assert len(rows) == 2
    assert all(row["status"] == status and row["delta"] == delta for row in rows)
    assert all(row["metric"] == metric.casefold() for row in rows)


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        (
            {"baseline_changes": {"dataset_split_hash": _digest("c")}},
            "incomparable_predictions",
        ),
        ({"summary_changes": {"candidate": 1.0, "delta": 0.5}}, "measurement_mismatch"),
    ],
)
def test_even_committed_mismatched_predictions_or_invented_totals_are_unverified(
    tmp_path, changes, reason
):
    repo = _repo(tmp_path)
    attempt, evidence = paired_study(repo, **changes)
    for row in _measure(repo, attempt, evidence):
        assert row["status"] == "unverified" and row["delta"] is None
        assert "metric" not in row
        assert row["reason_code"] == reason


def test_video_and_unbound_notes_are_not_experiment_failures(study):
    repo, asset = study
    frame = sample_video(repo, asset)
    notes = [
        repo.record("evidence", {"summary": f"Note {i}."}).object_id for i in range(10)
    ]
    assert _measure(repo, frame, *notes) == []


@pytest.mark.parametrize(
    ("metric", "wrong"),
    [
        ("accuracy", "lower_is_better"),
        ("RMSE", "higher_is_better"),
        ("mae", "higher_is_better"),
        ("mse", "higher_is_better"),
    ],
)
def test_inverted_directions_are_never_applied(metric, wrong):
    from xscientist.skill_metrics import _direction

    with pytest.raises(ValueError, match="invalid_direction"):
        _direction({"metric": metric, "direction": wrong})
