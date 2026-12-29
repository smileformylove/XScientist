#!/usr/bin/env python3
"""Inspect built wheel/sdist contents and smoke-import the wheel in isolation."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from email.parser import BytesParser
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from tools.engineering_checks import _project_version  # noqa: E402

ISOLATED_WHEEL_SMOKE_TIMEOUT_SECONDS = 120
RESEARCH_SMOKE_FILES = (
    "ai_scientist/protocol/schemas/research_run.schema.json",
    "xscientist/private_output.py",
    "xscientist/skill_causal.py",
    "xscientist/skill_metric_audit.py",
    "xscientist/skill_audit_holdout.py",
    "xscientist/skill_audit_rounds.py",
    "xscientist/skill_competition.py",
    "xscientist/skill_rollback.py",
    "xscientist/workflow_scope.py",
    "xscientist/workflow_autonomy.py",
    "xscientist/research_method_learning.py",
    "xscientist/research_method_assets.py",
    "xscientist/research_method_cli.py",
    "xscientist/research_trials.py",
    "xscientist/research_task_profile.py",
    "xscientist/research_experiment_design.py",
    "xscientist/research_transfer_evaluation.py",
    "xscientist/research_transfer_study.py",
    "xscientist/research_campaign.py",
    "xscientist/research_intervention_loop.py",
    "xscientist/research_asset_reuse.py",
    "xscientist/research_validation_cli.py",
    "xscientist/research_visual_semantics.py",
    "xscientist/research_operation_graph.py",
    "xscientist/research_operation_search.py",
    "xscientist/research_operation_program.py",
    "xscientist/research_continual_search.py",
    "xscientist/research_adaptive_risk.py",
    "xscientist/research_reuse_evolution.py",
    "xscientist/research_micro_repair.py",
    "xscientist/research_visual_fallback.py",
    "xscientist/research_operator_invention.py",
    "xscientist/research_net_reuse.py",
    "xscientist/research_incremental_reuse.py",
    "xscientist/research_image_representation.py",
    "xscientist/research_object_edit.py",
    "xscientist/research_object_compaction.py",
    "xscientist/research_object_measurement.py",
    "xscientist/research_scene_graph.py",
    "xscientist/research_scene_restore.py",
    "xscientist/research_delivery_budget.py",
    "xscientist/research_joint_reuse.py",
    "xscientist/research_semantic_reuse.py",
    "xscientist/research_semantic_audit.py",
    "xscientist/research_vector_hierarchy.py",
    "xscientist/research_vector_design.py",
    "xscientist/research_vector_allocation.py",
    "xscientist/research_vector_measurement.py",
    "xscientist/research_counterfactual_reuse.py",
    "xscientist/research_counterfactual_trajectory.py",
    "xscientist/research_visual_consensus.py",
    "xscientist/research_semantic_svg.py",
    "xscientist/research_svg_compaction.py",
    "xscientist/research_local_repair.py",
    "xscientist/research_detector_adapter.py",
    "xscientist/research_reuse_risk.py",
    "xscientist/research_semantic_feedback.py",
    "xscientist/research_transfer_guard.py",
    "xscientist/research_asset_contribution.py",
    "xscientist/research_proposals.py",
    "xscientist/research_proposal_agent.py",
    "xscientist/research_proposal_feedback.py",
    "xscientist/research_visual_review.py",
    "xscientist/research_visual_measurement.py",
    "xscientist/workflow_comparison.py",
    "xscientist/workflow_decoding.py",
    "xscientist/skill_evidence.py",
    "xscientist/skill_learning.py",
    "xscientist/skill_metrics.py",
    "xscientist/skill_outcomes.py",
    "xscientist/skill_reflection.py",
    "xscientist/skill_statistics.py",
    "xscientist/video_deep.py",
    "xscientist/video_events.py",
    "xscientist/video_continuous.py",
    "xscientist/video_motion.py",
    "xscientist/video_semantic.py",
    "xscientist/video_vectors.py",
)

# Run the same offline checks against pip's install target and the wheel
# extracted by the build test. No repository, model or optional extra needed.
RESEARCH_CLI_SMOKE = """
import contextlib
import io
from ai_scientist.protocol.schemas import schema_validator
from xscientist.cli import main as cli_main
from xscientist.skill_causal import evaluate_skill_causal, replay_skill_causal
from xscientist.skill_cli import parse_studies
from xscientist.skill_contribution import evaluate_skill_contribution
from xscientist.skill_evidence import evaluate_skill_evidence
from xscientist.skill_graph import parse_requirements
from xscientist.skill_improvement import revise
from xscientist.skill_learning import learn_skill_dependencies
from xscientist.skill_library import SkillLibrary
from xscientist.skill_metrics import measure_skill_metrics
from xscientist.skill_outcomes import skill_outcomes
from xscientist.skill_reflection import reflect_skill
from xscientist.skill_semantic import concept_similarity, terms
from xscientist.skill_statistics import aggregate_skill_contributions
from xscientist.video_catalog import search_video_observations
from xscientist.video_deep import LocalCLIPEncoder, index_video_deep, search_video_deep
from xscientist.video_events import search_video_events
from xscientist.video_semantic import index_video_semantic, search_video_semantic
from xscientist.video_vectors import index_video_vectors, search_video_vectors
from xscientist.workflow_decoding import workflow_response_format

assert all(callable(item) for item in (
    SkillLibrary.improve, SkillLibrary.contribution, revise,
    SkillLibrary.audit_rounds, workflow_response_format,
    SkillLibrary.revise_from_outcomes, SkillLibrary.causal, SkillLibrary.replay_causal,
    evaluate_skill_causal, replay_skill_causal,
    LocalCLIPEncoder, index_video_deep, search_video_deep, search_video_events,
    evaluate_skill_contribution, search_video_observations,
    SkillLibrary.dependencies, SkillLibrary.reflect, SkillLibrary.statistics,
    SkillLibrary.outcomes, skill_outcomes, measure_skill_metrics, evaluate_skill_evidence,
    learn_skill_dependencies, reflect_skill, aggregate_skill_contributions,
    index_video_semantic, search_video_semantic,
    index_video_vectors, search_video_vectors,
))
assert parse_studies(["full=left", "full=right"]) == {"full": ["left", "right"]}
first, second, third = ("rso-" + char * 16 for char in "abc")
assert parse_requirements([f"{second}={first}", f"{third}={second}"]) == {
    second: [first], third: [second],
}
assert concept_similarity(terms("timeline"), terms("video"), set()) > 0

run_validator = schema_validator("research_run")
hash_value = "sha256:" + "a" * 64
controls = {
    "versions": {"inspector": [first, second], "repair_planner": []},
    "requires": {}, "base_hash": hash_value, "responder_bound": True,
}
plan = {
    "protocol_kind": "xscientist.research-run.v1", "run_id": "smoke",
    "sequence": 0, "step_id": "workflow-start", "step_type": "plan",
    "status": "completed", "input_hash": hash_value, "output_hash": hash_value,
    "action_ref": None, "context_refs": [], "requires_human": False,
    "next_action": None, "step_hash": hash_value, "skill_mode": "automatic",
}
learned = {
    "role_requires": {"inspector": {second: [first]}, "repair_planner": {}},
    "dependency_hash": hash_value,
}
run_validator.validate(dict(plan, skill_controls=controls))
run_validator.validate(dict(plan, skill_controls={**controls, **learned}))
ranked_controls = dict(controls, outcome_hash=hash_value)
run_validator.validate(dict(plan, skill_controls=ranked_controls))
run_validator.validate(dict(plan, skill_controls={**ranked_controls, **learned}))
for invalid_hash in (None, hash_value[:-1], "sha256:" + "z" * 64):
    assert not run_validator.is_valid(dict(plan, skill_controls=dict(controls, outcome_hash=invalid_hash)))
for key, value in learned.items():
    assert not run_validator.is_valid(dict(plan, skill_controls={**controls, key: value}))

for command, options in (
    (("methods", "rank"), ("--domain", "--method", "--source-hash", "--transfer")),
    (("methods", "trial"), ("--decision-hash", "--observations", "--quality")),
    (("methods", "increment-lock"), ("--semantic-risk", "--joint-cost", "--counterfactual")),
    (("methods", "increment-audit"), ("--semantic-risk", "--joint-cost", "--counterfactual")),
    (("methods", "cite-action"), ("--asset", "--step", "--search-hash", "--confirmation-hash")),
    (("workflow", "run"), (
        "--autonomous", "--reference-paired-test", "--sampled-observations-only",
        "--requires", "--omit-skill", "--auto-improve", "--learn-dependencies", "--rank-by-outcomes",
        "--auto-revise-outcomes", "--auto-repair", "--compare-accuracy", "--require-paired-test", "--structured-output",
    )),
    (("skill", "retrieve"), ("--requires", "--learn-dependencies", "--rank-by-outcomes")),
    (("skill", "outcomes"), ("--version",)),
    (("skill", "revise-outcomes"), ("--version", "--no-commit")),
    (("workflow", "contracts"), ("--compare-accuracy",)),
    (("skill", "causal"), ("--version", "--attempt", "--model", "--blocks", "--task", "--out", "--auto-revise-audit")),
    (("skill", "revise-audit"), ("--version", "--receipt", "--receipt-hash", "--no-commit", "--fix")),
    (("skill", "audit-holdout"), ("--training-receipt", "--study", "--version", "--attempt", "--model", "--out", "--match-receipt", "--match-receipt-hash")),
    (("skill", "audit-competition"), ("--training-receipt", "--entry", "--model", "--min-rounds")),
    (("skill", "auto-rollback"), ("--version", "--apply")),
    (("skill", "observe"), ("--version", "--run", "--auto-rollback")),
    (("skill", "audit-holdout-replay"), ("--training-receipt", "--study", "--receipt", "--receipt-hash")),
    (("skill", "audit-rounds"), ("--version", "--training-receipt", "--round", "--min-rounds")),
    (("skill", "causal-replay"), ("--receipt", "--receipt-hash")),
    (("skill", "dependencies"), ("--domain", "--study")),
    (("skill", "statistics"), ("--study",)),
    (("skill", "reflect"), ("--version", "--run")),
    (("skill", "contribution"), ("--full-run", "--ablated-run")),
    (("skill", "improve"), ("--version", "--run")),
    (("video", "observations"), ("--query",)),
    (("video", "observe"), ("--motion", "--max-frames")),
    (("video", "action-request"), ("--asset", "--step", "--max-gap")),
    (("video", "search-actions"), ("--video-model-dir", "--track", "--target-box", "--review", "--review-hash", "--calibration", "--calibration-hash")),
    (("video", "calibrate-actions"), ("--negative", "--target-fpr")),
    (("video", "confirm-action"), ("--asset", "--step", "--search", "--search-hash", "--review", "--review-hash")),
    (("video", "index-semantic"), ("--asset", "--out")),
    (("video", "search-semantic"), ("--asset", "--index", "--index-hash", "--budget-tokens")),
    (("video", "index-deep"), ("--asset", "--model-dir", "--out", "--previous-index", "--previous-index-hash")),
    (("video", "search-deep"), ("--index", "--model-dir", "--image", "--evidence", "--hybrid", "--min-score")),
    (("video", "search-events"), ("--step", "--min-samples", "--max-gap", "--min-score", "--min-margin", "--temporal", "--max-peak-drop", "--high-precision", "--max-visual-drift", "--continuous")),
    (("video", "index-vectors"), ("--asset", "--out")),
    (("video", "search-vectors"), ("--index", "--asset", "--image", "--evidence", "--timestamp")),
):
    help_output = io.StringIO()
    with contextlib.redirect_stdout(help_output):
        try:
            help_exit = cli_main(["research", *command, "--help"])
        except SystemExit as exc:
            help_exit = exc.code
    assert help_exit == 0, (command, help_exit)
    for option in options:
        assert option in help_output.getvalue().split(), (command, option)
"""


def _find_one(dist_dir: Path, pattern: str) -> Path:
    matches = sorted(dist_dir.glob(pattern))
    if len(matches) != 1:
        raise ValueError(
            f"expected exactly one {pattern} in {dist_dir}, found {len(matches)}"
        )
    return matches[0]


def inspect_distribution(dist_dir: Path) -> tuple[Path, Path]:
    version = _project_version(REPOSITORY_ROOT)
    wheel = _find_one(dist_dir, f"xscientist-{version}-*.whl")
    sdist = _find_one(dist_dir, f"xscientist-{version}.tar.gz")
    errors: list[str] = []

    with zipfile.ZipFile(wheel) as archive:
        wheel_names = set(archive.namelist())
        metadata_name = next(
            (name for name in wheel_names if name.endswith(".dist-info/METADATA")),
            None,
        )
        if metadata_name is None:
            errors.append("wheel has no METADATA")
        else:
            metadata = BytesParser().parsebytes(archive.read(metadata_name))
            if metadata.get("Version") != version:
                errors.append("wheel version does not match xscientist/_version.py")
            if metadata.get("Requires-Python") != ">=3.10":
                errors.append("wheel Requires-Python must remain >=3.10")

        required_wheel = {
            *RESEARCH_SMOKE_FILES,
            "xscientist/__init__.py",
            "xscientist/cli.py",
            "ai_scientist/protocol/SPEC.md",
            "ai_scientist/protocol/schemas/manifest.schema.json",
            "ai_scientist/protocol/schemas/context_pack.schema.json",
            "ai_scientist/protocol/schemas/research_checkpoint.schema.json",
            "xscientist/research_git.py",
            "xscientist/research_cli.py",
            "xscientist/research_vcs.py",
            "xscientist/research_lifecycle.py",
            "xscientist/research_closure.py",
            "xscientist/research_rollout.py",
            "xscientist/research_actions.py",
            "xscientist/research_run.py",
            "xscientist/research_workflow.py",
            "ai_scientist/protocol/schemas/skill_event.schema.json",
            "xscientist/skill_cli.py",
            "xscientist/skill_contribution.py",
            "xscientist/skill_distill.py",
            "xscientist/skill_evaluation.py",
            "xscientist/skill_graph.py",
            "xscientist/skill_health.py",
            "xscientist/skill_improvement.py",
            "xscientist/skill_library.py",
            "xscientist/skill_lifecycle.py",
            "xscientist/skill_retrieval.py",
            "xscientist/skill_semantic.py",
            "ai_scientist/protocol/video.py",
            "ai_scientist/protocol/schemas/video_asset.schema.json",
            "ai_scientist/protocol/schemas/video_evidence.schema.json",
            "ai_scientist/protocol/schemas/video_inspection.schema.json",
            "ai_scientist/protocol/schemas/video_observation.schema.json",
            "ai_scientist/protocol/schemas/video_replay.schema.json",
            "ai_scientist/protocol/schemas/video_replay_grant.schema.json",
            "ai_scientist/protocol/schemas/video_text_index.schema.json",
            "ai_scientist/protocol/schemas/video_text_segments.schema.json",
            "ai_scientist/protocol/schemas/video_timeline.schema.json",
            "ai_scientist/protocol/schemas/video_workflow.schema.json",
            "xscientist/video_action_calibration.py",
            "xscientist/video_actions.py",
            "xscientist/video_alignment.py",
            "xscientist/video_catalog.py",
            "xscientist/video_cli.py",
            "xscientist/video_crops.py",
            "xscientist/video_cues.py",
            "xscientist/video_evidence.py",
            "xscientist/video_extractors.py",
            "xscientist/video_focus.py",
            "xscientist/video_inspection.py",
            "xscientist/video_native.py",
            "xscientist/video_observation.py",
            "xscientist/video_planning.py",
            "xscientist/video_policy_eval.py",
            "xscientist/video_region.py",
            "xscientist/video_replay.py",
            "xscientist/video_retrieval.py",
            "xscientist/video_seek_eval.py",
            "xscientist/video_shots.py",
            "xscientist/video_timeline.py",
            "xscientist/video_tracking.py",
            "xscientist/video_workflow.py",
            "xscientist/research_belief.py",
            "xscientist/research_authority.py",
            "xscientist/research_evolution.py",
            "xscientist/git_support.py",
            "xscientist/research_commands.py",
            "xscientist/demo.py",
            "xscientist/benchmark.py",
            "xscientist/evidence_index.py",
            "xscientist/completion.py",
            "xscientist/conformance.py",
            "xscientist/executor_manager.py",
            "xscientist/run_control.py",
            "xscientist/upgrade_check.py",
            "xscientist/usage_metrics.py",
            "xscientist/workspace_history.py",
            "xscientist/workspace_status.py",
            "ai_scientist/resources/configs/bfts_default.yaml",
            "ai_scientist/protocol/schemas/research_closure.schema.json",
            "ai_scientist/protocol/schemas/reproduction_receipt.schema.json",
            "ai_scientist/protocol/schemas/arft_coverage.schema.json",
            "ai_scientist/protocol/schemas/process_audit.schema.json",
            "ai_scientist/protocol/schemas/evidence_index.schema.json",
            "ai_scientist/protocol/schemas/benchmark_report_verification.schema.json",
            "ai_scientist/protocol/schemas/exploration_audit.schema.json",
            "ai_scientist/protocol/schemas/research_rollout.schema.json",
            "ai_scientist/protocol/schemas/research_rollout_audit.schema.json",
            "ai_scientist/protocol/schemas/research_action.schema.json",
            "ai_scientist/protocol/schemas/research_agent_workflow.schema.json",
            "ai_scientist/protocol/schemas/ara_asset_assessment.schema.json",
            "ai_scientist/utils/ara_assessment.py",
            "ai_scientist/protocol/schemas/belief_context.schema.json",
            "ai_scientist/protocol/schemas/belief_context_audit.schema.json",
        }
        missing = sorted(required_wheel - wheel_names)
        if missing:
            errors.append("wheel missing runtime assets: " + ", ".join(missing))
        leaked = sorted(
            name
            for name in wheel_names
            if name.startswith(("tests/", "tools/", "docs/"))
            or name.endswith(".pyc")
            or "/__pycache__/" in name
        )
        if leaked:
            errors.append(
                "wheel contains source-only/generated files: " + ", ".join(leaked[:5])
            )

    with tarfile.open(sdist) as archive:
        sdist_names = set(archive.getnames())
    root_prefix = f"xscientist-{version}/"
    required_sdist = {
        root_prefix + relative
        for relative in (
            *RESEARCH_SMOKE_FILES,
            "CHANGELOG.md",
            "CITATION.cff",
            "LICENSE",
            "README.md",
            "pyproject.toml",
            "mkdocs.yml",
            "tools/check_distribution.py",
            "tools/benchmark_first_run.py",
            "tools/engineering_checks.py",
            "docs/ENGINEERING.md",
            "docs/GETTING_STARTED.md",
        )
    }
    missing = sorted(required_sdist - sdist_names)
    if missing:
        errors.append("sdist missing maintenance assets: " + ", ".join(missing))

    if errors:
        raise RuntimeError("\n".join(errors))
    return wheel, sdist


def smoke_install(wheel: Path, *, install_deps: bool = True) -> None:
    with tempfile.TemporaryDirectory(prefix="xscientist_wheel_check_") as td:
        root = Path(td)
        target = root / "site"
        install_command = [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "--target",
            str(target),
            str(wheel),
        ]
        if not install_deps:
            install_command.insert(-1, "--no-deps")
        try:
            install = subprocess.run(
                install_command,
                cwd=root,
                text=True,
                capture_output=True,
                check=False,
                timeout=300,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                "isolated wheel install timed out after 300 seconds"
            ) from exc
        if install.returncode:
            raise RuntimeError(f"isolated wheel install failed:\n{install.stderr}")

        script = """
import contextlib
import io
import json
import os
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import xscientist
from xscientist import (
    ResearchEvolution,
    ResearchLifecycle,
    ResearchRepository,
    inspect_workspace_history,
    preview_workspace_rollback,
    rollback_workspace_checkpoint,
    save_workspace_checkpoint,
)
from xscientist.cli import main as cli_main
from xscientist.research_authority import require_independent_evaluator
from xscientist.research_workflow import research_workflow_contracts
from xscientist.research_trials import propose_research_method, run_method_trial
from xscientist.research_task_profile import build_task_profile, task_similarity
from xscientist.research_experiment_design import design_research_experiment
from xscientist.research_transfer_evaluation import lock_transfer_protocol, evaluate_transfer
from xscientist.research_transfer_study import snapshot_transfer, lock_transfer_snapshots
from xscientist.research_campaign import run_research_campaign
from xscientist.research_intervention_loop import run_intervention_loop
from xscientist.research_operation_graph import validate_operation_graph, execute_operation_graph
from xscientist.research_operation_search import run_visual_operation_search
from xscientist.research_operation_program import validate_operation_program, execute_operation_program
from xscientist.research_local_repair import run_local_repair
from xscientist.research_operator_invention import invent_operator, bind_invented_operators
from xscientist.research_incremental_reuse import lock_incremental_reuse, audit_incremental_reuse
from xscientist.research_image_representation import (
    invent_representation, lock_representation, execute_representation,
)
from xscientist.research_object_edit import (
    build_object_scene, read_object_svg, lock_object_edit, apply_object_edit,
)
from xscientist.research_net_reuse import (
    lock_net_objective, net_score, net_reuse_batch, lock_net_trajectory, evaluate_net_trajectory,
)
from xscientist.research_visual_consensus import lock_visual_consensus, evaluate_visual_consensus, consensus_objects
from xscientist.research_semantic_svg import encode_semantic_svg, read_semantic_svg
from xscientist.research_svg_compaction import compact_semantic_svg
from xscientist.research_object_compaction import compact_object_variants
from xscientist.research_object_measurement import object_reference_hash, measure_object_edit
from xscientist.research_scene_restore import (
    resolve_scene_masks, prepare_scene_views, lock_scene_restore, apply_scene_restore,
)
from xscientist.research_delivery_budget import lock_delivery_budget, select_delivery
from xscientist.research_joint_reuse import lock_joint_reuse, audit_joint_reuse
from xscientist.research_semantic_reuse import lock_semantic_reuse, audit_semantic_reuse
from xscientist.research_vector_hierarchy import (
    lock_vector_hierarchy, invent_vector_hierarchy, execute_vector_hierarchy,
)
from xscientist.research_scene_graph import (
    build_scene_graph, read_scene_svg, lock_scene_edit, apply_scene_edit,
)
from xscientist.research_vector_design import invent_vector_design, lock_vector_design
from xscientist.research_vector_measurement import measure_vector_paths
from xscientist.research_vector_allocation import invent_allocation, lock_allocation, execute_allocation
from xscientist.research_counterfactual_reuse import lock_counterfactual_reuse, audit_counterfactual_reuse
from xscientist.research_counterfactual_trajectory import (
    lock_counterfactual_trajectory, evaluate_counterfactual_trajectory,
)
from xscientist.research_continual_search import start_continual_search, advance_continual_search
from xscientist.research_micro_repair import run_micro_repair
from xscientist.research_reuse_evolution import compare_reuse_evolution
from xscientist.research_visual_fallback import lock_visual_fallback, evaluate_visual_fallback
from xscientist.research_detector_adapter import float32_boundary_detector
from xscientist.research_semantic_feedback import summarize_semantic_failures
from xscientist.research_transfer_guard import audit_transfer_guard
from xscientist.research_asset_reuse import (
    design_asset_reuse, record_reuse_evidence, snapshot_asset_reuse, compare_reuse_growth,
)
from xscientist.research_visual_semantics import (
    lock_visual_semantics, evaluate_visual_semantics, measure_semantic_review, ssdlite_detector,
)
from xscientist.research_asset_contribution import lock_asset_contribution, evaluate_asset_contribution
from xscientist.research_transfer_study import snapshot_asset_contribution
from xscientist.research_proposal_agent import propose_intervention
from xscientist.research_proposal_feedback import summarize_proposal_feedback
from xscientist.research_proposals import validate_research_proposal
from xscientist.research_visual_review import lock_visual_review, evaluate_visual_review
from xscientist.research_visual_measurement import measure_visual_review
assert all(callable(x) for x in (
    lock_asset_contribution, evaluate_asset_contribution, snapshot_asset_contribution,
    validate_operation_graph, execute_operation_graph, run_visual_operation_search,
    validate_operation_program, execute_operation_program, run_local_repair,
    start_continual_search, advance_continual_search, run_micro_repair, compare_reuse_evolution,
    lock_visual_fallback, evaluate_visual_fallback,
    invent_operator, bind_invented_operators, lock_net_objective, net_score, net_reuse_batch,
    lock_incremental_reuse, audit_incremental_reuse,
    invent_representation, lock_representation, execute_representation,
    build_object_scene, read_object_svg, lock_object_edit, apply_object_edit,
    compact_object_variants,
    object_reference_hash, measure_object_edit,
    build_scene_graph, read_scene_svg, lock_scene_edit, apply_scene_edit,
    resolve_scene_masks, prepare_scene_views, lock_scene_restore, apply_scene_restore,
    lock_delivery_budget, select_delivery, lock_joint_reuse, audit_joint_reuse,
    lock_semantic_reuse, audit_semantic_reuse,
    lock_vector_hierarchy, invent_vector_hierarchy, execute_vector_hierarchy,
    invent_vector_design, lock_vector_design, invent_allocation, lock_allocation, execute_allocation,
    measure_vector_paths,
    lock_counterfactual_reuse, audit_counterfactual_reuse,
    lock_counterfactual_trajectory, evaluate_counterfactual_trajectory,
    lock_net_trajectory, evaluate_net_trajectory, lock_visual_consensus, evaluate_visual_consensus,
    consensus_objects, encode_semantic_svg, read_semantic_svg, compact_semantic_svg,
    float32_boundary_detector, summarize_semantic_failures, audit_transfer_guard,
    run_intervention_loop, design_asset_reuse, record_reuse_evidence, snapshot_asset_reuse, compare_reuse_growth,
    lock_visual_semantics, evaluate_visual_semantics, measure_semantic_review, ssdlite_detector,
    propose_intervention, summarize_proposal_feedback, validate_research_proposal,
    lock_visual_review, evaluate_visual_review, measure_visual_review,
))
assert all(callable(x) for x in (snapshot_transfer, lock_transfer_snapshots, run_research_campaign))
assert all(callable(x) for x in (build_task_profile, task_similarity, design_research_experiment, lock_transfer_protocol, evaluate_transfer))
from xscientist.research_method_assets import method_history, record_action_evidence
assert all(callable(x) for x in (propose_research_method, run_method_trial, method_history, record_action_evidence))
from xscientist.skill_cli import add_skill_commands, run_skill_command
from xscientist.skill_distill import distill_skill, distill_skills
from xscientist.skill_evaluation import evaluate_skill_pair
from xscientist.skill_health import skill_health
from xscientist.skill_library import SkillLibrary
from xscientist.skill_lifecycle import reduce_skill_history
from xscientist.skill_retrieval import compose_skills
from xscientist.video_action_calibration import calibrate_action_negatives
from xscientist.video_actions import action_request, search_video_actions, confirm_video_action
from xscientist.video_native import LocalVideoEncoder
from xscientist.video_tracking import track_video_target
from xscientist.video_alignment import align_video_events
from xscientist.video_catalog import list_video_observations
from xscientist.video_crops import crop_video_evidence
from xscientist.video_extractors import extract_video_ocr
from xscientist.video_focus import event_sampling
from xscientist.video_policy_eval import evaluate_video_policies
from xscientist.video_replay import replay_video_run, validate_replay_report
from xscientist.video_seek_eval import evaluate_video_seeks
from xscientist.video_shots import extract_video_shots
from xscientist.video_timeline import index_video_timeline
from ai_scientist.protocol.schemas import available_schemas, load_schema, schema_validator
from ai_scientist.resources import bfts_config_path, latex_template_dir
assert xscientist.__version__
assert all((ResearchRepository, ResearchLifecycle, ResearchEvolution))
assert xscientist.SkillLibrary is SkillLibrary
assert all(callable(item) for item in (
    inspect_workspace_history,
    preview_workspace_rollback,
    rollback_workspace_checkpoint,
    save_workspace_checkpoint,
))
assert callable(require_independent_evaluator)
assert all(callable(item) for item in (
    add_skill_commands, run_skill_command, distill_skill, distill_skills,
    evaluate_skill_pair, skill_health, SkillLibrary, reduce_skill_history, compose_skills,
))
assert "skill_event" in available_schemas()
assert "induction" in load_schema("skill_event")["$defs"]
skill_validator = schema_validator("skill_event")
selection = {
    "protocol_kind": "xscientist.skill-event.v1",
    "title": "Skill smoke select", "skill_id": "smoke", "domain": "testing",
    "event": "select", "reason_code": "validated", "sequence": 3,
    "previous_ref": "rso-" + "a" * 16, "version_ref": "rso-" + "b" * 16,
    "content_hash": "sha256:" + "c" * 64, "source_hash": "sha256:" + "d" * 64,
}
skill_validator.validate(selection)
assert not skill_validator.is_valid(dict(selection, reason_code="unsafe"))
assert all(callable(item) for item in (
    action_request, search_video_actions, confirm_video_action, calibrate_action_negatives,
    LocalVideoEncoder, track_video_target,
    list_video_observations, crop_video_evidence, extract_video_ocr, event_sampling,
    evaluate_video_policies, extract_video_shots, index_video_timeline,
    align_video_events, replay_video_run, validate_replay_report, evaluate_video_seeks,
))
assert load_schema("video_timeline")["type"] == "object"
assert "clock" in load_schema("research_run")["properties"]
assert "run_snapshot_hash" in load_schema("video_replay_grant")["required"]
assert "events" in load_schema("video_replay")["required"]
assert "skill" in research_workflow_contracts(skill=True)["roles"]["inspector"]["input_schema"]["required"]
assert "skills" in research_workflow_contracts(auto_skills=True)["roles"]["inspector"]["input_schema"]["properties"]
assert "measurement" in research_workflow_contracts(compare_accuracy=True)["roles"]["judge"]["input_schema"]["required"]
assert callable(SkillLibrary.revise_from_audit) and callable(SkillLibrary.audit_holdout)
assert callable(SkillLibrary.replay_audit_holdout)
assert "video" in research_workflow_contracts(video=True)["roles"]["judge"]["input_schema"]["required"]
assert load_schema("manifest")["type"] == "object"
assert "context_pack" in available_schemas()
assert bfts_config_path("default").is_file()
assert (latex_template_dir("icml") / "template.tex").is_file()
"""
        script += RESEARCH_CLI_SMOKE
        script += """
if os.name != "posix":
    print(json.dumps({
        "platform_smoke": "import_and_inventory_only",
        "research_help_smoke": True,
        "platform": os.name,
        "skipped": "secure descriptor-relative DAG export requires POSIX APIs",
    }))
    raise SystemExit(0)
demo_root = Path.cwd() / "demo"
demo_output = io.StringIO()
with contextlib.redirect_stdout(demo_output):
    demo_exit = cli_main([
        "demo", str(demo_root),
        "--autopilot",
        "--git-user-name", "XScientist CI",
        "--git-user-email", "ci@example.invalid",
        "--json",
    ])
demo = json.loads(demo_output.getvalue())
assert demo_exit == 0
assert demo["provider_used"] is False and demo["network_used"] is False
assert demo["cost_usd"] == 0.0 and demo["dag"]["integrity_ok"] is True
assert demo["autopilot_fixture"]["resumable"] is True
def demo_skill(*skill_args):
    skill_output = io.StringIO()
    with contextlib.redirect_stdout(skill_output):
        assert cli_main(["research", "skill", *skill_args, "--json", "--repo", str(demo_root)]) == 0
    return json.loads(skill_output.getvalue())

assert demo_skill("list")["skills"] == []
retrieve = ("retrieve", "--domain", "samples", "--task", "check data")
assert demo_skill(*retrieve)["skills"] == []
dependencies = demo_skill("dependencies", "--domain", "samples")
assert dependencies == SkillLibrary(ResearchRepository(demo_root)).dependencies(domain="samples")
assert dependencies["role_requires"] == {"inspector": {}, "repair_planner": {}}
assert not dependencies["causal_claim"] and not dependencies["automatic_promotion_allowed"]
preview = demo_skill(*retrieve, "--learn-dependencies")
assert preview["skills"] == [] and preview["dependency_hash"] == dependencies["report_hash"]
ranked = demo_skill(*retrieve, "--rank-by-outcomes")
assert ranked["skills"] == []
run_validator.validate(dict(plan, skill_controls=dict(controls, outcome_hash=ranked["outcome_hash"])))
status_output = io.StringIO()
with contextlib.redirect_stdout(status_output):
    status_exit = cli_main(["status", str(demo_root), "--json"])
status = json.loads(status_output.getvalue())
assert status_exit == 0 and status["research"]["initialized"] is True
assert status["run"]["started"] is True
assert status["run"]["current_stage"] == "complete"
assert status["budget"]["used"]["cost_usd"] == 0.0
assert status["result"]["epistemic_status"] == "machine_synthesized_unverified"
human_status_output = io.StringIO()
with contextlib.redirect_stdout(human_status_output):
    human_status_exit = cli_main(["status", str(demo_root), "--lang", "en"])
assert human_status_exit == 0
assert "Scientific progress:" in human_status_output.getvalue()
assert "Resolve or narrow the contested claim" in human_status_output.getvalue()
history_output = io.StringIO()
with contextlib.redirect_stdout(history_output):
    history_exit = cli_main(["history", "list", str(demo_root), "--json"])
history = json.loads(history_output.getvalue())
assert history_exit == 0 and history["entries"]
assert history["auto_push"] is False
assert history["pending"]["eligible"] == []
audit_output = io.StringIO()
with contextlib.redirect_stdout(audit_output):
    audit_exit = cli_main(["audit", str(demo_root), "--level", "trace", "--json"])
audit = json.loads(audit_output.getvalue())
assert audit_exit == 0 and audit["target_level"] == "trace"
assert audit["integrity"]["ok"] is True and audit["payloads_disclosed"] is False
completion_output = io.StringIO()
with contextlib.redirect_stdout(completion_output):
    assert cli_main(["completion", "bash"]) == 0
assert "complete -F" in completion_output.getvalue()
upgrade_output = io.StringIO()
with contextlib.redirect_stdout(upgrade_output):
    assert cli_main(["upgrade", "check", "--workspace", str(demo_root), "--json"]) == 0
upgrade = json.loads(upgrade_output.getvalue())
assert upgrade["compatible"] is True and upgrade["mutated"] is False
kit_root = Path.cwd() / "protocol-kit"
conformance_init_output = io.StringIO()
with contextlib.redirect_stdout(conformance_init_output):
    assert cli_main(["conformance", "init", str(kit_root), "--json"]) == 0
conformance_output = io.StringIO()
with contextlib.redirect_stdout(conformance_output):
    assert cli_main(["conformance", "check", str(kit_root), "--json"]) == 0
conformance = json.loads(conformance_output.getvalue())
assert conformance["passed"] == conformance["total"] == 2
doctor_output = io.StringIO()
with contextlib.redirect_stdout(doctor_output):
    doctor_exit = cli_main([
        "doctor", "--workspace", str(demo_root), "--task", "research"
    ])
assert doctor_exit == 1
assert "Dependencies" in doctor_output.getvalue()
assert "Next actions:" in doctor_output.getvalue()
print(json.dumps({
    "version": xscientist.__version__,
    "schemas": len(available_schemas()),
    "demo_nodes": demo["dag"]["nodes"],
    "demo_closure": demo["dag"]["closure"],
    "human_cli_smoke": True,
    "history_cli_smoke": True,
    "skill_cli_smoke": True,
    "research_help_smoke": True,
}))
"""
        try:
            smoke = subprocess.run(
                [sys.executable, "-c", script, str(target)],
                cwd=root,
                env={
                    **os.environ,
                    "PYTHONNOUSERSITE": "1",
                    "PYTHONDONTWRITEBYTECODE": "1",
                },
                text=True,
                capture_output=True,
                check=False,
                timeout=ISOLATED_WHEEL_SMOKE_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                "isolated wheel demo smoke timed out after "
                f"{ISOLATED_WHEEL_SMOKE_TIMEOUT_SECONDS} seconds"
            ) from exc
        if smoke.returncode:
            raise RuntimeError(f"isolated wheel import failed:\n{smoke.stderr}")
        print(f"[OK] isolated wheel smoke: {smoke.stdout.strip()}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist-dir", type=Path, default=REPOSITORY_ROOT / "dist")
    parser.add_argument("--no-install-smoke", action="store_true")
    parser.add_argument(
        "--no-install-deps",
        action="store_true",
        help="reuse already installed core dependencies while testing wheel code",
    )
    args = parser.parse_args(argv)
    dist_dir = args.dist_dir.expanduser().resolve()
    wheel, sdist = inspect_distribution(dist_dir)
    print(f"[OK] wheel inventory: {wheel.name}")
    print(f"[OK] sdist inventory: {sdist.name}")
    if not args.no_install_smoke:
        smoke_install(wheel, install_deps=not args.no_install_deps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
