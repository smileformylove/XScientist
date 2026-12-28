"""CLI for reviewing, evaluating and explicitly selecting advisory Skills."""

from __future__ import annotations

import argparse
from typing import Any

from .skill_lifecycle import REASON_CODES


def add_skill_requirements(parser: Any) -> None:
    parser.add_argument(
        "--rank-by-outcomes",
        action="store_true",
        help="Adjust relevant skills using verified research history.",
    )
    parser.add_argument(
        "--learn-dependencies",
        action="store_true",
        help="Use role-specific prerequisites suggested by verified paired omissions.",
    )
    parser.add_argument(
        "--requires",
        action="append",
        default=[],
        metavar="CHILD_VERSION=PREREQUISITE_VERSION",
        help="Require an exact prior version in the same role context. Repeat for each edge.",
    )


def parse_studies(entries: list[str]) -> dict[str, list[str]]:
    from .research_git import ResearchGitError

    studies = {}
    for entry in entries:
        full, sep, arm = entry.partition("=")
        if not sep or not full or not arm or "=" in arm:
            raise ResearchGitError("expected --study FULL_RUN=OMISSION_RUN")
        studies.setdefault(full, []).append(arm)
    return studies


def add_skill_commands(subparsers: Any) -> None:
    parser = subparsers.add_parser(
        "skill",
        help="Manage local Skill versions, evaluations and advisory selections.",
    )
    commands = parser.add_subparsers(dest="skill_command", required=True)

    def command(name: str, description: str, *, writes: bool = False):
        sub = commands.add_parser(name, help=description, description=description)
        sub.add_argument("--repo", default=".", help="Research repository.")
        sub.add_argument("--json", action="store_true", dest="as_json")
        if writes:
            sub.add_argument(
                "--no-commit", action="store_true", help="Record without a checkpoint."
            )
        return sub

    distill = command(
        "distill", "Derive a candidate Skill from a reviewed run.", writes=True
    )
    distill.add_argument(
        "--run",
        action="append",
        required=True,
        help="Reviewed run ID. Repeat for up to eight independent cases.",
    )
    distill.add_argument("--skill", required=True)
    distill.add_argument("--domain", required=True)
    distill.add_argument("--producer", required=True)
    distill.add_argument("--parent", help="Previous Skill version object ID.")

    improve = command(
        "improve", "Propose a candidate from a verified failed activation.", writes=True
    )
    improve.add_argument("--version", required=True)
    improve.add_argument("--run", required=True)
    revise = command(
        "revise-outcomes",
        "Propose a candidate from sustained research concerns for a selected skill.",
        writes=True,
    )
    revise.add_argument("--version", required=True)
    revise_audit = command(
        "revise-audit",
        "Derive a candidate from the verified Skill arm of a private metric audit.",
        writes=True,
    )
    revise_audit.add_argument("--version", required=True)
    revise_audit.add_argument("--receipt", required=True)
    revise_audit.add_argument("--receipt-hash", required=True)
    revise_audit.add_argument(
        "--fix",
        action="append",
        choices=("false_alarms", "missed_defects", "wrong_field"),
        help="Use only these observed training errors. Repeat for a subset.",
    )
    holdout = command(
        "audit-holdout",
        "Compare candidate and parent on a separate study. Sends draft metrics and the respective Skill to the selected model.",
    )
    holdout_replay = command(
        "audit-holdout-replay",
        "Recompute a private parent/candidate comparison offline.",
    )
    for sub in (holdout, holdout_replay):
        sub.add_argument("--training-receipt", required=True)
        sub.add_argument(
            "--study", required=True, help="Separate holdout research repository."
        )
    holdout.add_argument("--version", required=True, help="Audit revision candidate.")
    holdout.add_argument("--attempt", required=True)
    holdout.add_argument("--blocks", type=int, default=8)
    holdout.add_argument("--model", required=True)
    holdout.add_argument("--out", required=True)
    holdout.add_argument(
        "--match-receipt", help="Use a sibling's verified holdout assignment."
    )
    holdout.add_argument(
        "--match-receipt-hash", help="Trusted sibling holdout receipt hash."
    )
    holdout_replay.add_argument("--receipt", required=True)
    holdout_replay.add_argument("--receipt-hash", required=True)
    rounds = command(
        "audit-rounds",
        "Replay independent parent/candidate comparisons offline, without selecting the candidate.",
    )
    rounds.add_argument("--version", required=True, help="Audit revision candidate.")
    rounds.add_argument("--training-receipt", required=True)
    rounds.add_argument(
        "--round",
        dest="rounds",
        action="append",
        nargs=3,
        metavar=("STUDY", "RECEIPT", "RECEIPT_HASH"),
        required=True,
        help="Repeat once per independent holdout, up to 16.",
    )
    rounds.add_argument(
        "--min-rounds",
        type=int,
        default=3,
        help="Required independent rounds (2 to 16).",
    )
    competition = command(
        "audit-competition",
        "Replay matched multi-domain audits offline without promoting a candidate.",
    )
    competition.add_argument("--training-receipt", required=True)
    competition.add_argument(
        "--model", required=True, help="Declared holdout responder. No model calls."
    )
    competition.add_argument("--min-rounds", type=int, default=3)
    competition.add_argument(
        "--entry",
        action="append",
        nargs=5,
        required=True,
        metavar=("VERSION", "DOMAIN", "STUDY", "RECEIPT", "RECEIPT_HASH"),
        help="Repeat for every candidate and study. Use at least two domains per candidate.",
    )
    causal = command(
        "causal",
        "Randomize Skill access in paired calls. Sends numerical predictions or "
        "aggregate metrics and draft results to the selected model. Only treatment "
        "calls include verified Skill text.",
    )
    causal.add_argument("--version", required=True)
    causal.add_argument("--attempt", required=True)
    causal.add_argument("--model", required=True)
    causal.add_argument(
        "--task",
        choices=("prediction-choice", "metric-audit"),
        default="prediction-choice",
        help="Review controlled reporting errors with metric-audit (at least 8 rows per block).",
    )
    causal.add_argument(
        "--auto-revise-audit",
        action="store_true",
        help="Record a candidate from errors in a completed metric audit. Keep --out outside the repository.",
    )
    causal.add_argument("--blocks", type=int, default=4)
    causal.add_argument("--out", required=True, help="New private JSONL receipt file.")
    replay = command("causal-replay", "Verify and rescore a pinned receipt offline.")
    replay.add_argument("--receipt", required=True)
    replay.add_argument("--receipt-hash", required=True)

    outcomes = command(
        "outcomes",
        "Audit research metrics, independent reruns and evidence for one skill version.",
    )
    outcomes.add_argument("--version", required=True)

    reflect = command(
        "reflect", "Review scientific outcomes for a verified skill activation."
    )
    reflect.add_argument("--version", required=True)
    reflect.add_argument("--run", required=True)

    dependencies = command(
        "dependencies", "Learn prerequisite suggestions from verified omission studies."
    )
    dependencies.add_argument("--domain", required=True)
    dependencies.add_argument(
        "--study",
        action="append",
        metavar="FULL_RUN=OMISSION_RUN",
        help="Repeat for each arm, or omit to discover complete studies.",
    )

    statistics = command(
        "statistics",
        "Aggregate verified omission comparisons by version, role and case.",
    )
    statistics.add_argument(
        "--study",
        action="append",
        required=True,
        metavar="FULL_RUN=OMISSION_RUN",
        help="Pair recorded full and ablated runs. Repeat for every arm and task.",
    )

    contribution = command(
        "contribution",
        "Compare a full automatic composition with one or more omission runs.",
    )
    contribution.add_argument("--full-run", required=True)
    contribution.add_argument("--ablated-run", action="append", required=True)

    evaluate = command(
        "evaluate", "Compare a baseline and a trial on the same case.", writes=True
    )
    evaluate.add_argument("--version", required=True)
    evaluate.add_argument("--baseline-run", required=True)
    evaluate.add_argument("--trial-run", required=True)
    evaluate.add_argument("--split", choices=("historical", "holdout"), required=True)
    evaluate.add_argument("--evaluator", required=True)

    retrieve = command(
        "retrieve", "Rank and compose selected Skill procedures for a task and role."
    )
    add_skill_requirements(retrieve)
    retrieve.add_argument("--task", required=True)
    retrieve.add_argument("--domain", required=True)
    retrieve.add_argument(
        "--role", choices=("inspector", "repair_planner"), default="inspector"
    )
    retrieve.add_argument("--limit", type=int, choices=(1, 2, 3), default=3)
    retrieve.add_argument("--budget-tokens", type=int, default=1536)

    observe = command(
        "observe",
        "Replay an activated workflow into the selected version's health history.",
        writes=True,
    )
    observe.add_argument("--version", required=True)
    observe.add_argument("--run", required=True)
    observe.add_argument(
        "--auto-rollback",
        action="store_true",
        help="Restore a verified direct parent only if this committed observation caused retirement.",
    )

    guard = command(
        "auto-rollback",
        "Preview recovery of the verified direct parent after sustained worker failures.",
    )
    guard.add_argument("--version", required=True, help="Exact retired child version.")
    guard.add_argument(
        "--apply", action="store_true", help="Commit one guarded rollback if eligible."
    )

    for event, description in (
        ("select", "Choose a validated Skill for advisory retrieval only."),
        ("retire", "Retire a version while preserving its evidence and history."),
        ("rollback", "Restore a previously selected, still valid older version."),
    ):
        decision = command(event, description, writes=True)
        decision.add_argument("--version", required=True)
        decision.add_argument("--actor", required=True)
        decision.add_argument(
            "--reason",
            choices=REASON_CODES[event],
            default="validated" if event == "select" else None,
            required=event != "select",
        )

    history = command("history", "Review one Skill's versions and decisions.")
    history.add_argument("--skill", required=True)
    listing = command("list", "List local Skills, optionally by domain.")
    listing.add_argument("--domain")
    show = command("show", "Read an individual Skill version as Markdown.")
    show.add_argument("--version", required=True)
    diff = command("diff", "Compare the Markdown of two versions.")
    diff.add_argument("--left", required=True)
    diff.add_argument("--right", required=True)
    export = command(
        "export", "Print the selected Skill without installing or running it."
    )
    export.add_argument("--skill", required=True)
    export.add_argument("--version", help="Require this exact selected version.")


def run_skill_command(args: argparse.Namespace) -> dict[str, Any]:
    from .research_git import ResearchGitError
    from .research_vcs import ResearchRepository
    from .skill_library import SkillLibrary

    library = SkillLibrary(ResearchRepository(args.repo))
    command = args.skill_command
    if command == "distill":
        return library.distill(
            args.run[0] if len(args.run) == 1 else args.run,
            skill_id=args.skill,
            domain=args.domain,
            producer_id=args.producer,
            parent_ref=args.parent,
            commit=not args.no_commit,
        )
    if command == "revise-audit":
        return library.revise_from_audit(
            args.version,
            receipt=args.receipt,
            receipt_hash=args.receipt_hash,
            fixes=args.fix,
            commit=not args.no_commit,
        )
    if command == "audit-holdout":
        from .research_cli import _workflow_model_responder

        return library.audit_holdout(
            args.version,
            training_receipt=args.training_receipt,
            study=ResearchRepository(args.study),
            attempt_ref=args.attempt,
            responder=_workflow_model_responder(args.model),
            responder_id=args.model,
            out=args.out,
            blocks=args.blocks,
            match_receipt=args.match_receipt,
            match_receipt_hash=args.match_receipt_hash,
        )
    if command == "audit-holdout-replay":
        return library.replay_audit_holdout(
            training_receipt=args.training_receipt,
            study=ResearchRepository(args.study),
            receipt=args.receipt,
            receipt_hash=args.receipt_hash,
        )
    if command == "audit-competition":
        if len(args.entry) > 64:
            raise ResearchGitError("provide at most 64 comparisons")
        try:
            entries = [
                (version, domain, ResearchRepository(path), receipt, pin)
                for version, domain, path, receipt, pin in args.entry
            ]
        except (ResearchGitError, OSError, ValueError):
            raise ResearchGitError("invalid holdout research repository") from None
        return library.audit_competition(
            training_receipt=args.training_receipt,
            responder_id=args.model,
            entries=entries,
            min_rounds=args.min_rounds,
        )
    if command == "audit-rounds":
        if len(args.rounds) > 16:
            raise ResearchGitError("provide at most 16 independent audit rounds")
        try:
            rounds = [
                (ResearchRepository(path), receipt, pin)
                for path, receipt, pin in args.rounds
            ]
        except (ResearchGitError, OSError, ValueError):
            raise ResearchGitError("invalid holdout research repository") from None
        return library.audit_rounds(
            args.version,
            training_receipt=args.training_receipt,
            rounds=rounds,
            min_rounds=args.min_rounds,
        )
    if command == "causal":
        from .research_cli import _workflow_model_responder

        return library.causal(
            args.version,
            attempt_ref=args.attempt,
            responder=_workflow_model_responder(args.model),
            responder_id=args.model,
            blocks=args.blocks,
            task=args.task,
            auto_revise_audit=args.auto_revise_audit,
            out=args.out,
        )
    if command == "causal-replay":
        return library.replay_causal(
            receipt=args.receipt, receipt_hash=args.receipt_hash
        )
    if command == "revise-outcomes":
        return library.revise_from_outcomes(args.version, commit=not args.no_commit)
    if command == "improve":
        return library.improve(args.version, run_id=args.run, commit=not args.no_commit)
    if command == "outcomes":
        return library.outcomes(args.version)
    if command == "reflect":
        return library.reflect(args.version, run_id=args.run)
    if command == "dependencies":
        return library.dependencies(
            domain=args.domain,
            studies=parse_studies(args.study) if args.study else None,
        )
    if command == "statistics":
        return library.statistics(studies=parse_studies(args.study))
    if command == "contribution":
        return library.contribution(
            full_run=args.full_run, ablated_runs=args.ablated_run
        )
    if command == "evaluate":
        return library.evaluate(
            args.version,
            baseline_run=args.baseline_run,
            trial_run=args.trial_run,
            split=args.split,
            evaluator_id=args.evaluator,
            commit=not args.no_commit,
        )
    if command == "retrieve":
        from .skill_graph import parse_requirements

        return library.retrieve(
            skill_requires=parse_requirements(args.requires),
            learn_dependencies=args.learn_dependencies,
            rank_by_outcomes=args.rank_by_outcomes,
            task=args.task,
            domain=args.domain,
            role=args.role,
            limit=args.limit,
            budget_tokens=args.budget_tokens,
        )
    if command == "observe":
        return library.observe(
            args.version,
            run_id=args.run,
            commit=not args.no_commit,
            auto_rollback=args.auto_rollback,
        )
    if command == "auto-rollback":
        return library.auto_rollback(args.version, apply=args.apply)
    if command in REASON_CODES:
        return library.decide(
            command,
            args.version,
            actor_id=args.actor,
            reason_code=args.reason,
            commit=not args.no_commit,
        )
    if command == "history":
        return library.history(args.skill)
    if command == "list":
        return library.list_skills(domain=args.domain)
    if command == "show":
        return library.show(args.version)
    if command == "diff":
        return library.diff(args.left, args.right)
    if command == "export":
        return library.export(args.skill, version_ref=args.version)
    raise ResearchGitError("unknown Skill command")
