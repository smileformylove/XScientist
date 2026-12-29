"""CLI for selecting, measuring and reusing bounded research methods."""

from __future__ import annotations

import json

from ai_scientist.utils.safe_files import read_bounded_regular_file
from .research_git import ResearchGitError
from .research_validation_cli import add_validation_commands


def add_method_commands(subparsers):
    parser = subparsers.add_parser(
        "methods", help="Rank replicated methods and record controlled trials."
    )
    commands = parser.add_subparsers(dest="method_command", required=True)
    profile = commands.add_parser(
        "profile", help="Summarize training features and labels for transfer."
    )
    profile.add_argument(
        "--training", required=True, help="Local JSON containing features and labels."
    )
    profile.add_argument("--source-hash", required=True)
    profile.add_argument(
        "--modality",
        required=True,
        choices=("tabular", "text", "signal", "image", "video"),
    )
    profile.add_argument("--baseline", required=True)
    lock = commands.add_parser(
        "lock", help="Freeze all transfer choices before scoring."
    )
    inputs = lock.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--checkpoints")
    inputs.add_argument(
        "--snapshot", action="append", help="Repeat in checkpoint order."
    )
    snapshot = commands.add_parser(
        "snapshot", help="Freeze three matched recommendations per unseen source."
    )
    snapshot.add_argument("--profiles", required=True)
    snapshot.add_argument("--method", action="append", required=True)
    snapshot.add_argument("--domain", required=True)
    snapshot.add_argument("--step", type=int, required=True)
    snapshot.add_argument("--repo", default=".")
    snapshot.add_argument("--json", action="store_true")
    lock.add_argument(
        "--budget", type=int, default=1, help="Scored methods per arm per task."
    )
    check = commands.add_parser("evaluate", help="Check a pinned transfer comparison.")
    check.add_argument("--protocol", required=True)
    check.add_argument("--protocol-hash", required=True)
    check.add_argument("--scores", required=True)
    proposal = commands.add_parser(
        "proposal-check",
        help="Check a new hypothetical intervention without running it.",
    )
    proposal.add_argument("--proposal", required=True)
    generate = commands.add_parser(
        "propose", help="Ask a structured-output model to design a novel intervention."
    )
    generate.add_argument("--model", required=True)
    generate.add_argument("--attempts", type=int, default=3)
    generate.add_argument(
        "--observations", help="Paired measurements keyed by proposal hash."
    )
    for cmd in (proposal, generate):
        cmd.add_argument(
            "--context", required=True, help="Host-defined comparison and components."
        )
        cmd.add_argument("--history", help="JSON array of preceding validated designs.")
        cmd.add_argument(
            "--json", action="store_true", help="JSON is the default output."
        )
    contribution = commands.add_parser(
        "contribution-lock", help="Freeze all forced and leave-one-asset-out choices."
    )
    source = contribution.add_mutually_exclusive_group(required=True)
    source.add_argument("--spec", help="Externally prepared JSON routing plan.")
    source.add_argument(
        "--profiles", help="Generate routes from ARA and held-out profiles."
    )
    contribution.add_argument("--repo")
    contribution.add_argument("--domain")
    contribution.add_argument("--method", action="append")
    contribution.add_argument("--metric")
    contribution.add_argument("--direction", choices=("maximize", "minimize"))
    effects = commands.add_parser(
        "contribution-evaluate", help="Separate forced, realized and removal effects."
    )
    effects.add_argument("--protocol", required=True)
    effects.add_argument("--protocol-hash", required=True)
    effects.add_argument("--scores", required=True)
    visual_lock = commands.add_parser(
        "visual-lock",
        help="Pin render identities, required parts and edit constraints.",
    )
    visual_lock.add_argument("--spec", required=True)
    visual = commands.add_parser(
        "visual-evaluate",
        help="Check object retention, edit locality and RGB fidelity.",
    )
    visual.add_argument("--protocol", required=True)
    visual.add_argument("--protocol-hash", required=True)
    evidence = visual.add_mutually_exclusive_group(required=True)
    evidence.add_argument("--observations", help="Trusted JSON visual measurements.")
    evidence.add_argument(
        "--images", help="JSON manifest of local images and part checks."
    )
    rank = commands.add_parser(
        "rank", help="Rank a closed catalog using committed evidence."
    )
    trial = commands.add_parser(
        "trial", help="Verify selected predictions and checkpoint a method trial."
    )
    for cmd in (rank, trial):
        cmd.add_argument(
            "--profile", help="JSON training summary from methods profile."
        )
        cmd.add_argument("--memory", choices=("none", "global", "conditional"))
        cmd.add_argument("--budget", type=int, help="Remaining paired trial budget.")
        cmd.add_argument(
            "--method",
            action="append",
            required=True,
            help="Repeat in cold-start preference order.",
        )
        cmd.add_argument(
            "--domain", required=True, help="Versioned task and baseline family."
        )
        cmd.add_argument(
            "--source-hash",
            required=True,
            help="SHA-256 identity of the input dataset.",
        )
        cmd.add_argument(
            "--transfer",
            action="store_true",
            help="Allow discounted outcomes from other domains.",
        )
    rank.add_argument(
        "--phase",
        choices=("learn", "deploy"),
        help="Use deploy to allow retaining the baseline.",
    )
    trial.add_argument(
        "--decision-hash", required=True, help="Trusted decision_hash from rank."
    )
    trial.add_argument(
        "--quality", type=float, required=True, help="Declared quality between 0 and 1."
    )
    trial.add_argument(
        "--observations",
        required=True,
        help="Local JSON of primary and replication pairs.",
    )
    cite = commands.add_parser(
        "cite-action",
        help="Record a sampled video proposal as unverified ARA evidence.",
    )
    cite.add_argument("--asset", required=True)
    cite.add_argument("--step", action="append", required=True)
    cite.add_argument("--search", required=True)
    cite.add_argument("--search-hash", required=True)
    cite.add_argument("--confirmation")
    cite.add_argument("--confirmation-hash")
    for cmd in (rank, trial, cite):
        cmd.add_argument("--repo", default=".")
    for cmd in (
        rank,
        trial,
        cite,
        profile,
        lock,
        check,
        contribution,
        effects,
        visual_lock,
        visual,
        *add_validation_commands(commands),
    ):
        cmd.add_argument(
            "--json", action="store_true", help="JSON is the default output."
        )


def _read_pairs(path, label="research trial observations"):
    from .research_workflow import _unambiguous_object

    try:
        raw = read_bounded_regular_file(path, maximum=20 * 1024 * 1024, label=label)
        return json.loads(raw.decode("utf-8"), object_pairs_hook=_unambiguous_object)
    except (OSError, TypeError, ValueError, RecursionError, OverflowError):
        raise ResearchGitError(f"invalid {label}") from None


def run_method_command(args):
    if hasattr(args, "validation_handler"):
        return args.validation_handler(args, _read_pairs)
    if args.method_command in ("proposal-check", "propose"):
        from .research_proposals import validate_research_proposal

        context = _read_pairs(args.context, "proposal context")
        history = (
            _read_pairs(args.history, "proposal history")
            if args.history is not None
            else []
        )
        if args.method_command == "proposal-check":
            return validate_research_proposal(
                _read_pairs(args.proposal, "research proposal"),
                context=context,
                history=history,
            )
        from .research_proposal_agent import proposal_responder, propose_intervention

        observations = (
            _read_pairs(args.observations, "paired observations")
            if args.observations is not None
            else []
        )
        return propose_intervention(
            context,
            history=history,
            observations=observations,
            attempts=args.attempts,
            respond=proposal_responder(args.model),
        )
    if args.method_command == "contribution-lock":
        from .research_asset_contribution import lock_asset_contribution
        from .research_transfer_study import snapshot_asset_contribution

        settings = (args.domain, args.method, args.metric, args.direction)
        if args.spec is not None:
            if any(v is not None for v in (*settings, args.repo)):
                raise ResearchGitError(
                    "do not override the routing spec with ARA options"
                )
            return lock_asset_contribution(_read_pairs(args.spec, "contribution plan"))
        if not all(settings):
            raise ResearchGitError(
                "profiles require domain, method, metric and direction"
            )
        return snapshot_asset_contribution(
            args.repo or ".",
            methods=args.method,
            domain=args.domain,
            profiles=_read_pairs(args.profiles, "held-out profiles"),
            metric=args.metric,
            direction=args.direction,
        )
    if args.method_command == "contribution-evaluate":
        from .research_asset_contribution import evaluate_asset_contribution

        return evaluate_asset_contribution(
            _read_pairs(args.protocol, "asset contribution protocol"),
            _read_pairs(args.scores, "asset scores"),
            expected_protocol_hash=args.protocol_hash,
        )
    if args.method_command == "visual-lock":
        from .research_visual_review import lock_visual_review

        return lock_visual_review(_read_pairs(args.spec, "visual review criteria"))
    if args.method_command == "visual-evaluate":
        from .research_visual_measurement import measure_visual_review
        from .research_visual_review import evaluate_visual_review

        protocol = _read_pairs(args.protocol, "visual review protocol")
        if args.images is not None:
            return measure_visual_review(
                protocol,
                _read_pairs(args.images, "visual image manifest"),
                expected_protocol_hash=args.protocol_hash,
            )
        return evaluate_visual_review(
            protocol,
            _read_pairs(args.observations, "visual observations"),
            expected_protocol_hash=args.protocol_hash,
        )
    if args.method_command == "profile":
        from .research_task_profile import build_task_profile

        training = _read_pairs(args.training, "training data")
        if type(training) is not dict or set(training) != {"features", "labels"}:
            raise ResearchGitError("expected training features and labels only")
        return build_task_profile(
            **training,
            source_hash=args.source_hash,
            modality=args.modality,
            baseline=args.baseline,
        )
    if args.method_command == "snapshot":
        from .research_transfer_study import snapshot_transfer

        return snapshot_transfer(
            args.repo,
            profiles=_read_pairs(args.profiles, "held-out profiles"),
            domain=args.domain,
            methods=args.method,
            step=args.step,
        )
    if args.method_command == "lock":
        if args.snapshot:
            from .research_transfer_study import lock_transfer_snapshots

            if args.budget != 1:
                raise ResearchGitError("deployment snapshots score one method per arm")
            return lock_transfer_snapshots(
                [_read_pairs(p, "transfer snapshot") for p in args.snapshot]
            )
        from .research_transfer_evaluation import lock_transfer_protocol

        return lock_transfer_protocol(
            _read_pairs(args.checkpoints, "transfer checkpoints"), budget=args.budget
        )
    if args.method_command == "evaluate":
        from .research_transfer_evaluation import evaluate_transfer

        return evaluate_transfer(
            _read_pairs(args.protocol, "transfer protocol"),
            _read_pairs(args.scores, "transfer scores"),
            expected_protocol_hash=args.protocol_hash,
        )
    if args.method_command == "cite-action":
        from .research_method_assets import record_action_evidence
        from .research_vcs import ResearchRepository
        from .video_action_calibration import load_record

        obj = record_action_evidence(
            ResearchRepository(args.repo),
            asset_id=args.asset,
            steps=args.step,
            search=load_record(args.search),
            search_hash=args.search_hash,
            confirmation=load_record(args.confirmation) if args.confirmation else None,
            confirmation_hash=args.confirmation_hash,
        )
        return {
            "evidence_id": obj.object_id,
            "created": obj.created,
            "verification_status": "unverified_observation",
            "scientific_promotion_allowed": False,
        }
    from .research_trials import propose_research_method, run_method_trial

    profile = None
    if args.profile is not None:
        profile = _read_pairs(args.profile, "task profile")
        if not isinstance(profile, dict):
            raise ResearchGitError("expected a task profile")
    opts = dict(
        methods=args.method,
        domain=args.domain,
        source_hash=args.source_hash,
        include_other_domains=args.transfer,
        profile=profile,
        memory=args.memory,
        budget=args.budget,
    )
    if args.method_command == "rank":
        return propose_research_method(args.repo, **opts, phase=args.phase)
    return run_method_trial(
        args.repo,
        **opts,
        quality=args.quality,
        decision_hash=args.decision_hash,
        evaluate=lambda method: _read_pairs(args.observations),
    )
