"""CLI for selecting, measuring and reusing bounded research methods."""

from __future__ import annotations

import json

from ai_scientist.utils.safe_files import read_bounded_regular_file
from .research_git import ResearchGitError


def add_method_commands(subparsers):
    parser = subparsers.add_parser(
        "methods", help="Rank replicated methods and record controlled trials."
    )
    commands = parser.add_subparsers(dest="method_command", required=True)
    rank = commands.add_parser(
        "rank", help="Rank a closed catalog using committed evidence."
    )
    trial = commands.add_parser(
        "trial", help="Verify selected predictions and checkpoint a method trial."
    )
    for cmd in (rank, trial):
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
        cmd.add_argument(
            "--json", action="store_true", help="JSON is the default output."
        )


def _read_pairs(path):
    from .research_workflow import _unambiguous_object

    try:
        raw = read_bounded_regular_file(
            path, maximum=20 * 1024 * 1024, label="paired trials"
        )
        return json.loads(raw.decode("utf-8"), object_pairs_hook=_unambiguous_object)
    except (OSError, TypeError, ValueError, RecursionError, OverflowError):
        raise ResearchGitError("invalid research trial observations") from None


def run_method_command(args):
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

    opts = dict(
        methods=args.method,
        domain=args.domain,
        source_hash=args.source_hash,
        include_other_domains=args.transfer,
    )
    if args.method_command == "rank":
        return propose_research_method(args.repo, **opts)
    return run_method_trial(
        args.repo,
        **opts,
        quality=args.quality,
        decision_hash=args.decision_hash,
        evaluate=lambda method: _read_pairs(args.observations),
    )
