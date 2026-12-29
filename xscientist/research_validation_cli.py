"""CLI adapters for precommitted ARA routing and local semantic measurements."""

from __future__ import annotations

from .research_git import ResearchGitError


def add_validation_commands(commands):
    reuse = commands.add_parser(
        "reuse-lock", help="Freeze routes from committed ARA development evidence."
    )
    reuse.add_argument("--repo", default=".", help="Research repository to read.")
    reuse.add_argument(
        "--evidence-id",
        action="append",
        required=True,
        help="Committed paired evidence ID. Repeat for disjoint batches.",
    )
    reuse.add_argument(
        "--tasks",
        required=True,
        help="JSON list of unseen source hashes, domains and feature vectors without scores.",
    )
    reuse.add_argument(
        "--min-gain",
        type=float,
        default=0.0,
        help="Minimum supported improvement in the metric's units (default 0).",
    )
    policy = reuse.add_mutually_exclusive_group()
    policy.add_argument(
        "--guard-negative-transfer",
        action="store_true",
        help="Require local overrides to beat both controls in development-only leave-one-source-out checks.",
    )
    policy.add_argument(
        "--risk-policy",
        action="store_true",
        help="Rank all candidates by development gains, downside and leave-one-source-out stability.",
    )
    policy.add_argument(
        "--adaptive-risk",
        action="store_true",
        help="Learn per-task gain and loss weights from neighboring out-of-fold development forecasts.",
    )
    reuse.add_argument(
        "--explain",
        action="store_true",
        help="Include provenance, decision reasons and removal checks for reuse-audit or reuse-growth.",
    )
    reuse.set_defaults(validation_handler=_reuse_lock)

    growth = commands.add_parser(
        "reuse-growth",
        help="Compare the same policy after adding development evidence.",
    )
    growth.set_defaults(validation_handler=_growth)
    audit = commands.add_parser(
        "reuse-audit",
        help="Measure a policy change using the same development evidence and holdout scores.",
        description="Compare two policies ordered by default, transfer guard, fixed risk, then adaptive risk.",
    )
    audit.set_defaults(validation_handler=_audit)
    for command, names in (
        (growth, ("earlier", "later")),
        (audit, ("plain", "guarded")),
    ):
        for name in names:
            command.add_argument(
                "--" + name, required=True, help="Full JSON from reuse-lock --explain."
            )
            command.add_argument(
                "--" + name + "-hash", required=True, help="Trusted protocol hash."
            )
        command.add_argument(
            "--scores", required=True, help="Shared paired score table."
        )

    lock = commands.add_parser(
        "semantic-lock",
        help="Pin a local detector, image identities and target labels.",
    )
    lock.add_argument(
        "--spec", required=True, help="JSON targets and matching criteria."
    )
    lock.set_defaults(validation_handler=_semantic_lock)

    evaluate = commands.add_parser(
        "semantic-evaluate",
        help="Compare detected objects and optionally verify edits.",
    )
    evaluate.add_argument("--protocol", required=True, help="JSON from semantic-lock.")
    evaluate.add_argument(
        "--protocol-hash", required=True, help="Trusted semantic protocol hash."
    )
    evaluate.add_argument(
        "--images",
        required=True,
        help="JSON image paths. Include standalone and edits for a joint visual review.",
    )
    evaluate.add_argument("--review-protocol", help="Optional JSON from visual-lock.")
    evaluate.add_argument("--review-hash", help="Trusted hash from visual-lock.")
    evaluate.set_defaults(validation_handler=_semantic_evaluate)

    for cmd in (lock, evaluate):
        cmd.add_argument(
            "--weights",
            required=True,
            help="Local SSDLite320 MobileNet V3 COCO V1 checkpoint, verified before loading.",
        )
    return reuse, growth, audit, lock, evaluate


def _reuse_lock(args, read):
    from .research_asset_reuse import snapshot_asset_reuse
    from .research_vcs import ResearchRepository

    result = snapshot_asset_reuse(
        ResearchRepository(args.repo),
        evidence_ids=args.evidence_id,
        tasks=read(args.tasks, "unseen task profiles"),
        min_gain=args.min_gain,
        guard_negative_transfer=args.guard_negative_transfer,
        risk_policy=args.risk_policy,
        adaptive_risk=args.adaptive_risk,
    )
    return result if args.explain else result["protocol"]


def _growth(args, read):
    from .research_asset_reuse import compare_reuse_growth

    return compare_reuse_growth(
        read(args.earlier, "earlier snapshot"),
        read(args.later, "later snapshot"),
        read(args.scores, "paired scores"),
        earlier_hash=args.earlier_hash,
        later_hash=args.later_hash,
    )


def _audit(args, read):
    from .research_transfer_guard import audit_transfer_guard

    return audit_transfer_guard(
        read(args.plain, "incumbent snapshot"),
        read(args.guarded, "challenger snapshot"),
        read(args.scores, "paired scores"),
        plain_hash=args.plain_hash,
        guarded_hash=args.guarded_hash,
    )


def _semantic_lock(args, read):
    from .research_visual_semantics import lock_visual_semantics, ssdlite_detector

    return lock_visual_semantics(
        read(args.spec, "semantic criteria"), detector=ssdlite_detector(args.weights)
    )


def _semantic_evaluate(args, read):
    from .research_visual_semantics import (
        evaluate_visual_semantics,
        measure_semantic_review,
        ssdlite_detector,
    )

    if (args.review_protocol is None) != (args.review_hash is None):
        raise ResearchGitError("supply --review-protocol and --review-hash together")
    protocol = read(args.protocol, "semantic protocol")
    images = read(args.images, "semantic image manifest")
    if args.review_protocol is not None:
        return measure_semantic_review(
            protocol,
            images,
            review_protocol=read(args.review_protocol, "visual review protocol"),
            expected_review_hash=args.review_hash,
            detector=ssdlite_detector(args.weights),
            expected_protocol_hash=args.protocol_hash,
        )
    return evaluate_visual_semantics(
        protocol,
        images,
        detector=ssdlite_detector(args.weights),
        expected_protocol_hash=args.protocol_hash,
    )
