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

    net_lock = commands.add_parser(
        "net-lock", help="Freeze and verify an ordered series of net reuse decisions."
    )
    net_lock.add_argument(
        "--tasks", required=True, help="Unscored holdout task profiles."
    )
    net_audit = commands.add_parser(
        "net-audit",
        help="Compare delivered outcomes against the first round and baseline.",
    )
    net_audit.add_argument(
        "--holdouts", required=True, help="Paired final outcomes on unseen tasks."
    )
    net_audit.add_argument(
        "--trajectory-hash", required=True, help="Trusted hash from net-lock."
    )
    for command in (net_lock, net_audit):
        command.add_argument(
            "--objective", required=True, help="Frozen net objective JSON."
        )
        command.add_argument(
            "--examples", required=True, help="Full raw development outcomes."
        )
        command.add_argument(
            "--checkpoint",
            required=True,
            action="append",
            nargs=2,
            metavar=("FILE", "HASH"),
            help="Repeat in chronological order with each full reuse snapshot and trusted protocol hash.",
        )
        command.add_argument(
            "--counterfactual-plan",
            action="append",
            nargs=2,
            metavar=("FILE", "HASH"),
            help="Supply one counterfactual plan and trusted plan hash per checkpoint in the same order.",
        )
        command.set_defaults(validation_handler=_net)

    increment = commands.add_parser(
        "increment-lock",
        help="Forecast paired net gains and reconsider rejected assets.",
    )
    increment.add_argument(
        "--snapshot", required=True, help="Full reuse-lock --explain result."
    )
    increment.add_argument(
        "--protocol-hash", required=True, help="Trusted reuse protocol hash."
    )
    increment.add_argument(
        "--examples", required=True, help="Paired development outcomes."
    )
    increment.add_argument(
        "--tasks", required=True, help="Unscored evaluation profiles."
    )
    compare = commands.add_parser(
        "increment-audit", help="Audit recovered gains and newly introduced losses."
    )
    compare.add_argument("--plan", required=True, help="Full increment-lock result.")
    compare.add_argument(
        "--plan-hash", required=True, help="Trusted hash from increment-lock."
    )
    compare.add_argument(
        "--holdouts", required=True, help="Paired outcomes in task order."
    )
    for cmd in (increment, compare):
        policy = cmd.add_mutually_exclusive_group()
        policy.add_argument(
            "--joint-cost",
            action="store_true",
            help="Learn missed opportunity and negative transfer costs together.",
        )
        policy.add_argument(
            "--semantic-risk",
            action="store_true",
            help="Calibrate semantic risk from paired final deliveries. Use on both lock and audit.",
        )
        policy.add_argument(
            "--counterfactual",
            action="store_true",
            help="Model all measured actions, including retaining the baseline. Use on both lock and audit.",
        )
        cmd.add_argument(
            "--objective", required=True, help="Frozen net objective JSON."
        )
        cmd.set_defaults(validation_handler=_increment)

    geometry = commands.add_parser(
        "representation-propose", help="Ask a model for a new polygon dictionary."
    )
    geometry.add_argument("--model", required=True)
    geometry.add_argument("--attempts", type=int, default=3)
    geometry.add_argument(
        "--brief", required=True, help="Objective and available resources."
    )
    geometry.add_argument(
        "--failures", required=True, help="JSON development diagnostics."
    )
    geometry.add_argument("--prior", help="JSON list of earlier program dictionaries.")
    proposal = geometry.add_mutually_exclusive_group()
    proposal.add_argument(
        "--hierarchy",
        action="store_true",
        help="Propose nested residual shapes and a global budget formula together.",
    )
    proposal.add_argument(
        "--allocate",
        action="store_true",
        help="Propose geometry and a global path allocation formula together.",
    )
    geometry.set_defaults(validation_handler=_geometry)

    allocate = commands.add_parser(
        "vector-allocate", help="Choose path variants under a shared drawing budget."
    )
    allocate.add_argument(
        "--design",
        required=True,
        help="Result of representation-propose --allocate or --hierarchy.",
    )
    allocate.add_argument(
        "--design-hash", required=True, help="Independently trusted design hash."
    )
    allocate.add_argument(
        "--groups", required=True, help="JSON groups of measured path variants."
    )
    allocate.add_argument(
        "--budget", type=int, required=True, help="Bytes left after reserving overhead."
    )
    allocate.set_defaults(validation_handler=_allocate)

    delivery = commands.add_parser(
        "delivery-select",
        help="Replay final serialized costs and compare verified repairs.",
    )
    delivery.add_argument(
        "--evidence",
        required=True,
        help="JSON policy, protocol and measured alternatives.",
    )
    delivery.add_argument(
        "--policy-hash", required=True, help="Trusted delivery policy hash."
    )
    delivery.add_argument(
        "--protocol-hash", required=True, help="Trusted priced consensus hash."
    )
    delivery.set_defaults(validation_handler=_deliver)

    svg = commands.add_parser(
        "svg-inspect",
        help="Read named regions in a standalone research SVG without a detector.",
    )
    svg.add_argument(
        "--file", required=True, help="Canonical semantic SVG produced by the host."
    )
    inspection = svg.add_mutually_exclusive_group()
    inspection.add_argument(
        "--scene",
        action="store_true",
        help="Read full instance layers, current paint and background area.",
    )
    inspection.add_argument(
        "--objects",
        action="store_true",
        help="Read exclusive path indices and hidden flags.",
    )
    inspection.add_argument(
        "--compact",
        action="store_true",
        help="Include equivalent shorter path code in the JSON response.",
    )
    svg.set_defaults(validation_handler=_svg_inspect)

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
    return (
        reuse,
        growth,
        audit,
        net_lock,
        net_audit,
        increment,
        compare,
        geometry,
        allocate,
        delivery,
        svg,
        lock,
        evaluate,
    )


def _geometry(args, read):
    from .research_image_representation import invent_representation
    from .research_proposal_agent import proposal_responder

    design = invent_representation
    if args.hierarchy:
        from .research_vector_hierarchy import invent_vector_hierarchy

        design = invent_vector_hierarchy
    elif args.allocate:
        from .research_vector_design import invent_vector_design

        design = invent_vector_design
    return design(
        brief=args.brief,
        failures=read(args.failures, "development diagnostics"),
        prior=read(args.prior, "prior programs") if args.prior else [],
        respond=proposal_responder(args.model),
        attempts=args.attempts,
    )


def _allocate(args, read):
    from .research_vector_allocation import execute_allocation
    from .research_vector_design import lock_vector_design

    design = read(args.design, "vector design")
    if type(design) is not dict:
        raise ResearchGitError("expected vector design")
    if design.get("protocol_kind") == "xscientist.vector-hierarchy.v1":
        from .research_vector_hierarchy import lock_vector_hierarchy

        locked = lock_vector_hierarchy(design.get("program"))
    else:
        locked = lock_vector_design(design.get("program"))
    if locked["design_hash"] != args.design_hash or any(
        design.get(k) != v for k, v in locked.items()
    ):
        raise ResearchGitError("vector design pin mismatch")
    return execute_allocation(
        locked["allocation"],
        groups=read(args.groups, "path groups"),
        byte_budget=args.budget,
        expected_allocation_hash=locked["allocation"]["allocation_hash"],
    )


def _deliver(args, read):
    from .research_delivery_budget import select_delivery

    entry = read(args.evidence, "delivery alternatives")
    required = {"policy", "protocol", "baseline", "draft"}
    if type(entry) is not dict or not required <= set(entry) <= required | {
        "micro",
        "repair",
    }:
        raise ResearchGitError("invalid delivery evidence fields")
    return select_delivery(
        **entry,
        expected_policy_hash=args.policy_hash,
        expected_protocol_hash=args.protocol_hash,
    )


def _increment(args, read):
    from .research_incremental_reuse import (
        audit_incremental_reuse,
        lock_incremental_reuse,
    )

    lock, audit = lock_incremental_reuse, audit_incremental_reuse
    if args.semantic_risk:
        from .research_semantic_reuse import lock_semantic_reuse, audit_semantic_reuse

        lock, audit = lock_semantic_reuse, audit_semantic_reuse
    elif args.joint_cost:
        from .research_joint_reuse import lock_joint_reuse, audit_joint_reuse

        lock, audit = lock_joint_reuse, audit_joint_reuse
    elif args.counterfactual:
        from .research_counterfactual_reuse import (
            lock_counterfactual_reuse,
            audit_counterfactual_reuse,
        )

        lock, audit = lock_counterfactual_reuse, audit_counterfactual_reuse
    obj = read(args.objective, "net objective")
    if args.method_command == "increment-lock":
        return lock(
            obj,
            read(args.snapshot, "reuse snapshot"),
            expected_hash=args.protocol_hash,
            examples=read(args.examples, "development outcomes"),
            tasks=read(args.tasks, "unseen task profiles"),
        )
    return audit(
        obj,
        read(args.plan, "incremental reuse plan"),
        expected_plan_hash=args.plan_hash,
        holdouts=read(args.holdouts, "paired holdout outcomes"),
    )


def _svg_inspect(args, read):
    import hashlib

    from ai_scientist.utils.safe_files import read_bounded_regular_file

    from .research_semantic_svg import read_semantic_svg

    try:
        data = read_bounded_regular_file(args.file, maximum=2**20, label="semantic SVG")
        svg = data.decode("ascii")
    except (OSError, ValueError):
        raise ResearchGitError("invalid semantic SVG file") from None
    if args.scene:
        from .research_scene_graph import read_scene_svg

        result = read_scene_svg(svg)
    elif args.objects:
        from .research_object_edit import read_object_svg

        result = read_object_svg(svg)
    else:
        result = read_semantic_svg(svg)
    result["sha256"] = hashlib.sha256(data).hexdigest()
    if args.compact:
        from .research_svg_compaction import compact_semantic_svg

        code = compact_semantic_svg(svg)
        result["compact"] = dict(
            svg=code,
            bytes=len(code),
            saved=len(data) - len(code),
            sha256=hashlib.sha256(code.encode("ascii")).hexdigest(),
        )
    return result


def _net(args, read):
    from .research_net_reuse import _tasks, evaluate_net_trajectory, lock_net_trajectory

    snapshots = [read(path, "net checkpoint") for path, _ in args.checkpoint]
    args_common = dict(
        obj=read(args.objective, "net objective"),
        snapshots=snapshots,
        expected_hashes=[pin for _, pin in args.checkpoint],
        examples=read(args.examples, "raw development outcomes"),
    )
    lock = lock_net_trajectory
    if args.counterfactual_plan:
        from .research_counterfactual_trajectory import (
            evaluate_counterfactual_trajectory,
            lock_counterfactual_trajectory,
        )

        lock = lock_counterfactual_trajectory
        args_common.update(
            plans=[
                read(path, "counterfactual plan")
                for path, _ in args.counterfactual_plan
            ],
            expected_plan_hashes=[pin for _, pin in args.counterfactual_plan],
        )
    if args.method_command == "net-lock":
        return lock(**args_common, tasks=read(args.tasks, "unseen task profiles"))
    holdouts = read(args.holdouts, "paired holdout outcomes")
    if args.counterfactual_plan:
        trajectory = lock(**args_common, tasks=_tasks(holdouts))
        return evaluate_counterfactual_trajectory(
            args_common["obj"],
            trajectory,
            expected_trajectory_hash=args.trajectory_hash,
            holdouts=holdouts,
        )
    return evaluate_net_trajectory(
        **args_common,
        holdouts=holdouts,
        expected_trajectory_hash=args.trajectory_hash,
    )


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
