"""Video asset/evidence commands registered by the native research CLI."""

from __future__ import annotations

import argparse
from typing import Any


def add_video_commands(subparsers: Any) -> None:
    parser = subparsers.add_parser(
        "video", help="Manage CAS video assets and timestamped evidence."
    )
    commands = parser.add_subparsers(dest="video_command", required=True)
    action_request = commands.add_parser(
        "action-request",
        help="Bind two unordered descriptions to a verified full-frame window.",
    )
    actions = commands.add_parser(
        "search-actions",
        help="Locate a two-phase action using ordered clips or a pinned visual review.",
    )
    for command in (action_request, actions):
        command.add_argument("--asset", required=True)
        command.add_argument(
            "--step",
            action="append",
            required=True,
            help="Supply two distinct descriptions.",
        )
        command.add_argument("--start", type=float, default=0.0)
        command.add_argument("--end", type=float)
        command.add_argument("--max-gap", type=float, default=2.0)
    actions.add_argument("--video-model-dir", help="Trusted local X-CLIP checkpoint.")
    actions.add_argument(
        "--track", action="store_true", help="Use camera-compensated target motion."
    )
    actions.add_argument(
        "--target-box",
        type=float,
        nargs=4,
        metavar=("X", "Y", "WIDTH", "HEIGHT"),
        help="With --track, follow this normalized initial target only.",
    )
    actions.add_argument(
        "--review", help="Local structured visual review of this exact window."
    )
    actions.add_argument(
        "--review-hash", help="Trusted canonical content hash of the review."
    )
    actions.add_argument("--calibration", help="Per-source negative calibration JSON.")
    confirm = commands.add_parser(
        "confirm-action",
        help="Check an existing candidate against a separate review without shifting it.",
    )
    confirm.add_argument("--asset", required=True)
    confirm.add_argument("--step", action="append", required=True)
    confirm.add_argument("--search", required=True, help="Original action search JSON.")
    confirm.add_argument("--search-hash", required=True, help="Trusted search_hash.")
    confirm.add_argument("--review", required=True, help="Separate review JSON.")
    confirm.add_argument(
        "--review-hash", required=True, help="Trusted canonical review hash."
    )
    actions.add_argument(
        "--calibration-hash", help="Trusted calibration_hash from calibrate-actions."
    )
    calibrate = commands.add_parser(
        "calibrate-actions",
        help="Fit a cutoff from independent negative action searches.",
    )
    calibrate.add_argument(
        "--negative",
        nargs=3,
        action="append",
        required=True,
        metavar=("KIND", "FILE", "SEARCH_HASH"),
        help="Repeat for reverse and missing cases per source.",
    )
    calibrate.add_argument("--target-fpr", type=float, default=0.2)
    evaluate = commands.add_parser(
        "evaluate",
        help="Compare local sampling policies on synthetic clips, without a model.",
    )
    evaluate.add_argument("--json", action="store_true", dest="as_json")
    seeks = commands.add_parser(
        "evaluate-seeks",
        help="Compare sequential and indexed tail reads on synthetic clips.",
    )
    seeks.add_argument("--json", action="store_true", dest="as_json")
    add = commands.add_parser("add", help="Register an immutable local video asset.")
    add.add_argument("source")
    add.add_argument("--title", default="")
    timeline = commands.add_parser(
        "index-timeline",
        help="Index presentation timestamps and keyframes for verified seeks.",
    )
    timeline.add_argument("--asset", required=True)
    indexed = []
    for suffix, label in (("vectors", "local pixel"), ("deep", "local CLIP")):
        vectors = commands.add_parser(
            f"index-{suffix}", help=f"Extract {label} descriptors from sampled frames."
        )
        vectors.add_argument(
            "--asset", required=True, action="append", help="Repeat for each source."
        )
        vectors.add_argument("--out", required=True, help="New private index file.")
        neighbors = commands.add_parser(
            f"search-{suffix}",
            help=f"Search {label} descriptors by text, image or exact sampled frame.",
        )
        neighbors.add_argument("query", nargs="?")
        neighbors.add_argument("--image", help="Use a local PNG or JPEG as the query.")
        neighbors.add_argument(
            "--evidence", help="Frame evidence ID, paired with --timestamp."
        )
        neighbors.add_argument(
            "--timestamp", type=float, help="Exact sample time in seconds."
        )
        if suffix == "deep":
            vectors.add_argument(
                "--previous-index",
                help="Reuse embeddings from a trusted prior build. List every desired asset with --asset.",
            )
            vectors.add_argument(
                "--previous-index-hash",
                help="Trusted SHA-256 from the prior build, required with --previous-index.",
            )
            neighbors.add_argument(
                "--hybrid",
                action="store_true",
                help="Blend cosine and local image similarity for aligned image or frame queries.",
            )
            neighbors.add_argument(
                "--min-score",
                type=float,
                help="Inclusive cutoff for cosine (-1 to 1) or hybrid similarity (0 to 1).",
            )
            for command in (vectors, neighbors):
                command.add_argument(
                    "--model-dir", required=True, help="Trusted local CLIP directory."
                )
        indexed.extend((vectors, neighbors))
    events = commands.add_parser(
        "search-events", help="Find sustained or ordered events across sampled videos."
    )
    events.add_argument("query", nargs="?", help="A sustained event.")
    events.add_argument(
        "--step", action="append", help="Repeat for 2 to 6 ordered steps."
    )
    events.add_argument(
        "--max-gap", type=float, default=2.0, help="Max seconds between matches."
    )
    events.add_argument("--min-samples", type=int, default=2)
    events.add_argument(
        "--model-dir", help="Trusted local CLIP directory for a deep index."
    )
    events.add_argument(
        "--min-score", type=float, help="Minimum per-sample match score."
    )
    events.add_argument(
        "--min-margin",
        type=float,
        help="Minimum cosine lead per sample or temporal pair (default 0.05). With --continuous, overrides the adaptive minimum change in lead.",
    )
    events.add_argument(
        "--continuous",
        action="store_true",
        help="Detect sustained changes in ordered deep steps with adaptive margins and refined boundaries.",
    )
    events.add_argument(
        "--temporal",
        action="store_true",
        help="Use local score peaks and transition margins for ordered deep queries.",
    )
    events.add_argument(
        "--max-peak-drop",
        type=float,
        help="Maximum drop from the same step's local peak with --temporal (0 to 1, default 0.05).",
    )
    events.add_argument(
        "--high-precision",
        action="store_true",
        help="Enable --temporal and require visual consistency and independent step contrast.",
    )
    events.add_argument(
        "--max-visual-drift",
        type=float,
        help="Maximum cosine distance between adjacent images of one step with --high-precision (0 to 2, default 0.05).",
    )
    for neighbors in (*indexed[1::2], events):
        neighbors.add_argument(
            "--asset",
            action="append",
            default=[],
            help="Restrict to a source. Repeat for more.",
        )
        neighbors.add_argument("--index", required=True, help="Private frame index.")
        neighbors.add_argument(
            "--index-hash", help="Trusted index hash retained at extraction."
        )
        neighbors.add_argument("--start", type=float, default=0)
        neighbors.add_argument("--end", type=float)
        neighbors.add_argument("--limit", type=int, default=4)
        neighbors.add_argument("--budget-tokens", type=int, default=4096)
    semantic = commands.add_parser(
        "index-semantic",
        help="Index existing frame pixels, aligned text and cited findings locally.",
    )
    semantic.add_argument("--asset", required=True)
    semantic.add_argument(
        "--out",
        required=True,
        help="New private cache file, e.g. /tmp/video-index.json.",
    )
    lookup = commands.add_parser(
        "search-semantic",
        help="Search a verified offline index of sampled video frames.",
    )
    lookup.add_argument("query")
    lookup.add_argument("--asset", required=True)
    lookup.add_argument(
        "--index", required=True, help="Local cache from index-semantic."
    )
    lookup.add_argument(
        "--index-hash",
        help="Trusted hash from index-semantic. Omit to recompute pixel features.",
    )
    lookup.add_argument("--start", type=float, default=0)
    lookup.add_argument("--end", type=float)
    lookup.add_argument("--limit", type=int, default=4)
    lookup.add_argument("--budget-tokens", type=int, default=4096)
    template = commands.add_parser(
        "replay-template",
        help="Print a disabled local permission template for a clocked run.",
    )
    replay = commands.add_parser(
        "replay",
        help="Align clocked run receipts with authorized local frames, without a model.",
    )
    for command in (template, replay):
        command.add_argument("--asset", required=True)
        command.add_argument("--run", required=True)
    replay.add_argument(
        "--evidence",
        action="append",
        required=True,
        help="Full-frame video evidence ID.",
    )
    replay.add_argument(
        "--grant",
        required=True,
        help="Local JSON permission file with paired monotonic/video windows.",
    )
    replay.add_argument(
        "--allow-replay", action="store_true", help="Allow this read-only comparison."
    )
    replay.add_argument(
        "--tolerance-ms",
        type=int,
        default=100,
        help="Maximum distance to a sampled frame (0-1000).",
    )
    listing = commands.add_parser("list", help="List video asset indexes.")
    observe = commands.add_parser(
        "observe", help="Bind an observation to sampled frames in a video interval."
    )
    observe.add_argument("--asset", required=True)
    observe.add_argument("--start", required=True, type=float)
    observe.add_argument("--end", required=True, type=float)
    observe.add_argument("--result", required=True)
    observe.add_argument("--max-frames", type=int, default=4)
    observe.add_argument(
        "--motion",
        action="store_true",
        help="Probe grayscale motion and retain transition brackets plus coverage (4-16 frame slots).",
    )
    observe.add_argument(
        "--refresh",
        action="store_true",
        help="Decode instead of reusing verified frames.",
    )
    observe.add_argument("--supports", action="append", default=[])
    observe.add_argument("--refutes", action="append", default=[])
    crop = commands.add_parser(
        "crop", help="Derive a verified region from sampled full frames."
    )
    crop.add_argument("--evidence", required=True)
    context = commands.add_parser(
        "context", help="Compile bounded, timestamped video evidence references."
    )
    context.add_argument("--evidence", action="append", required=True)
    context.add_argument("--max-frames", type=int, default=8)
    context.add_argument("--budget-tokens", type=int, default=2000)
    text = commands.add_parser(
        "index-text",
        help="Index normalized timed transcript, OCR, caption or shot text.",
    )
    text.add_argument("source")
    text.add_argument("--asset", required=True)
    text.add_argument(
        "--kind", required=True, choices=("transcript", "ocr", "caption", "shot")
    )
    text.add_argument("--producer", required=True)
    text.add_argument("--producer-version", required=True)
    ocr = commands.add_parser(
        "extract-ocr",
        help="Read sparse local frames with Tesseract and index text cues.",
    )
    ocr.add_argument("--asset", required=True)
    ocr.add_argument("--start", type=float, default=0)
    ocr.add_argument("--end", type=float)
    ocr.add_argument("--max-frames", type=int, default=8)
    ocr.add_argument(
        "--language",
        default="eng",
        help="Installed Tesseract languages, e.g. eng+chi_sim.",
    )
    ocr.add_argument(
        "--psm", type=int, default=6, help="Tesseract page segmentation mode (3-13)."
    )
    shots = commands.add_parser(
        "extract-shots", help="Index sparse FFmpeg visual change candidates locally."
    )
    shots.add_argument("--asset", required=True)
    shots.add_argument("--start", type=float, default=0)
    shots.add_argument("--end", type=float)
    shots.add_argument("--threshold", type=float, default=0.3)
    shots.add_argument("--max-candidates", type=int, default=32)
    search = commands.add_parser(
        "search", help="Retrieve content-bound video intervals offline."
    )
    search.add_argument("query")
    search.add_argument("--asset", action="append", default=[])
    search.add_argument("--target")
    search.add_argument("--start", type=float)
    search.add_argument("--end", type=float)
    search.add_argument("--limit", type=int, default=8)
    plan = commands.add_parser(
        "plan", help="Plan bounded video inspection without executing it."
    )
    plan.add_argument("query")
    plan.add_argument("--asset", required=True)
    plan.add_argument("--start", type=float, default=0)
    plan.add_argument("--end", type=float)
    plan.add_argument("--target")
    plan.add_argument("--max-frames", type=int, default=8)
    plan.add_argument("--max-decodes", type=int, default=4)
    inspect = commands.add_parser(
        "inspect",
        help="Call a configured VLM on evidence and record its actual frame inputs.",
    )
    inspect.add_argument("--evidence", action="append", required=True)
    inspect.add_argument("--message", required=True)
    inspect.add_argument("--model", required=True)
    inspect.add_argument("--max-frames", type=int, default=8)
    inspect.add_argument("--budget-tokens", type=int, default=4000)
    for command in (context, inspect):
        command.add_argument(
            "--frames-file",
            help="JSON list of exact evidence/timestamp/hash references.",
        )
    feedback = commands.add_parser(
        "feedback", help="Summarize host-recorded video inspection events."
    )
    feedback.add_argument("--asset", action="append", default=[])
    feedback.add_argument("--limit", type=int, default=128)
    observations = commands.add_parser(
        "observations",
        help="List unverified, frame-cited observations available for offline review.",
    )
    observations.add_argument(
        "--asset",
        action="append",
        default=[],
        help="Repeat to include all sources of a joint inspection. Omit for all assets.",
    )
    observations.add_argument(
        "--query",
        help="Rank frame-cited findings for one --asset, for offline workflow replay.",
    )
    observations.add_argument("--start", type=float, help="Inclusive with --query.")
    observations.add_argument("--end", type=float, help="Exclusive with --query.")
    observations.add_argument(
        "--budget-tokens", type=int, help="Offline replay budget with --query (4096)."
    )
    observations.add_argument(
        "--limit", type=int, help="List up to 32 by default, or up to 4 with --query."
    )
    run = commands.add_parser(
        "run",
        help="Retrieve, prepare bounded visual inputs, call a VLM and record execution feedback.",
    )
    run.add_argument("query")
    run.add_argument("--asset", required=True)
    run.add_argument("--model", required=True)
    run.add_argument("--start", type=float, default=0)
    run.add_argument("--end", type=float)
    run.add_argument("--target")
    run.add_argument("--max-frames", type=int, default=8)
    run.add_argument("--max-decodes", type=int, default=4)
    for command in (crop, plan, run):
        command.add_argument(
            "--roi",
            nargs=4,
            type=float,
            required=command is crop,
            metavar=("X", "Y", "WIDTH", "HEIGHT"),
            help="Normalized rectangle on the sampled frame, measured from the top left.",
        )
    for command in (plan, run, observations):
        command.add_argument(
            "--event-index", help="Focus on events from this source-bound text index."
        )
    for command in (inspect, run):
        command.add_argument(
            "--structured",
            action="store_true",
            help="Record unverified findings and gaps, checking citations against sent frames.",
        )
    for command in (
        action_request,
        actions,
        confirm,
        calibrate,
        add,
        timeline,
        *indexed,
        events,
        semantic,
        lookup,
        template,
        replay,
        listing,
        observe,
        crop,
        context,
        text,
        ocr,
        shots,
        search,
        plan,
        inspect,
        feedback,
        observations,
        run,
    ):
        command.add_argument("--repo", default=".")
        command.add_argument("--json", action="store_true", dest="as_json")
    for command in (add, timeline, observe, crop, text, ocr, shots, inspect, run):
        command.add_argument("--no-commit", action="store_true")


def run_video_command(args: argparse.Namespace) -> dict[str, Any]:
    if args.video_command == "calibrate-actions":
        from .video_action_calibration import calibrate_action_negatives, load_record

        if len(args.negative) > 512:
            from .research_git import ResearchGitError

            raise ResearchGitError("provide at most 512 negative reports")
        return calibrate_action_negatives(
            [(kind, load_record(path), pin) for kind, path, pin in args.negative],
            target_fpr=args.target_fpr,
        )
    if args.video_command == "confirm-action":
        from .video_actions import confirm_video_action
        from .video_action_calibration import load_record

        return confirm_video_action(
            args.repo,
            args.asset,
            steps=args.step,
            search=load_record(args.search),
            search_hash=args.search_hash,
            review=load_record(args.review),
            review_hash=args.review_hash,
        )
    if args.video_command in {"action-request", "search-actions"}:
        from .video_actions import action_request, search_video_actions
        from .video_action_calibration import load_record

        opts = dict(
            steps=args.step,
            start_seconds=args.start,
            end_seconds=args.end,
            max_gap_seconds=args.max_gap,
        )
        if args.video_command == "action-request":
            return action_request(args.repo, args.asset, **opts)
        return search_video_actions(
            args.repo,
            args.asset,
            **opts,
            model_dir=args.video_model_dir,
            tracking=args.track,
            box=(
                dict(zip(("x", "y", "width", "height"), args.target_box))
                if args.target_box
                else None
            ),
            review=load_record(args.review) if args.review is not None else None,
            review_hash=args.review_hash,
            calibration=(
                load_record(args.calibration) if args.calibration is not None else None
            ),
            calibration_hash=args.calibration_hash,
        )

    from .video_evidence import (
        build_video_evidence_pack,
        list_video_assets,
        record_video_evidence,
        register_video_asset,
    )

    roi = None
    if getattr(args, "roi", None):
        from .video_region import normalize_roi

        roi = normalize_roi(
            dict(zip(("x", "y", "width", "height"), args.roi, strict=True))
        )
    if args.video_command == "crop":
        from .video_crops import crop_video_evidence

        return crop_video_evidence(
            args.repo, args.evidence, roi=roi, commit=not args.no_commit
        )
    if args.video_command == "evaluate-seeks":
        from .video_seek_eval import evaluate_video_seeks

        return evaluate_video_seeks()
    if args.video_command == "evaluate":
        from .video_policy_eval import evaluate_video_policies

        return evaluate_video_policies()
    if args.video_command == "add":
        return register_video_asset(
            args.repo, args.source, title=args.title, commit=not args.no_commit
        )
    if args.video_command == "replay-template":
        from .video_replay import video_replay_template

        return video_replay_template(args.repo, args.asset, args.run)
    if args.video_command == "replay":
        from .video_replay import replay_video_run

        return replay_video_run(
            args.repo,
            args.asset,
            args.run,
            evidence_ids=args.evidence,
            grant_path=args.grant,
            allow_replay=args.allow_replay,
            tolerance_ms=args.tolerance_ms,
        )
    if args.video_command == "index-timeline":
        from .video_timeline import index_video_timeline

        return index_video_timeline(args.repo, args.asset, commit=not args.no_commit)
    if args.video_command in {"index-deep", "index-vectors"}:
        if args.video_command == "index-deep":
            from .video_deep import index_video_deep

            return index_video_deep(
                args.repo,
                args.asset,
                out=args.out,
                model_dir=args.model_dir,
                previous_index=args.previous_index,
                previous_index_hash=args.previous_index_hash,
            )
        from .video_vectors import index_video_vectors

        return index_video_vectors(args.repo, args.asset, out=args.out)
    if args.video_command in {"search-deep", "search-vectors"}:
        options = {}
        if args.video_command == "search-deep":
            from .video_deep import search_video_deep as search_frames

            options.update(
                model_dir=args.model_dir, hybrid=args.hybrid, min_score=args.min_score
            )
        else:
            from .video_vectors import search_video_vectors as search_frames

        return search_frames(
            args.repo,
            args.query,
            index=args.index,
            index_hash=args.index_hash,
            image=args.image,
            evidence_id=args.evidence,
            timestamp_seconds=args.timestamp,
            asset_ids=args.asset,
            start_seconds=args.start,
            end_seconds=args.end,
            limit=args.limit,
            budget_tokens=args.budget_tokens,
            **options,
        )
    if args.video_command == "search-events":
        from .video_events import search_video_events

        return search_video_events(
            args.repo,
            args.query,
            steps=args.step or (),
            index=args.index,
            index_hash=args.index_hash,
            asset_ids=args.asset,
            start_seconds=args.start,
            end_seconds=args.end,
            max_gap_seconds=args.max_gap,
            min_samples=args.min_samples,
            limit=args.limit,
            budget_tokens=args.budget_tokens,
            model_dir=args.model_dir,
            min_score=args.min_score,
            min_margin=args.min_margin,
            temporal=args.temporal,
            continuous=args.continuous,
            max_peak_drop=args.max_peak_drop,
            high_precision=args.high_precision,
            max_visual_drift=args.max_visual_drift,
        )
    if args.video_command == "index-semantic":
        from .video_semantic import index_video_semantic

        return index_video_semantic(args.repo, args.asset, out=args.out)
    if args.video_command == "search-semantic":
        from .video_semantic import search_video_semantic

        return search_video_semantic(
            args.repo,
            args.asset,
            args.query,
            index=args.index,
            index_hash=args.index_hash,
            start_seconds=args.start,
            end_seconds=args.end,
            limit=args.limit,
            budget_tokens=args.budget_tokens,
        )
    if args.video_command == "observe":
        return record_video_evidence(
            args.repo,
            args.asset,
            start_seconds=args.start,
            end_seconds=args.end,
            result=args.result,
            max_frames=args.max_frames,
            supports=args.supports,
            refutes=args.refutes,
            reuse_frames=not args.refresh,
            motion=args.motion,
            commit=not args.no_commit,
        )
    if args.video_command == "context":
        return build_video_evidence_pack(
            args.repo,
            args.evidence,
            max_frames=args.max_frames,
            budget_tokens=args.budget_tokens,
            frame_refs=_read_frame_refs(args.frames_file),
        )
    if args.video_command == "index-text":
        from .video_retrieval import register_video_text_index

        return register_video_text_index(
            args.repo,
            args.asset,
            args.source,
            text_kind=args.kind,
            producer=args.producer,
            producer_version=args.producer_version,
            commit=not args.no_commit,
        )
    if args.video_command == "extract-ocr":
        from .video_extractors import extract_video_ocr

        return extract_video_ocr(
            args.repo,
            args.asset,
            start_seconds=args.start,
            end_seconds=args.end,
            max_frames=args.max_frames,
            language=args.language,
            psm=args.psm,
            commit=not args.no_commit,
        )
    if args.video_command == "extract-shots":
        from .video_shots import extract_video_shots

        return extract_video_shots(
            args.repo,
            args.asset,
            start_seconds=args.start,
            end_seconds=args.end,
            threshold=args.threshold,
            max_candidates=args.max_candidates,
            commit=not args.no_commit,
        )
    if args.video_command == "search":
        from .video_retrieval import search_video_evidence

        return search_video_evidence(
            args.repo,
            args.query,
            asset_ids=args.asset,
            target_id=args.target,
            start_seconds=args.start,
            end_seconds=args.end,
            limit=args.limit,
        )
    if args.video_command == "plan":
        from .video_planning import plan_video_inspection

        return plan_video_inspection(
            args.repo,
            args.asset,
            args.query,
            start_seconds=args.start,
            end_seconds=args.end,
            max_frames=args.max_frames,
            max_decodes=args.max_decodes,
            event_index_id=args.event_index,
            roi=roi,
            target_id=args.target,
        )
    if args.video_command in {"inspect", "run"}:
        import contextlib
        import sys

        from .research_git import ResearchGitError
        from .video_inspection import inspect_video_evidence

        try:
            from ai_scientist.vlm import create_client
        except ImportError as exc:
            raise ResearchGitError(
                "video inspection requires the configured VLM provider dependencies"
            ) from exc
        frame_refs = (
            _read_frame_refs(args.frames_file)
            if args.video_command == "inspect"
            else None
        )
        with contextlib.redirect_stdout(sys.stderr):
            client, model = create_client(args.model)
        if args.video_command == "run":
            from .video_planning import run_video_inspection

            return run_video_inspection(
                args.repo,
                args.asset,
                args.query,
                client=client,
                model=model,
                start_seconds=args.start,
                end_seconds=args.end,
                max_frames=args.max_frames,
                max_decodes=args.max_decodes,
                event_index_id=args.event_index,
                roi=roi,
                structured=args.structured,
                target_id=args.target,
                commit=not args.no_commit,
            )
        return inspect_video_evidence(
            args.repo,
            args.evidence,
            message=args.message,
            client=client,
            model=model,
            max_frames=args.max_frames,
            frame_refs=frame_refs,
            budget_tokens=args.budget_tokens,
            structured=args.structured,
            commit=not args.no_commit,
        )
    if args.video_command == "feedback":
        from .video_inspection import video_execution_feedback

        return video_execution_feedback(
            args.repo, asset_ids=args.asset, limit=args.limit
        )
    if args.video_command == "observations":
        from .research_git import ResearchGitError
        from .video_catalog import list_video_observations, search_video_observations

        if args.query is not None:
            if len(args.asset) != 1:
                raise ResearchGitError(
                    "observation search requires exactly one --asset"
                )
            return search_video_observations(
                args.repo,
                args.asset[0],
                args.query,
                start_seconds=args.start if args.start is not None else 0,
                end_seconds=args.end,
                event_index_id=args.event_index,
                limit=args.limit if args.limit is not None else 4,
                budget_tokens=(
                    args.budget_tokens if args.budget_tokens is not None else 4096
                ),
            )
        if any(
            value is not None
            for value in (args.start, args.end, args.event_index, args.budget_tokens)
        ):
            raise ResearchGitError("observation search options require --query")
        return list_video_observations(
            args.repo,
            asset_ids=args.asset,
            limit=args.limit if args.limit is not None else 32,
        )
    return {"assets": list_video_assets(args.repo)}


def _read_frame_refs(path: str | None) -> list[dict[str, Any]] | None:
    if path is None:
        return None
    import json

    from ai_scientist.utils.safe_files import (
        BoundedFileError,
        read_bounded_regular_file,
    )
    from .research_git import ResearchGitError

    try:
        value = json.loads(
            read_bounded_regular_file(path, maximum=65536, label="frame_refs")
        )
    except (BoundedFileError, ValueError, UnicodeDecodeError) as exc:
        raise ResearchGitError(
            "frame references must be a bounded regular JSON file"
        ) from exc
    if not isinstance(value, list):
        raise ResearchGitError("frame references must be a JSON list")
    return value
