"""Offline similarity over verified video samples and their cited text.

The caller chooses the source set at build time. A trusted build hash permits
reuse of derived numbers, never of evidence bindings, frame bytes or prose.
"""

from __future__ import annotations

import io
import json
import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ai_scientist.protocol.canonical_json import (
    canonical_content_hash,
    canonical_json_bytes,
)
from ai_scientist.utils.safe_files import read_bounded_regular_file

from .research_git import ResearchGitError, _repository_read_lock
from .research_vcs import ResearchRepository
from .video_evidence import TIME_ORIGIN, _VideoArtifacts, _asset, _number
from .video_region import _decode
from .video_semantic import (
    _digest,
    _features,
    _image_rgb,
    _rank,
    _records,
    _sample_key,
    _select,
    _snapshot,
    _terms,
    _visual,
    _write_new,
)

_SPACE = "xscientist.rgb-layout-texture.v1"
_DIMENSIONS = 3 + 16 * 3 + 16
_MAX_BYTES = 8 * 1024**2
_MAX_ASSETS = 16
_ID = re.compile(r"rso-[0-9a-f]{16}")


def _vector(image) -> list[int]:
    """Global RGB, 4x4 tile RGB and local luma deviation from a 16x16 thumbnail."""
    from PIL import Image

    means, texture = [], []
    with image.resize((16, 16), Image.Resampling.BOX) as small:
        for top in range(0, 16, 4):
            for left in range(0, 16, 4):
                pixels = [
                    small.getpixel((x, y))
                    for y in range(top, top + 4)
                    for x in range(left, left + 4)
                ]
                means.extend(round(sum(channel) / 16) for channel in zip(*pixels))
                luma = [
                    (299 * r + 587 * g + 114 * b + 500) // 1000 for r, g, b in pixels
                ]
                average = sum(luma) / 16
                # Scale the mean absolute deviation into the same byte range.
                texture.append(min(255, round(sum(abs(y - average) for y in luma) / 8)))
    return [*_image_rgb(image), *means, *texture]


def _scores(query, candidate):
    """Similarities are 1 minus normalized RMS distance, including for all-black images."""

    def distance(start, stop):
        return sum((query[i] - candidate[i]) ** 2 for i in range(start, stop)) / (
            (stop - start) * 255**2
        )

    color, layout, texture = distance(0, 3), distance(3, 51), distance(51, 67)
    return {
        "color": round(1 - math.sqrt(color), 6),
        "layout": round(1 - math.sqrt(layout), 6),
        "texture": round(1 - math.sqrt(texture), 6),
        "visual_similarity": round(
            1 - math.sqrt(0.25 * color + 0.65 * layout + 0.10 * texture), 6
        ),
    }


def _image_query(path, *, encode=_vector):
    try:
        from PIL import Image, ImageOps
    except ImportError:
        raise ResearchGitError("Pillow is required for video image queries") from None
    try:
        data = read_bounded_regular_file(path, maximum=_MAX_BYTES, label="image")
        with Image.open(io.BytesIO(data), formats=["PNG", "JPEG"]) as image:
            if max(image.size) > 4096 or getattr(image, "n_frames", 1) != 1:
                raise ValueError
            image.verify()
        with Image.open(io.BytesIO(data), formats=["PNG", "JPEG"]) as image:
            with ImageOps.exif_transpose(image) as oriented:
                if "A" in oriented.getbands() or "transparency" in oriented.info:
                    with oriented.convert("RGBA") as rgba:
                        if rgba.getextrema()[3][0] < 255:
                            raise ValueError
                with oriented.convert("RGB") as rgb:
                    rgb.info.clear()
                    return _digest(data), encode(rgb)
    except ResearchGitError:
        raise
    except Exception:
        # Do not print codec diagnostics, metadata, or the supplied local path.
        raise ResearchGitError(
            "expected one opaque PNG or JPEG, at most 8 MiB and 4096 pixels per side"
        ) from None


def _ids(values, *, required):
    if (
        not isinstance(values, Sequence)
        or isinstance(values, (str, bytes))
        or len(values) > _MAX_ASSETS
        or (required and not values)
        or any(not isinstance(v, str) or not _ID.fullmatch(v) for v in values)
        or len(values) != len(set(values))
    ):
        raise ResearchGitError("provide up to 16 distinct full video asset IDs")
    return sorted(values)


def _collect(repo, ids, artifacts, cached=None, *, on_frame=None):
    """Reconstruct a canonical manifest solely from the live, validated graph."""
    vectors, states, manifest = {}, {}, {}
    sources = set()
    records = _records(repo, ids)

    def rgb(digest, data):
        if digest not in vectors:
            if cached is None:
                with _decode(data) as image:
                    if on_frame is not None:
                        image.info.clear()
                        on_frame(digest, image)
                        vector = _image_rgb(image)
                    else:
                        vector = _vector(image)
            else:
                vector = cached.get(digest)
                if (
                    not isinstance(vector, list)
                    or len(vector) != _DIMENSIONS
                    or any(type(x) is not int or not 0 <= x <= 255 for x in vector)
                ):
                    raise ResearchGitError("invalid or stale video vector index")
            vectors[digest] = vector
        return vectors[digest][:3]

    frames = segments = observations = features = 0
    for asset_id in ids:
        asset = _asset(repo, asset_id)
        payload = asset["payload"]
        stream = payload["content_hash"], payload["media"]["stream_index"]
        if stream in sources:
            raise ResearchGitError(
                "video vector index requires distinct source streams"
            )
        sources.add(stream)
        state = _snapshot(repo, asset, artifacts, records=records, rgb_reader=rgb)
        states[asset_id] = state
        frames += len(state.frames)
        segments += len(state.segments)
        observations += len(state.observations)
        features += state.feature_count
        if frames > 2048 or segments > 8192 or observations > 128 or features > 200_000:
            raise ResearchGitError(
                "video vector inventory exceeds the combined index limits"
            )
        manifest[asset_id] = {
            "snapshot_hash": _digest(state.encode()),
            "duration_seconds": payload["media"]["duration_seconds"],
            "source_content_hash": stream[0],
            "stream_index": stream[1],
        }
    return {
        "protocol_kind": "xscientist.video-vector-index.v1",
        "vector_space": _SPACE,
        "dimensions": _DIMENSIONS,
        "time_origin": TIME_ORIGIN,
        "asset_ids": ids,
        "asset_count": len(ids),
        "frame_count": frames,
        "vector_count": len(vectors),
        "text_segment_count": segments,
        "observation_count": observations,
        "assets": manifest,
        "vectors": vectors,
    }, states


def index_video_vectors(
    repo: str | Path, asset_ids: Sequence[str], *, out: str | Path
) -> dict[str, Any]:
    """Create a new private local index without invoking a model or video decoder."""
    ids = _ids(asset_ids, required=True)
    repository = ResearchRepository(repo)
    with _repository_read_lock(repository.path):
        snapshot, _ = _collect(repository, ids, _VideoArtifacts(repository))
        data = canonical_json_bytes(snapshot)
        if len(data) > _MAX_BYTES:
            raise ResearchGitError("video vector index exceeds 8 MiB")
        _write_new(repository, out, data)
    return {
        **{k: v for k, v in snapshot.items() if k != "vectors"},
        "index_hash": _digest(data),
    }


def _load(repo, artifacts, path, pin):
    try:
        data = read_bounded_regular_file(path, maximum=_MAX_BYTES, label="vectors")
        digest = _digest(data)
        if pin is not None and digest != pin:
            raise ResearchGitError("video vector index hash mismatch")
        stored = json.loads(data)
        ids = _ids(stored["asset_ids"], required=True)
        if (
            stored["vector_space"] != _SPACE
            or stored["dimensions"] != _DIMENSIONS
            or not isinstance(stored["vectors"], dict)
        ):
            raise ValueError
    except (KeyError, TypeError, ValueError, OSError, RecursionError):
        raise ResearchGitError(
            "invalid video vector index or inaccessible file"
        ) from None
    cached = stored["vectors"] if pin is not None else None
    live, states = _collect(repo, ids, artifacts, cached)
    if canonical_json_bytes(live) != data:
        raise ResearchGitError("stale or inconsistent video vector index; rebuild it")
    return live, states, digest


def _reference(states, evidence_id, timestamp_seconds):
    time = _number(timestamp_seconds, "timestamp_seconds")
    for asset, state in states.items():
        for row in state.frames:
            frame = row["frame_ref"]
            if (
                frame["evidence_id"] == evidence_id
                and frame["timestamp_seconds"] == time
            ):
                return asset, frame
    raise ResearchGitError(
        "the exact query frame must belong to the video vector index"
    )


def _similar(state, vectors, query, start, end, exclude_time):
    # Images do not grant any model prose or OCR access. Repeated samples
    # at distinct times remain independently addressable, even for still scenes.
    seen = set()
    scores = {}
    for row in state.frames:
        frame = row["frame_ref"]
        time = frame["timestamp_seconds"]
        if not start <= time < end or time == exclude_time:
            continue
        key = _sample_key(frame, row["region"])
        if key in seen:
            continue
        seen.add(key)
        digest = frame["artifact_hash"]
        if digest not in scores:
            scores[digest] = _scores(query, vectors[digest])
        yield {
            **row,
            "timestamp_seconds": time,
            "visual": _visual(state.rgb[digest], None),
            "text_matches": [],
            "findings": [],
            "observation_refs": [],
            "scores": scores[digest],
            "score": scores[digest]["visual_similarity"],
        }


def search_video_vectors(
    repo: str | Path,
    query: str | None = None,
    *,
    index: str | Path,
    index_hash: str | None = None,
    image: str | Path | None = None,
    evidence_id: str | None = None,
    timestamp_seconds: float | None = None,
    asset_ids: Sequence[str] = (),
    start_seconds: float = 0,
    end_seconds: float | None = None,
    limit: int = 4,
    budget_tokens: int = 4096,
) -> dict[str, Any]:
    """Find exact frame locators by text, a local image, or an indexed frame.

    A frame query searches other assets by default. Explicitly including the
    source asset allows other timestamps of that video. A time window applies
    to the candidates, not to the query frame.
    """
    selected = _ids(asset_ids, required=False)
    if sum(v is not None for v in (query, image, evidence_id)) != 1 or (
        evidence_id is None
    ) != (timestamp_seconds is None):
        raise ResearchGitError(
            "provide exactly one text, image, or evidence ID with timestamp"
        )
    if type(limit) is not int or not 1 <= limit <= 16:
        raise ResearchGitError("video vector result limit must be 1-16")
    if type(budget_tokens) is not int or not 1 <= budget_tokens <= 8192:
        raise ResearchGitError("video vector budget must be 1-8192 tokens")
    start = _number(start_seconds, "start_seconds")
    end = None if end_seconds is None else _number(end_seconds, "end_seconds")
    mode = "text" if query is not None else "image" if image is not None else "frame"
    if mode == "text":
        if not isinstance(query, str) or not query.strip() or len(query) > 512:
            raise ResearchGitError("video query must contain 1-512 characters")
        try:
            query_hash = canonical_content_hash(query)
        except ValueError:
            raise ResearchGitError("invalid text in video query") from None
        terms = set(_features(_terms(query)))
    elif mode == "image":
        query_hash, vector = _image_query(image)
    elif not isinstance(evidence_id, str) or not _ID.fullmatch(evidence_id):
        raise ResearchGitError("provide a full evidence ID for a frame query")

    repository = ResearchRepository(repo)
    with _repository_read_lock(repository.path):
        artifacts = _VideoArtifacts(repository)
        live, states, digest = _load(repository, artifacts, index, index_hash)
        if not set(selected) <= states.keys():
            raise ResearchGitError("requested asset is outside the video vector index")
        source = None
        if mode == "frame":
            source, reference = _reference(states, evidence_id, timestamp_seconds)
            vector = live["vectors"][reference["artifact_hash"]]
            query_hash = canonical_content_hash(
                {"asset_id": source, "frame_ref": reference}
            )
        targets = selected or [asset for asset in states if asset != source]
        if not targets:
            raise ResearchGitError(
                "no other asset indexed; select this asset to search other timestamps"
            )
        duration = max(live["assets"][asset]["duration_seconds"] for asset in targets)
        if end is None:
            end = duration
        if not start < end <= duration:
            raise ResearchGitError(
                "video search interval must be within the selected duration"
            )
        ranked = []
        for asset in targets:
            state = states[asset]
            if mode == "text":
                matches = _rank(state, terms, start, end, {})
                for row in matches:
                    if not row["scores"]["observation"]:
                        row["findings"] = []
                        row["observation_refs"] = []
            else:
                matches = _similar(
                    state,
                    live["vectors"],
                    vector,
                    start,
                    end,
                    reference["timestamp_seconds"] if asset == source else None,
                )
            ranked.extend({"asset_id": asset, **row} for row in matches)
        ranked.sort(
            key=lambda row: (
                -row["score"],
                row["asset_id"],
                row["timestamp_seconds"],
                row["frame_ref"]["evidence_id"],
            )
        )
        result = _select(
            repository,
            artifacts,
            {key: states[key] for key in targets},
            ranked,
            query or "",
            limit,
            budget_tokens,
            multi_asset=True,
        )
    report = {
        "protocol_kind": "xscientist.video-vector-search.v1",
        "index_hash": digest,
        "vector_space": _SPACE,
        "dimensions": _DIMENSIONS,
        "time_origin": TIME_ORIGIN,
        "mode": mode,
        "query_hash": query_hash,
        "asset_ids": targets,
        "selector": {"start_seconds": start, "end_seconds": end},
        "limit": limit,
        **result,
        "offline_replay_available": bool(result["observation_refs"]),
        "coverage_kind": "sparse_frames",
        "audio_inspected": False,
        "continuous_coverage_established": False,
        "limitations": (
            "Image results are nearest samples by color, layout and texture, even for weak matches. "
            "Text uses timed cues, visible tags and unverified model statements. "
            "Offline workflow replay requires a saved observation and can show additional cues."
        ),
    }
    report["search_hash"] = canonical_content_hash(report)
    return report
