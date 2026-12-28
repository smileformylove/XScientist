"""Offline, point-in-time retrieval over verified sparse video samples.

The private cache holds derived features and provenance, never media or prose.
A pin supplied independently by the caller allows reusing RGB summaries. Without
a pin even those features are recomputed. All citations come from the live graph.
"""

from __future__ import annotations

import colorsys
import hashlib
import json
import os
import re
import unicodedata
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ai_scientist.protocol.canonical_json import (
    canonical_content_hash,
    canonical_json_bytes,
)
from ai_scientist.utils.privacy import redact_sensitive_text
from ai_scientist.utils.safe_files import read_bounded_regular_file
from ai_scientist.utils.semantic_memory import estimate_text_tokens

from .research_git import (
    ResearchGitError,
    _repository_common_git_dir,
    _repository_read_lock,
    load_repository_config,
)
from .research_vcs import ResearchRepository
from .video_catalog import _candidates
from .video_cues import video_cues
from .video_evidence import (
    TIME_ORIGIN,
    VIDEO_EVIDENCE_PROTOCOLS,
    _VideoArtifacts,
    _asset,
    _number,
    _video_evidence,
    _video_objects,
    _video_text_excerpt,
)
from .video_observation import _load_video_observation
from .video_region import _decode
from .video_retrieval import OCR_PRODUCER, VIDEO_TEXT_PROTOCOL, _text_segments

_PROTOCOL = "xscientist.video-semantic-index.v1"
_MAX_INDEX_BYTES = 8 * 1024**2
_MAX_FRAMES = 512
_MIN_COSINE = 0.85

# Keep visual labels separate from unknown words. Chinese phrases and English
# inflections map to the same dimensions. Preserve unknown Han bigrams for OCR.
_ALIASES = {
    "red": "红 红色",
    "green": "绿 绿色",
    "blue": "蓝 蓝色",
    "yellow": "黄色 黄",
    "orange": "橙色 橙",
    "purple": "紫色 紫 violet",
    "cyan": "青色",
    "pink": "粉色 粉红色 magenta",
    "white": "白色 白 白屏",
    "black": "黑色 黑 黑屏",
    "gray": "灰色 grey",
    "dark": "暗 昏暗 暗淡 dim darker",
    "bright": "亮 明亮 发亮 brighter light",
    "change": "变化 变动 切换 转场 突变 切镜 changes changed transition cut",
    "flash": "闪 闪光 闪烁 flashes flashing",
    "marker": "标记 标识 标志 markers",
    "left": "左边 左侧 左",
    "right": "右边 右侧 右",
    "stop": "停止 停下 停止了 stops stopped",
    "move": "移动 moves moving moved",
    "dot": "圆点 光点 小点 dots",
    "warning": "警告 警示 warnings alert",
    "error": "错误 报错 errors",
    "start": "开始 启动 starts",
    "end": "结束 ends",
    "sample": "样本 采样 samples",
    "signal": "信号 signals",
}
_CANONICAL = {alias: key for key, value in _ALIASES.items() for alias in value.split()}
_SKIP = set(
    "a an and at can did do for find footage frame frames from has have in is it of on or "
    "please screen see show shows the there this that time video visible was were what "
    "when where which with does appears appear seen during to any color scene point "
    "视频 画面 哪些 哪个 什么时候 何时 哪里 出现 是否 有没有 找到 查找 显示 哪一帧 时间 颜色".split()
)
_HAN = re.compile(
    "|".join(
        sorted(
            (w for w in _CANONICAL.keys() | _SKIP if not w.isascii()),
            key=lambda x: (-len(x), x),
        )
    )
)


def _terms(value: str) -> set[str]:
    value = unicodedata.normalize("NFKC", redact_sensitive_text(value)).casefold()
    value = re.sub(r"\[redacted(?:_[a-z]+)?\]", " ", value)
    value = _HAN.sub(lambda m: " " + _CANONICAL.get(m[0], "") + " ", value)
    terms = {_CANONICAL.get(w, w) for w in re.findall("[a-z0-9]+", value)}
    for word in re.findall(r"[\u3400-\u9fff]{2,}", value):
        terms.update(word[i : i + 2] for i in range(len(word) - 1))
    return terms - _SKIP


def _features(terms: set[str]) -> list[str]:
    # A local search aid, not anonymization. Keep the file private.
    return sorted(hashlib.sha256(w.encode()).hexdigest()[:24] for w in terms)


def _mean_rgb(png: bytes) -> list[int]:
    with _decode(png) as image:
        return _image_rgb(image)


def _image_rgb(image) -> list[int]:
    count = image.width * image.height
    hist = image.histogram()
    return [
        round(sum(i * n for i, n in enumerate(hist[j : j + 256])) / count)
        for j in (0, 256, 512)
    ]


def _visual(rgb: list[int], previous: list[int] | None) -> dict:
    r, g, b = rgb
    luma = round(0.299 * r + 0.587 * g + 0.114 * b)
    hue, saturation, _ = colorsys.rgb_to_hsv(r, g, b)
    if max(rgb) < 42:
        color = "black"
    elif saturation < 0.18:
        color = "white" if luma >= 218 else "gray"
    else:
        color = next(
            label
            for upper, label in (
                (15, "red"),
                (43, "orange"),
                (74, "yellow"),
                (160, "green"),
                (195, "cyan"),
                (253, "blue"),
                (290, "purple"),
                (345, "pink"),
                (361, "red"),
            )
            if hue * 360 < upper
        )
    tags = [color]
    if luma < 55:
        tags.append("dark")
    if luma > 205:
        tags.append("bright")
    if previous is not None and max(abs(x - y) for x, y in zip(rgb, previous)) >= 90:
        tags.append("change")
        if luma > 205 and max(previous) < 120:
            tags.append("flash")
    return {"mean_rgb": rgb, "luma": luma, "tags": tags}


@dataclass
class _Timeline:
    header: dict
    frames: list[dict] = field(default_factory=list)
    rgb: dict[str, list[int]] = field(default_factory=dict)
    segments: list[dict] = field(default_factory=list)
    findings: list[dict] = field(default_factory=list)
    observations: dict[str, dict] = field(default_factory=dict)
    documents: dict[tuple[str, int], str] = field(default_factory=dict)
    feature_count: int = 0

    def features(self, ref: str, position: int, text: str) -> list[str]:
        self.documents[ref, position] = text
        words = _features(_terms(text))
        self.feature_count += len(words)
        if self.feature_count > 200_000:
            raise ResearchGitError("video semantic index exceeds the term limit")
        return words

    def encode(self) -> bytes:
        raw = canonical_json_bytes(
            {
                **self.header,
                "frames": self.frames,
                "mean_rgb": self.rgb,
                "segments": self.segments,
                "findings": self.findings,
            }
        )
        if len(raw) > _MAX_INDEX_BYTES:
            raise ResearchGitError("video semantic index exceeds the size limit")
        return raw


def _sample_key(frame: dict, region: dict | None) -> tuple:
    # Each snapshot covers one verified source and stream. The parent evidence
    # ID and sampling window can differ across observations of the same region.
    roi = tuple(sorted(region["roi"].items())) if region else None
    return frame["timestamp_seconds"], roi


def _records(repo, asset_ids):
    """Read the bounded ledger inventories once for a group of assets."""
    return (
        _video_objects(repo, "evidence"),
        _video_objects(repo, "source_snapshot"),
        list(_candidates(repo, set(asset_ids))),
    )


def _snapshot(
    repo, asset, artifacts, cached: dict | None = None, *, records=None, rgb_reader=None
) -> _Timeline:
    from .video_workflow import _observation_view

    source = asset["payload"]
    asset_id = asset["object_id"]
    artifacts.path(source["content_hash"])
    state = _Timeline(
        {
            "protocol_kind": _PROTOCOL,
            "asset_id": asset_id,
            "source_content_hash": source["content_hash"],
            "stream_index": source["media"]["stream_index"],
            "time_origin": TIME_ORIGIN,
        }
    )
    commitments = {asset_id: source["source_hash"]}
    sample_hashes: dict[tuple, str] = {}
    evidence, sources, observations = records or _records(repo, [asset_id])
    for record in evidence:
        payload = record["payload"]
        if (
            payload.get("protocol_kind") not in VIDEO_EVIDENCE_PROTOCOLS
            or payload.get("source_id") != asset_id
        ):
            continue
        if len(state.frames) + len(payload["frames"]) > _MAX_FRAMES:
            raise ResearchGitError(
                "video semantic index supports up to 512 sampled frames"
            )
        _video_evidence(repo, record, artifacts)
        ref = record["object_id"]
        commitments[ref] = payload["evidence_hash"]
        region = payload["selector"].get("region")
        for frame in payload["frames"]:
            digest = frame["artifact_hash"]
            if sample_hashes.setdefault(_sample_key(frame, region), digest) != digest:
                raise ResearchGitError(
                    "conflicting video frame hashes at the same timestamp and region"
                )
            if digest not in state.rgb:
                data = artifacts.frame_bytes(digest)
                if rgb_reader is not None:
                    state.rgb[digest] = rgb_reader(digest, data)
                elif cached is None:
                    state.rgb[digest] = _mean_rgb(data)
                else:
                    color = cached.get(digest)
                    if (
                        not isinstance(color, list)
                        or len(color) != 3
                        or any(type(x) is not int or not 0 <= x <= 255 for x in color)
                    ):
                        raise ResearchGitError("invalid video semantic color feature")
                    state.rgb[digest] = color
            state.frames.append(
                {
                    "frame_ref": {"evidence_id": ref, **frame},
                    "region": region,
                }
            )
    if not state.frames:
        raise ResearchGitError("sample video evidence before indexing this asset")
    state.frames.sort(
        key=lambda r: (
            r["frame_ref"]["timestamp_seconds"],
            r["frame_ref"]["evidence_id"],
        )
    )
    for record in sources:
        payload = record["payload"]
        if (
            payload.get("protocol_kind") != VIDEO_TEXT_PROTOCOL
            or payload.get("source_id") != asset_id
        ):
            continue
        if len(state.segments) + payload["segment_count"] > 8192:
            raise ResearchGitError(
                "video semantic index supports up to 8192 text segments"
            )
        _, segments = _text_segments(repo, record, artifacts)
        ref = record["object_id"]
        commitments[ref] = payload["source_hash"]
        ocr_ref = None
        if payload["producer"]["name"] == OCR_PRODUCER:
            ocr_ref = next(
                edge["target"]
                for edge in record["relations"]
                if edge.get("role") == "ocr_frames" and edge["type"] == "derived_from"
            )
        for i, segment in enumerate(segments):
            state.segments.append(
                {
                    "index_ref": ref,
                    "segment_index": i,
                    "text_kind": payload["text_kind"],
                    "start_seconds": segment["start_seconds"],
                    "end_seconds": segment["end_seconds"],
                    "ocr_evidence_id": ocr_ref,
                    "features": state.features(ref, i, segment["text"]),
                }
            )
    for record, inspection in observations:
        if {item["source_id"] for item in inspection["items"]} != {asset_id}:
            continue
        if len(state.observations) >= 128:
            raise ResearchGitError(
                "video semantic index supports up to 128 observations"
            )
        ref = record["object_id"]
        observation, receipt = _load_video_observation(repo, ref, artifacts=artifacts)
        view = _observation_view(ref, observation, receipt)
        if view["asset_id"] != asset_id:
            raise ResearchGitError("video observation changed during indexing")
        commitments[ref] = observation["context_hash"]
        state.observations[ref] = {**view, "reused": True}
        for i, finding in enumerate(observation["findings"]):
            state.findings.append(
                {
                    "observation_ref": ref,
                    "finding_index": i,
                    "frame_refs": finding["frame_refs"],
                    "features": state.features(ref, i, finding["statement"]),
                }
            )
    state.segments.sort(
        key=lambda row: (row["start_seconds"], row["index_ref"], row["segment_index"])
    )
    state.findings.sort(key=lambda row: (row["observation_ref"], row["finding_index"]))
    state.header.update(
        inventory_hash=canonical_content_hash(commitments),
        frame_count=len(state.frames),
        text_segment_count=len(state.segments),
        observation_count=len(state.observations),
        finding_count=len(state.findings),
    )
    return state


def _write_new(repo: ResearchRepository, path: str | Path, data: bytes) -> None:
    """Create a private file without replacing files or writing into CAS or Git."""
    try:
        target = Path(path)
        parent = target.parent.resolve(strict=True)
        storage = load_repository_config(repo.path)["storage"]
        forbidden = (
            _repository_common_git_dir(repo.path),
            *(
                (repo.path / storage[key]).resolve()
                for key in ("root", "pointer_directory")
            ),
        )
        if any(parent.is_relative_to(root) for root in forbidden):
            raise ValueError
        if any(
            part.casefold() in {".git", ".ara-store", ".xscientist", "research-objects"}
            for part in parent.parts
        ):
            raise ValueError
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        if os.open in os.supports_dir_fd and hasattr(os, "O_DIRECTORY"):
            directory = os.open(parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            try:
                if not os.path.samestat(os.fstat(directory), parent.stat()):
                    raise ValueError
                fd = os.open(target.name, flags, 0o600, dir_fd=directory)
            finally:
                os.close(directory)
        else:
            fd = os.open(parent / target.name, flags, 0o600)
        with os.fdopen(fd, "wb") as output:
            output.write(data)
    except (OSError, TypeError, ValueError, RuntimeError):
        raise ResearchGitError(
            "choose a new writable file outside Git, the ledger and CAS"
        ) from None


def _digest(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def index_video_semantic(
    repo: str | Path, asset_id: str, *, out: str | Path
) -> dict[str, Any]:
    """Build a bounded snapshot from registered frame, cue and observation records."""
    repository = ResearchRepository(repo)
    with _repository_read_lock(repository.path):
        asset = _asset(repository, asset_id)
        state = _snapshot(repository, asset, _VideoArtifacts(repository))
        raw = state.encode()
        _write_new(repository, out, raw)
    return {**state.header, "index_hash": _digest(raw)}


def _load(repo, asset, artifacts, path, pin):
    try:
        data = read_bounded_regular_file(
            path, maximum=_MAX_INDEX_BYTES, label="semantic"
        )
    except (TypeError, ValueError, OSError):
        raise ResearchGitError(
            "video semantic index requires a bounded regular file"
        ) from None
    digest = _digest(data)
    cached = None
    if pin is not None:
        if pin != digest:
            raise ResearchGitError("video semantic index hash mismatch")
        try:
            cached = json.loads(data)["mean_rgb"]
            if not isinstance(cached, dict):
                raise ValueError
        except (TypeError, ValueError, RecursionError, KeyError):
            raise ResearchGitError("invalid video semantic index") from None
    state = _snapshot(repo, asset, artifacts, cached)
    if state.encode() != data:
        raise ResearchGitError(
            "stale or inconsistent video semantic index; rebuild for this asset"
        )
    return state, digest


def _point(frame):
    return frame["evidence_id"], frame["timestamp_seconds"], frame["artifact_hash"]


def _embedding_scores(known, query, frames) -> tuple[dict, dict]:
    """Validate all caller-provided vectors, including out-of-window entries."""
    if query is None and frames is None:
        return {}, {}
    from .skill_semantic import PrecomputedEmbeddings

    if (
        not isinstance(query, Mapping)
        or set(query) != {"space", "vector"}
        or not isinstance(query["space"], str)
        or not 1 <= len(query["space"]) <= 128
        or not query["space"].strip()
        or not isinstance(frames, Mapping)
        or not 1 <= len(frames) <= _MAX_FRAMES
        or not set(frames).issubset(known)
    ):
        raise ResearchGitError("provide paired embeddings for indexed video frames")
    vectors = {}
    for digest, entry in frames.items():
        if (
            not isinstance(entry, Mapping)
            or set(entry) != {"space", "vector"}
            or entry["space"] != query["space"]
        ):
            raise ResearchGitError("video embeddings must use one declared space")
        vectors[digest] = entry["vector"]
    try:
        model = PrecomputedEmbeddings(query["vector"], vectors)
        scores = {digest: model.similarity(digest) for digest in vectors}
        # Only commitments leave this process. The search report cannot be
        # replayed with different inputs while retaining the same report hash.
        metadata = {
            "space_hash": canonical_content_hash(query["space"]),
            "dimensions": len(query["vector"]),
            "frame_count": len(vectors),
            "minimum_cosine": _MIN_COSINE,
            "input_hash": canonical_content_hash(
                {
                    "query": list(query["vector"]),
                    "frames": {
                        key: canonical_content_hash(list(v))
                        for key, v in vectors.items()
                    },
                }
            ),
        }
    except (ResearchGitError, ValueError, TypeError, OverflowError):
        raise ResearchGitError(
            "invalid video embedding or incompatible dimensions"
        ) from None
    return scores, metadata


def _score(query, features) -> float:
    return round(len(query.intersection(features)) / len(query), 6) if query else 0.0


def _cited(state, query, start, end):
    rows = defaultdict(list)
    # A workflow replays the whole receipt. Do not expose a comparison with
    # missing citations or allow replay of a second, out-of-window finding.
    allowed = {
        ref
        for ref, view in state.observations.items()
        if all(
            start <= p["timestamp_seconds"] < end
            for finding in view["findings"]
            for p in finding["frame_refs"]
        )
    }
    for row in state.findings:
        ref = row["observation_ref"]
        if ref not in allowed:
            continue
        hit = {
            "observation_ref": ref,
            "finding_index": row["finding_index"],
            "statement": state.documents[ref, row["finding_index"]],
            "frame_refs": row["frame_refs"],
            "scientific_status": "unverified_model_response",
            "score": _score(query, row["features"]),
        }
        for point in row["frame_refs"]:
            rows[_point(point)].append(hit)
    return rows


def _timed_text(state, query, frames):
    """Sweep cue starts and sampled PTS. At most one hit per source kind."""
    import heapq

    queues = defaultdict(list)
    position = 0
    segments = state.segments
    for row in frames:
        point = row["frame_ref"]
        timestamp = point["timestamp_seconds"]
        while (
            position < len(segments)
            and segments[position]["start_seconds"] <= timestamp
        ):
            cue = segments[position]
            score = _score(query, cue["features"])
            if score and timestamp < cue["end_seconds"]:
                key = cue["text_kind"], cue["ocr_evidence_id"]
                heapq.heappush(queues[key], (-score, position))
            position += 1
        # Imported OCR has no crop binding and only describes the full frame.
        # Locally derived OCR must cite its own evidence, even at the same PTS.
        keys = [
            ("transcript", None),
            ("caption", None),
            ("shot", None),
            ("ocr", point["evidence_id"]),
        ]
        if not row["region"]:
            keys.append(("ocr", None))
        candidates = []
        for key in keys:
            heap = queues[key]
            while heap and segments[heap[0][1]]["end_seconds"] <= timestamp:
                heapq.heappop(heap)
            if heap:
                candidates.append(heap[0])
        matches = []
        for negative, i in sorted(candidates)[:2]:
            cue = segments[i]
            ref = cue["index_ref"]
            excerpt = _video_text_excerpt(
                state.documents[ref, cue["segment_index"]], 64
            )
            matches.append(
                {
                    **{k: v for k, v in cue.items() if k != "features"},
                    "score": -negative,
                    "excerpt": excerpt,
                    "verification_status": "unverified_source_text",
                }
            )
        yield row, matches


def _rank(state, query, start, end, embeddings):
    if not query and not embeddings:
        return []
    citations = _cited(state, query, start, end)
    frames = [
        row
        for row in state.frames
        if start <= row["frame_ref"]["timestamp_seconds"] < end
    ]
    ranked = []
    previous = {}
    for row, texts in _timed_text(state, query, frames):
        frame = row["frame_ref"]
        evidence_id, timestamp, digest = _point(frame)
        prior = previous.get(evidence_id)
        visual = _visual(
            state.rgb[digest], state.rgb[prior["artifact_hash"]] if prior else None
        )
        if "change" in visual["tags"]:
            visual["previous_frame_ref"] = prior
        previous[evidence_id] = frame
        findings = citations[_point(frame)]
        best = max(findings, key=lambda x: x["score"], default=None)
        scores = {
            "visual": _score(query, _features(set(visual["tags"]))),
            "text": max((cue["score"] for cue in texts), default=0.0),
            "observation": best["score"] if best else 0.0,
        }
        if embeddings:
            score = embeddings.get(digest, 0.0)
            scores["embedding"] = score if score >= _MIN_COSINE else 0.0
        if not any(scores.values()):
            continue
        ranked.append(
            {
                **row,
                "timestamp_seconds": timestamp,
                "visual": visual,
                "text_matches": texts,
                "findings": [best] if best else [],
                "observation_refs": [best["observation_ref"]] if best else [],
                "scores": scores,
                "score": round(sum(scores.values()) / len(scores), 6),
            }
        )
    # Aliases of identical pixels may have different citations. Prefer the
    # strongest, keeping distinct ROIs and times even when PNG bytes coincide.
    distinct = {}
    for row in sorted(
        ranked, key=lambda r: (-r["score"], -len(r["findings"]), r["timestamp_seconds"])
    ):
        key = _sample_key(row["frame_ref"], row["region"])
        distinct.setdefault(key, row)
    return list(distinct.values())


def _context(rows: list[dict]) -> dict:
    return {
        "results": rows,
        "frame_refs": [row["frame_ref"] for row in rows],
        "observation_refs": sorted(
            {ref for row in rows for ref in row["observation_refs"]}
        ),
        "event_index_refs": sorted(
            {cue["index_ref"] for row in rows for cue in row["text_matches"]}
        ),
    }


def _select(
    repo, artifacts, states, ranked, query, limit, budget, *, multi_asset=False
):
    from .video_workflow import VideoReview

    assets = sorted(states)
    observations = {
        ref: view
        for state in states.values()
        for ref, view in state.observations.items()
    }
    review = None
    result = _context([])
    cost = replay = skipped = over_limit = 0
    replay_assets = set()
    cue_views = {}
    for row in ranked:
        if len(result["results"]) >= limit:
            break
        proposed = _context([*result["results"], row])
        targets = replay_assets
        if row["observation_refs"] or row["text_matches"]:
            targets = replay_assets | {row.get("asset_id", assets[0])}
        if (
            len(proposed["observation_refs"]) > 4
            or len(proposed["event_index_refs"]) > 8
            or len(targets) > 8
        ):
            over_limit += 1
            continue
        tokens = estimate_text_tokens(proposed)
        if tokens > budget:
            skipped += 1
            continue
        # Charge the full, unabridged offline workflow view separately from
        # the search response. An authorized index may expose additional cues.
        replay_tokens = 0
        if targets:
            if review is None:
                review = VideoReview(
                    repo,
                    assets,
                    model=None,
                    client=None,
                    observation_refs=(),
                    max_calls=1,
                    max_frames=1,
                    max_decodes=0,
                )
            for ref in proposed["event_index_refs"]:
                if ref not in cue_views:
                    cue_views[ref] = video_cues(
                        repo, ref, targets, artifacts, query=query
                    )
            review.indexes = [cue_views[ref] for ref in proposed["event_index_refs"]]
            review.results = [observations[ref] for ref in proposed["observation_refs"]]
            replay_tokens = estimate_text_tokens(review.view(sorted(targets)))
        if replay_tokens > budget:
            skipped += 1
            continue
        result, cost, replay = proposed, tokens, replay_tokens
        replay_assets = targets
    if multi_asset:
        result.update(
            skipped_for_replay_limit=over_limit,
            replay_asset_ids=sorted(replay_assets),
        )
    return {
        **result,
        "estimated_tokens": cost,
        "estimated_replay_tokens": replay,
        "skipped_for_budget": skipped,
        "budget_tokens": budget,
        "match_count": len(ranked),
        "omitted_count": len(ranked) - len(result["results"]),
    }


def search_video_semantic(
    repo: str | Path,
    asset_id: str,
    query: str,
    *,
    index: str | Path,
    index_hash: str | None = None,
    start_seconds: float = 0,
    end_seconds: float | None = None,
    limit: int = 4,
    budget_tokens: int = 4096,
    query_embedding: Mapping[str, Any] | None = None,
    frame_embeddings: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Return verified sample locators and unverified, replayable observations.

    Optional embeddings are supplied by the caller, never fetched or saved.
    The query and each entry keyed by PNG artifact hash have the same shape:
    {"space": "encoder@revision", "vector": [0.1, 0.2, ...]}.
    """
    if not isinstance(query, str) or not query.strip() or len(query) > 512:
        raise ResearchGitError("video semantic query must contain 1-512 characters")
    if type(limit) is not int or not 1 <= limit <= 4:
        raise ResearchGitError("video semantic result limit must be 1-4")
    if type(budget_tokens) is not int or not 1 <= budget_tokens <= 8192:
        raise ResearchGitError("video semantic budget must be 1-8192 tokens")
    try:
        query_hash = canonical_content_hash(query)
    except ValueError:
        raise ResearchGitError("invalid text in video semantic query") from None
    repository = ResearchRepository(repo)
    with _repository_read_lock(repository.path):
        asset = _asset(repository, asset_id)
        duration = asset["payload"]["media"]["duration_seconds"]
        start = _number(start_seconds, "start_seconds")
        end = duration if end_seconds is None else _number(end_seconds, "end_seconds")
        if not start < end <= duration:
            raise ResearchGitError(
                "semantic interval must be inside the video duration"
            )
        artifacts = _VideoArtifacts(repository)
        state, digest = _load(repository, asset, artifacts, index, index_hash)
        embeddings, metadata = _embedding_scores(
            state.rgb, query_embedding, frame_embeddings
        )
        ranked = _rank(state, set(_features(_terms(query))), start, end, embeddings)
        selected = _select(
            repository,
            artifacts,
            {asset["object_id"]: state},
            ranked,
            query,
            limit,
            budget_tokens,
        )
    report = {
        **state.header,
        "protocol_kind": "xscientist.video-semantic-search.v1",
        "index_hash": digest,
        "query_hash": query_hash,
        "selector": {"start_seconds": start, "end_seconds": end},
        **selected,
        **({"embedding": metadata} if metadata else {}),
        "coverage_kind": "sparse_frames",
        "audio_inspected": False,
        "continuous_coverage_established": False,
        "limitations": (
            "Pixel means and changes between samples only locate candidates. "
            "Text is a time cue. Model statements are unverified. Workflow replay "
            "includes full observations and may show other cues from selected indexes."
        ),
    }
    report["search_hash"] = canonical_content_hash(report)
    return report
