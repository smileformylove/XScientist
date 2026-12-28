"""Offline text and image retrieval in a single, model-bound visual space.

LocalCLIPEncoder accepts only a fixed CLIP architecture and a single Safetensors
file. No model-hub lookup, automatic class resolution or pickled checkpoints.
The optional Python encoder is an explicitly supplied, trusted application object.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

from ai_scientist.protocol.canonical_json import (
    canonical_content_hash,
    canonical_json_bytes,
)
from ai_scientist.utils.safe_files import read_bounded_regular_file

from .research_git import ResearchGitError, _repository_read_lock
from .research_vcs import ResearchRepository
from .video_evidence import TIME_ORIGIN, _VideoArtifacts, _number
from .video_semantic import _digest, _sample_key, _select, _write_new
from .video_vectors import _collect, _ids, _image_query, _reference, _ID

_INDEX = "xscientist.video-deep-index.v1"
_SPACE = "xscientist.clip-safetensors.v1"
_HASH = re.compile(r"sha256:[a-f0-9]{64}")
_MAX_INDEX = 32 * 1024**2
_MAX_COMPONENTS = 1024**2
_SIDE = 32
_PATCH = 8
_WEIGHTS = {"semantic": 0.2, "rgb": 0.4, "structure": 0.4}


class VideoEncoder(Protocol):
    """Supply both towers of the same trusted, deterministic encoder."""

    model_hash: str
    preprocessing_hash: str
    vector_space: str
    dimensions: int

    def encode_image(self, image: Any) -> Sequence[float]: ...
    def encode_text(self, text: str) -> Sequence[float]: ...


def _check(condition):
    if not condition:
        raise ValueError("unsupported local CLIP configuration")


def _local_config(config, tokenizer):
    from transformers import CLIPConfig

    _check(config["model_type"] == "clip" and "auto_map" not in config)
    text, vision = config["text_config"], config["vision_config"]
    # Pass only architectural values. Ignore arbitrary model paths and never
    # interpret a remote class name, dynamic import or plugin from the folder.
    common = {
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "hidden_act",
        "layer_norm_eps",
    }
    text_keys = common | {
        "vocab_size",
        "max_position_embeddings",
        "bos_token_id",
        "eos_token_id",
        "pad_token_id",
    }
    vision_keys = common | {"image_size", "patch_size", "num_channels"}
    cfg = CLIPConfig(
        text_config={k: v for k, v in text.items() if k in text_keys},
        vision_config={k: v for k, v in vision.items() if k in vision_keys},
        projection_dim=config.get("projection_dim", 512),
    )
    t, v = cfg.text_config, cfg.vision_config
    for tower in (t, v):
        for value, upper in (
            (tower.hidden_size, 2048),
            (tower.num_hidden_layers, 48),
            (tower.num_attention_heads, 64),
            (tower.intermediate_size, 8192),
        ):
            _check(type(value) is int and 1 <= value <= upper)
        _check(tower.hidden_size % tower.num_attention_heads == 0)
        _check(tower.hidden_act in ("quick_gelu", "gelu", "gelu_new", "silu"))
        _check(0 < tower.layer_norm_eps < 1)
    _check(type(cfg.projection_dim) is int and 2 <= cfg.projection_dim <= 4096)
    _check(
        all(
            type(x) is int
            for x in (
                v.num_channels,
                v.patch_size,
                v.image_size,
                t.max_position_embeddings,
                t.vocab_size,
            )
        )
    )
    _check(v.num_channels == 3 and 1 <= v.patch_size <= v.image_size <= 768)
    _check(v.image_size % v.patch_size == 0 and v.image_size // v.patch_size <= 40)
    _check(2 <= t.max_position_embeddings <= 512 and 3 <= t.vocab_size <= 262144)
    _check(tokenizer.get_vocab_size() <= t.vocab_size)
    # Older OpenAI conversions used the legacy EOS=2 sentinel and pooled
    # the maximum token ID. Prefer the tokenizer's actual CLIP boundary IDs.
    for key, token in (
        ("bos_token_id", "<|startoftext|>"),
        ("eos_token_id", "<|endoftext|>"),
    ):
        known = tokenizer.token_to_id(token)
        if known is not None:
            setattr(t, key, known)
        _check(type(getattr(t, key)) is int and 0 <= getattr(t, key) < t.vocab_size)
    _check(t.eos_token_id != t.bos_token_id)
    cfg._attn_implementation = "eager"
    return cfg


def _processor(raw, size):
    from transformers import CLIPImageProcessor

    _check("auto_map" not in raw)
    _check(
        all(
            raw.get(key, True) is True
            for key in (
                "do_resize",
                "do_center_crop",
                "do_rescale",
                "do_normalize",
                "do_convert_rgb",
            )
        )
    )
    _check(raw.get("size", size) in (size, {"shortest_edge": size}))
    _check(raw.get("crop_size", size) in (size, {"height": size, "width": size}))
    options = {
        k: raw[k]
        for k in ("image_mean", "image_std", "rescale_factor", "resample")
        if k in raw
    }
    processor = CLIPImageProcessor(
        size={"shortest_edge": size},
        crop_size={"height": size, "width": size},
        **options,
    )
    _check(
        0 < processor.rescale_factor <= 1 and processor.resample in (0, 1, 2, 3, 4, 5)
    )
    _check(len(processor.image_mean) == len(processor.image_std) == 3)
    _check(all(math.isfinite(x) for x in processor.image_mean))
    _check(all(math.isfinite(x) and x > 0 for x in processor.image_std))
    return processor


class LocalCLIPEncoder:
    """CPU CLIP from regular local HF JSON files and one model.safetensors."""

    vector_space = _SPACE

    def __init__(self, model_dir: str | Path) -> None:
        try:
            import PIL
            import safetensors
            import tokenizers
            import torch
            import transformers
            from safetensors.torch import load
            from transformers import CLIPModel
        except (ImportError, RuntimeError, OSError):
            raise ResearchGitError(
                "local CLIP requires PyTorch, Transformers, Safetensors, Tokenizers and Pillow"
            ) from None
        try:
            root = Path(model_dir)
            _check(root.is_dir() and not root.is_symlink())

            def read(name, maximum):
                return read_bounded_regular_file(
                    root / name, maximum=maximum, label="clip_model"
                )

            config, preprocessor, vocab = (
                read(name, maximum)
                for name, maximum in (
                    ("config.json", 1024**2),
                    ("preprocessor_config.json", 1024**2),
                    ("tokenizer.json", 16 * 1024**2),
                )
            )
            self._tokenizer = tokenizers.Tokenizer.from_str(vocab.decode("utf-8"))
            self._tokenizer.no_padding()
            self._tokenizer.no_truncation()
            cfg = _local_config(json.loads(config), self._tokenizer)
            self._processor = _processor(
                json.loads(preprocessor), cfg.vision_config.image_size
            )
            weights = read("model.safetensors", 1024**3)
            self.model_hash = canonical_content_hash(
                [_digest(config), _digest(weights)]
            )
            self.preprocessing_hash = canonical_content_hash(
                [
                    _SPACE,
                    _digest(preprocessor),
                    _digest(vocab),
                    str(torch.__version__),
                    transformers.__version__,
                    tokenizers.__version__,
                    safetensors.__version__,
                    PIL.__version__,
                ]
            )
            state = load(weights)
            del weights
            # Allocate no dense model parameters prior to strict shape checks.
            with torch.device("meta"):
                model = CLIPModel(cfg)
            for name in ("text_model", "vision_model"):
                embeddings = getattr(model, name).embeddings
                ids = torch.arange(
                    embeddings.position_ids.numel(), dtype=torch.long
                ).expand(1, -1)
                stored = state.pop(name + ".embeddings.position_ids", None)
                _check(stored is None or torch.equal(stored, ids))
                embeddings.position_ids = ids
            _check(
                all(
                    t.dtype in (torch.float16, torch.float32, torch.bfloat16)
                    for t in state.values()
                )
            )
            model.load_state_dict(state, strict=True, assign=True)
            self._model = model.float().eval()
            self.dimensions = cfg.projection_dim
            self._torch = torch
        except Exception:
            raise ResearchGitError(
                "invalid local CLIP directory; use regular config.json, preprocessor_config.json, tokenizer.json and model.safetensors files"
            ) from None

    def encode_image(self, image):
        size = self._model.config.vision_config.image_size
        _check(max(image.size) * size**2 <= min(image.size) * 4096**2)
        with self._torch.inference_mode():
            pixels = self._processor(
                images=image, return_tensors="pt", input_data_format="channels_last"
            ).pixel_values
            return self._model.get_image_features(pixel_values=pixels)[0].tolist()

    def encode_text(self, text):
        cfg = self._model.config.text_config
        ids = self._tokenizer.encode(text, add_special_tokens=False).ids
        _check(len(ids) + 2 <= cfg.max_position_embeddings)
        _check(cfg.eos_token_id not in ids and cfg.bos_token_id not in ids)
        with self._torch.inference_mode():
            tokens = self._torch.tensor([[cfg.bos_token_id, *ids, cfg.eos_token_id]])
            # Pool the final token explicitly, including for legacy EOS=2 models.
            output = self._model.text_model(input_ids=tokens)
            return self._model.text_projection(output.last_hidden_state[:, -1])[
                0
            ].tolist()


def _metadata(encoder):
    try:
        model, preprocessing = encoder.model_hash, encoder.preprocessing_hash
        name, dims = encoder.vector_space, encoder.dimensions
        _check(_HASH.fullmatch(model) and _HASH.fullmatch(preprocessing))
        _check(type(dims) is int and 2 <= dims <= 4096)
        _check(isinstance(name, str) and name.strip() and len(name) <= 128)
        _check(callable(encoder.encode_text) and callable(encoder.encode_image))
        return {
            "vector_space": (
                _SPACE
                if isinstance(encoder, LocalCLIPEncoder)
                else "xscientist.custom-dual-encoder.v1"
            ),
            "dimensions": dims,
            "model_hash": model,
            "preprocessing_hash": preprocessing,
            "space_hash": canonical_content_hash([name, dims, model, preprocessing]),
        }
    except Exception:
        raise ResearchGitError("invalid video dual encoder or space metadata") from None


def _encoder(model_dir, encoder):
    if (model_dir is None) == (encoder is None):
        raise ResearchGitError(
            "provide exactly one local model directory or trusted encoder"
        )
    return LocalCLIPEncoder(model_dir) if encoder is None else encoder


def _normal(values, dimensions, *, cached=False):
    if (
        not isinstance(values, (list, tuple))
        or len(values) != dimensions
        or any(type(v) not in (int, float) or not math.isfinite(v) for v in values)
    ):
        raise ValueError
    norm = math.hypot(*values)
    if not math.isfinite(norm) or norm == 0:
        raise ValueError
    if cached:
        if abs(norm - 1) > 1e-9:
            raise ValueError
        return values
    return [x / norm for x in values]


def _encode(encoder, value, *, text=False):
    try:
        raw = encoder.encode_text(value) if text else encoder.encode_image(value)
        return _normal(raw, encoder.dimensions)
    except Exception:
        raise ResearchGitError(
            "dual encoder cannot encode the input or produced an invalid embedding"
        ) from None


def _thumbnail(image):
    """Small, aligned RGB samples and luma blocks. Never persist pixel data."""
    from PIL import Image

    with image.resize((_SIDE, _SIDE), Image.Resampling.BILINEAR) as small:
        with small.convert("L") as gray:
            blocks = tuple(
                gray.crop((x, y, x + _PATCH, y + _PATCH)).tobytes()
                for y in range(0, _SIDE, _PATCH)
                for x in range(0, _SIDE, _PATCH)
            )
        return small.tobytes(), blocks


def _structure(a, b):
    """Local SSIM with population moments and standard 8-bit stabilizers."""
    n = len(a)
    x, y = sum(a), sum(b)
    # Scale both terms by n^2 to keep moments exact before division.
    c1, c2 = (0.01 * 255 * n) ** 2, (0.03 * 255 * n) ** 2
    luminance = (2 * x * y + c1) / (x * x + y * y + c1)
    covariance = n * sum(i * j for i, j in zip(a, b)) - x * y
    variance = n * (sum(i * i for i in a) + sum(j * j for j in b)) - x * x - y * y
    return max(0.0, luminance * (2 * covariance + c2) / (variance + c2))


def _hybrid_scores(cosine, reference, candidate):
    """Reward spatial agreement when searching for an aligned near duplicate."""
    left, a = reference
    right, b = candidate
    rgb = (
        1 - math.sqrt(sum((x - y) ** 2 for x, y in zip(left, right)) / len(left)) / 255
    )
    structure = math.fsum(_structure(x, y) for x, y in zip(a, b)) / len(a)
    scores = {
        "cosine": cosine,
        "semantic": (1 + cosine) / 2,
        "rgb": rgb,
        "structure": structure,
    }
    combined = math.fsum(weight * scores[key] for key, weight in _WEIGHTS.items())
    return combined, scores


def _snapshot(
    repo, ids, artifacts, encoder, cached=None, *, thumbnails=None, previous=None
):
    metadata = _metadata(encoder)
    if previous is not None and any(previous[k] != v for k, v in metadata.items()):
        raise ResearchGitError("video encoder space or preprocessing mismatch")
    vectors = {}

    def add(digest, image):
        if (len(vectors) + 1) * metadata["dimensions"] > _MAX_COMPONENTS:
            raise ResearchGitError(
                "video embedding inventory exceeds the component limit"
            )
        if thumbnails is not None:
            thumbnails[digest] = _thumbnail(image)
        if previous is not None and digest in previous["vectors"]:
            # A refresh may miss. Pinned searches below must still fail on a miss.
            vectors[digest] = previous["vectors"][digest]
        elif cached is None:
            vectors[digest] = _encode(encoder, image)
        else:
            try:
                vectors[digest] = _normal(
                    cached[digest], metadata["dimensions"], cached=True
                )
            except (ValueError, KeyError, TypeError, OverflowError):
                raise ResearchGitError("invalid or stale video deep index") from None

    live, states = _collect(repo, ids, artifacts, on_frame=add)
    if _metadata(encoder) != metadata:
        raise ResearchGitError("video encoder space changed during indexing")
    live.update(metadata, protocol_kind=_INDEX, vectors=vectors)
    return live, states


def _read_index(path, pin):
    try:
        data = read_bounded_regular_file(path, maximum=_MAX_INDEX, label="deep_index")
        digest = _digest(data)
        if pin is not None and digest != pin:
            raise ResearchGitError("video deep index hash mismatch")
        stored = json.loads(data)
        ids = _ids(stored["asset_ids"], required=True)
        _check(
            stored["protocol_kind"] == _INDEX and isinstance(stored["vectors"], dict)
        )
    except (ValueError, KeyError, OSError, TypeError, RecursionError):
        raise ResearchGitError("invalid or unavailable video deep index") from None
    return stored, ids, data, digest


def _previous_index(path, pin, metadata):
    """Check the entire pinned v1 cache, even entries about to be dropped.

    Changes to the asset set or its evidence are expected. The trusted build
    hash binds the old vectors to PNG digests. No old locator is carried over.
    """
    old, ids, data, _ = _read_index(path, pin)
    if any(old.get(k) != v for k, v in metadata.items()):
        raise ResearchGitError("video encoder space or preprocessing mismatch")
    try:
        counts = {
            "asset_count": (len(ids), len(ids)),
            "frame_count": (len(ids), min(512 * len(ids), 2048)),
            "vector_count": (len(old["vectors"]), len(old["vectors"])),
            "text_segment_count": (0, 8192),
            "observation_count": (0, 128),
        }
        _check(
            set(old)
            == {
                "protocol_kind",
                "time_origin",
                "asset_ids",
                "assets",
                "vectors",
                *metadata,
                *counts,
            }
            and old["asset_ids"] == ids
            and old["time_origin"] == TIME_ORIGIN
            and isinstance(old["assets"], dict)
            and set(old["assets"]) == set(ids)
        )
        for key, (lower, upper) in counts.items():
            _check(type(old[key]) is int and lower <= old[key] <= upper)
        dims = metadata["dimensions"]
        _check(1 <= old["vector_count"] <= old["frame_count"])
        _check(old["vector_count"] * dims <= _MAX_COMPONENTS)
        streams = set()
        for item in old["assets"].values():
            _check(
                isinstance(item, dict)
                and set(item)
                == {
                    "source_content_hash",
                    "snapshot_hash",
                    "stream_index",
                    "duration_seconds",
                }
                and _HASH.fullmatch(item["source_content_hash"])
                and _HASH.fullmatch(item["snapshot_hash"])
                and type(item["stream_index"]) is int
                and item["stream_index"] >= 0
                and type(item["duration_seconds"]) in (int, float)
                and item["duration_seconds"] > 0
            )
            streams.add((item["source_content_hash"], item["stream_index"]))
        _check(len(streams) == len(ids))
        for key, vector in old["vectors"].items():
            _check(_HASH.fullmatch(key))
            _normal(vector, dims, cached=True)
        _check(canonical_json_bytes(old) == data)
    except (ValueError, KeyError, TypeError, OverflowError, RecursionError):
        raise ResearchGitError("invalid previous video deep index") from None
    return old


def _refresh_stats(previous, pin, live, states):
    before, after = previous["assets"], live["assets"]
    retained = before.keys() & after.keys()
    unchanged = {key for key in retained if before[key] == after[key]}
    for key in retained:
        for field in ("source_content_hash", "duration_seconds", "stream_index"):
            if before[key][field] != after[key][field]:
                raise ResearchGitError("previous video deep index source mismatch")
    old, new = previous["vectors"], live["vectors"]
    if (before == after and previous != live) or any(
        row["frame_ref"]["artifact_hash"] not in old
        for asset_id in unchanged
        for row in states[asset_id].frames
    ):
        raise ResearchGitError("inconsistent previous video deep index inventory")
    return {
        "previous_index_hash": pin,
        "added_assets": len(after.keys() - before.keys()),
        "removed_assets": len(before.keys() - after.keys()),
        "changed_assets": len(retained - unchanged),
        "unchanged_assets": len(unchanged),
        "reused_vectors": len(old.keys() & new.keys()),
        "encoded_vectors": len(new.keys() - old.keys()),
        "dropped_vectors": len(old.keys() - new.keys()),
    }


def index_video_deep(
    repo: str | Path,
    asset_ids: Sequence[str],
    *,
    out: str | Path,
    model_dir: str | Path | None = None,
    encoder: VideoEncoder | None = None,
    previous_index: str | Path | None = None,
    previous_index_hash: str | None = None,
) -> dict[str, Any]:
    """Build the complete requested asset set in a new private file.

    To refresh, provide a trusted previous build's hash and file together.
    Only embeddings for identical, reverified PNGs in the same space are reused.
    """
    ids = _ids(asset_ids, required=True)
    if (previous_index is None) != (previous_index_hash is None) or (
        previous_index_hash is not None
        and (
            not isinstance(previous_index_hash, str)
            or not _HASH.fullmatch(previous_index_hash)
        )
    ):
        raise ResearchGitError(
            "provide the previous index and its trusted SHA-256 hash together"
        )
    active = _encoder(model_dir, encoder)
    previous = (
        _previous_index(previous_index, previous_index_hash, _metadata(active))
        if previous_index is not None
        else None
    )
    repository = ResearchRepository(repo)
    with _repository_read_lock(repository.path):
        live, states = _snapshot(
            repository, ids, _VideoArtifacts(repository), active, previous=previous
        )
        report = {k: v for k, v in live.items() if k != "vectors"}
        if previous is not None:
            report["incremental"] = _refresh_stats(
                previous, previous_index_hash, live, states
            )
        data = canonical_json_bytes(live)
        if len(data) > _MAX_INDEX:
            raise ResearchGitError("video deep index exceeds 32 MiB")
        _write_new(repository, out, data)
    return {**report, "index_hash": _digest(data)}


def _load(repo, artifacts, path, pin, *, model_dir=None, encoder=None, thumbnails=None):
    stored, ids, data, digest = _read_index(path, pin)
    active = _encoder(model_dir, encoder)
    if any(stored.get(k) != v for k, v in _metadata(active).items()):
        raise ResearchGitError("video encoder space or preprocessing mismatch")
    live, states = _snapshot(
        repo,
        ids,
        artifacts,
        active,
        stored["vectors"] if pin is not None else None,
        thumbnails=thumbnails,
    )
    if canonical_json_bytes(live) != data:
        raise ResearchGitError("stale or inconsistent video deep index")
    return live, states, digest, active


def _scores(live, vector):
    return {
        k: max(-1.0, min(1.0, math.fsum(a * b for a, b in zip(vector, v, strict=True))))
        for k, v in live["vectors"].items()
    }


def _text_hash(query):
    if not isinstance(query, str) or not query.strip() or len(query) > 512:
        raise ResearchGitError("video query must contain 1-512 characters")
    try:
        return canonical_content_hash(query)
    except ValueError:
        raise ResearchGitError("invalid text in video query") from None


def _text_scores(live, active_encoder, query):
    _text_hash(query)
    encoded = _encode(active_encoder, query, text=True)
    if _metadata(active_encoder)["space_hash"] != live["space_hash"]:
        raise ResearchGitError("video encoder space changed during search")
    return _scores(live, encoded)


def search_video_deep(
    repo: str | Path,
    query: str | None = None,
    *,
    index: str | Path,
    model_dir: str | Path | None = None,
    encoder: VideoEncoder | None = None,
    index_hash: str | None = None,
    image: str | Path | None = None,
    evidence_id: str | None = None,
    timestamp_seconds: float | None = None,
    asset_ids: Sequence[str] = (),
    start_seconds: float = 0,
    end_seconds: float | None = None,
    limit: int = 4,
    budget_tokens: int = 4096,
    hybrid: bool = False,
    min_score: float | None = None,
) -> dict[str, Any]:
    """Rank samples by cosine, or aligned image similarity with hybrid=True.

    min_score is inclusive on the final score: cosine in [-1, 1] or hybrid
    similarity in [0, 1]. The hybrid mode expects spatially aligned views.
    """
    selected = _ids(asset_ids, required=False)
    if type(hybrid) is not bool or (hybrid and query is not None):
        raise ResearchGitError("hybrid search requires an image or an exact frame")
    lower = 0 if hybrid else -1
    if min_score is not None:
        if type(min_score) not in (int, float) or not lower <= min_score <= 1:
            raise ResearchGitError(f"minimum video score must be between {lower} and 1")
        min_score = float(min_score)
    if sum(v is not None for v in (query, image, evidence_id)) != 1 or (
        evidence_id is None
    ) != (timestamp_seconds is None):
        raise ResearchGitError(
            "provide exactly one text, image, or evidence ID with timestamp"
        )
    if (
        type(limit) is not int
        or not 1 <= limit <= 16
        or type(budget_tokens) is not int
        or not 1 <= budget_tokens <= 8192
    ):
        raise ResearchGitError("video deep limit must be 1-16 and budget 1-8192")
    start = _number(start_seconds, "start_seconds")
    end = None if end_seconds is None else _number(end_seconds, "end_seconds")
    mode = "text" if query is not None else "image" if image is not None else "frame"
    if mode == "text":
        query_hash = _text_hash(query)
    if mode == "frame":
        if not isinstance(evidence_id, str) or not _ID.fullmatch(evidence_id):
            raise ResearchGitError("provide an exact evidence ID")
        timestamp_seconds = _number(timestamp_seconds, "timestamp_seconds")
    repository = ResearchRepository(repo)
    with _repository_read_lock(repository.path):
        artifacts = _VideoArtifacts(repository)
        thumbnails = {} if hybrid else None
        live, states, digest, active = _load(
            repository,
            artifacts,
            index,
            index_hash,
            model_dir=model_dir,
            encoder=encoder,
            thumbnails=thumbnails,
        )
        if not set(selected) <= states.keys():
            raise ResearchGitError("requested asset is outside the video deep index")
        source = None
        reference = None
        if mode == "text":
            scores = _text_scores(live, active, query)
        elif mode == "image":

            def encode_image(img):
                return _thumbnail(img) if hybrid else None, _encode(active, img)

            query_hash, (reference, vector) = _image_query(image, encode=encode_image)
            scores = _scores(live, vector)
        else:
            source, ref = _reference(states, evidence_id, timestamp_seconds)
            query_hash = canonical_content_hash({"asset_id": source, "frame_ref": ref})
            scores = _scores(live, live["vectors"][ref["artifact_hash"]])
            if hybrid:
                reference = thumbnails[ref["artifact_hash"]]
        metadata = _metadata(active)
        if metadata["space_hash"] != live["space_hash"]:
            raise ResearchGitError("video encoder space changed during search")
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
        similarities = {}
        filtered = 0
        for asset in targets:
            seen = set()
            for row in states[asset].frames:
                frame = row["frame_ref"]
                at = frame["timestamp_seconds"]
                key = _sample_key(frame, row["region"])
                if (
                    not start <= at < end
                    or key in seen
                    or (asset == source and at == timestamp_seconds)
                ):
                    continue
                seen.add(key)
                key = frame["artifact_hash"]
                score = scores[key]
                components = {"cosine": score}
                if hybrid:
                    if key not in similarities:
                        similarities[key] = _hybrid_scores(
                            score, reference, thumbnails[key]
                        )
                    score, components = similarities[key]
                if min_score is not None and score < min_score:
                    filtered += 1
                    continue
                ranked.append(
                    {
                        **row,
                        "asset_id": asset,
                        "timestamp_seconds": at,
                        "score": score,
                        "scores": components,
                        "text_matches": [],
                        "findings": [],
                        "observation_refs": [],
                    }
                )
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
            {k: states[k] for k in targets},
            ranked,
            "",
            limit,
            budget_tokens,
            multi_asset=True,
        )
    report = {
        "protocol_kind": "xscientist.video-deep-search.v1",
        **metadata,
        "index_hash": digest,
        "mode": mode,
        "query_hash": query_hash,
        "asset_ids": targets,
        "time_origin": TIME_ORIGIN,
        "selector": {"start_seconds": start, "end_seconds": end},
        "limit": limit,
        **result,
        "coverage_kind": "sparse_frames",
        "audio_inspected": False,
        "continuous_coverage_established": False,
        "offline_replay_available": False,
        "limitations": "Cosine similarity ranks sampled frames, including weak matches. Inspect the cited frames before drawing conclusions.",
    }
    if hybrid or min_score is not None:
        report.update(
            score_kind="hybrid" if hybrid else "cosine",
            min_score=min_score,
            filtered_below_min_score=filtered,
        )
    if hybrid:
        report["hybrid"] = {
            "weights": dict(_WEIGHTS),
            "thumbnail_side": _SIDE,
            "luma_patch_side": _PATCH,
            "semantic": "(1 + cosine) / 2",
            "rgb": "1 - RGB RMSE / 255",
            "structure": "mean nonnegative block SSIM",
        }
        report["limitations"] = (
            "Hybrid scores favor aligned near duplicates. Cropping, viewpoint "
            "changes and motion can reduce pixel agreement. Inspect the original samples."
        )
    report["search_hash"] = canonical_content_hash(report)
    return report
