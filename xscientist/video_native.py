"""Ordered clip embeddings from a pinned, offline X-CLIP checkpoint."""

from __future__ import annotations

import json
from collections.abc import Sequence
from hashlib import sha256
from pathlib import Path
from typing import Any

from ai_scientist.protocol.canonical_json import canonical_content_hash
from ai_scientist.utils.safe_files import read_bounded_regular_file

from .research_git import ResearchGitError
from .video_deep import _normal

# microsoft/xclip-base-patch32 at a2e27a78a2b5d802e894b8a1ef14f3a8ce490963.
# Check byte identity before parsing the architecture or the native tokenizer.
_FILES = {
    "config.json": (
        4718,
        "13bb919d1ef16f3b80b03cdf5c575d688dfafd21d12566849cc557b00e058ce3",
    ),
    "preprocessor_config.json": (
        309,
        "c14b2b5c8f26a754df62235ba79d1ca63cfdd9b3de76ee688e4a30ea1e5c6986",
    ),
    "tokenizer.json": (
        2224041,
        "a75dc79c6ec004a7e2d346c20e0af8d29aa2b251ea356964718aef8b8f052e80",
    ),
    "model.safetensors": (
        786414772,
        "abf286e8cdd0612761c3e42d3a55eca998382dfa67a04a0f3fdcdfa4f150cdbb",
    ),
}


def _verified(root: Path, name: str) -> bytes:
    size, pin = _FILES[name]
    data = read_bounded_regular_file(root / name, maximum=size, label="xclip")
    if len(data) != size or sha256(data).hexdigest() != pin:
        raise ValueError("wrong X-CLIP revision")
    return data


def _frames(images: Sequence[Any]) -> list[Any]:
    """Map sampled frames to eight model positions, retaining both ends."""
    from PIL import Image

    if not isinstance(images, (list, tuple)) or not 2 <= len(images) <= 16:
        raise ValueError("expected 2-16 frames")
    for image in images:
        if (
            not isinstance(image, Image.Image)
            or image.mode != "RGB"
            or min(image.size) < 1
            or max(image.size) > 4096
            or max(image.size) * 224**2 > min(image.size) * 4096**2
        ):
            raise ValueError("invalid RGB frame")
    return [images[round(i * (len(images) - 1) / 7)] for i in range(8)]


class LocalVideoEncoder:
    """CPU X-CLIP using separate text features and joint eight-frame attention."""

    vector_space = "xscientist.xclip-base-patch32.v1"
    dimensions = 512

    def __init__(self, model_dir: str | Path) -> None:
        try:
            import PIL
            import safetensors
            import tokenizers
            import torch
            import transformers
            from safetensors.torch import load
            from transformers import VideoMAEImageProcessor, XCLIPConfig, XCLIPModel
        except (ImportError, RuntimeError, OSError):
            raise ResearchGitError(
                "local X-CLIP requires the video-deep extra"
            ) from None

        try:
            root = Path(model_dir)
            if root.is_symlink() or not root.is_dir():
                raise ValueError
            config = XCLIPConfig.from_dict(json.loads(_verified(root, "config.json")))
            self._processor = VideoMAEImageProcessor.from_dict(
                json.loads(_verified(root, "preprocessor_config.json"))
            )
            self._tokenizer = tokenizers.Tokenizer.from_str(
                _verified(root, "tokenizer.json").decode("utf-8")
            )
            self._tokenizer.no_padding()
            self._tokenizer.no_truncation()
            state = load(_verified(root, "model.safetensors"))
            with torch.device("meta"):
                model = XCLIPModel(config)
            # Restore the checkpoint's position buffers. Transformers marks
            # them non-persistent, so strict parameter loading omits them.
            for name in ("text_model", "vision_model"):
                embedding = getattr(model, name).embeddings
                embedding.position_ids = state.pop(name + ".embeddings.position_ids")
            model.load_state_dict(state, strict=True, assign=True)
            self._model = model.eval()
            self._torch = torch
            self.model_hash = canonical_content_hash(
                [_FILES["config.json"][1], _FILES["model.safetensors"][1]]
            )
            self.preprocessing_hash = canonical_content_hash(
                [
                    self.vector_space,
                    "eight-nearest-inclusive-sample-indices.v1",
                    _FILES["preprocessor_config.json"][1],
                    _FILES["tokenizer.json"][1],
                    str(torch.__version__),
                    transformers.__version__,
                    tokenizers.__version__,
                    safetensors.__version__,
                    PIL.__version__,
                ]
            )
        except Exception:
            raise ResearchGitError(
                "invalid local X-CLIP directory or incompatible runtime. "
                "Use the pinned microsoft/xclip-base-patch32 Safetensors revision"
            ) from None

    def encode_clip(self, images: Sequence[Any]) -> list[float]:
        """Return one unit vector for ordered RGB observations in one window."""
        try:
            frames = _frames(images)
            with self._torch.inference_mode():
                pixels = self._processor(
                    frames, return_tensors="pt", input_data_format="channels_last"
                ).pixel_values
                if tuple(pixels.shape) != (1, 8, 3, 224, 224):
                    raise ValueError
                # Follow XCLIPModel.forward and explicitly request the MIT
                # output format. Some 4.x get_video_features implementations
                # access a named field on a default tuple.
                visual = self._model.vision_model(
                    pixel_values=pixels.flatten(0, 1), return_dict=True
                )
                projected = self._model.visual_projection(visual.pooler_output)
                vector = self._model.mit(
                    projected.unsqueeze(0), return_dict=True
                ).pooler_output
                return _normal(vector[0].tolist(), self.dimensions)
        except Exception:
            raise ResearchGitError("cannot encode clip of 2-16 RGB frames") from None

    def encode_text(self, text: str) -> list[float]:
        """Encode a standalone prompt without clip-conditioned prompt tuning."""
        try:
            if not isinstance(text, str) or not text.strip() or len(text) > 512:
                raise ValueError
            # Legacy config uses placeholders. The pinned BPE includes the
            # actual start/end IDs and X-CLIP pools at the largest token ID.
            ids = self._tokenizer.encode(text).ids
            if (
                not 3 <= len(ids) <= 77
                or ids[0] != 49406
                or ids[-1] != 49407
                or any(i >= 49406 for i in ids[1:-1])
            ):
                raise ValueError
            with self._torch.inference_mode():
                vector = self._model.get_text_features(
                    input_ids=self._torch.tensor([ids])
                )
                return _normal(vector[0].tolist(), self.dimensions)
        except Exception:
            raise ResearchGitError("invalid or unsupported X-CLIP prompt") from None
