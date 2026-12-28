"""Order, scope and provenance for the offline X-CLIP adapter."""

import math
import os
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from xscientist import video_native as native
from xscientist.research_git import ResearchGitError


def _frames(count):
    Image = pytest.importorskip("PIL.Image")
    return [Image.new("RGB", (5, 5), (i, 0, 0)) for i in range(count)]


@pytest.mark.parametrize("count", range(2, 17))
def test_sample_indices_preserve_order_endpoints_and_reversal(count):
    source = _frames(count)
    result = native._frames(source)
    assert len(result) == 8
    assert result[0] is source[0] and result[-1] is source[-1]
    assert result[::-1] == native._frames(source[::-1])
    assert len({id(x) for x in result}) == min(count, 8)
    indices = [x.getpixel((0, 0))[0] for x in result]
    assert indices == sorted(indices)


def test_reject_bad_inputs_including_skipped_positions():
    model = object.__new__(native.LocalVideoEncoder)
    frames = _frames(16)
    frames[1] = frames[1].convert("L")
    for clip in ([], [frames[0]], frames, frames + frames, [object()] * 2):
        with pytest.raises(ResearchGitError, match="RGB"):
            model.encode_clip(clip)


def test_joint_attention_and_pooling_failure_are_explicit():
    model = object.__new__(native.LocalVideoEncoder)
    model.dimensions = 2
    model._torch = SimpleNamespace(inference_mode=nullcontext)
    pixels = Mock(shape=(1, 8, 3, 224, 224))
    model._processor = Mock(return_value=SimpleNamespace(pixel_values=pixels))
    model._model = Mock()
    vector = Mock()
    vector.tolist.return_value = [3.0, 4.0]
    model._model.mit.return_value.pooler_output = [vector]
    frames = _frames(8)
    assert model.encode_clip(frames) == [0.6, 0.8]
    model._processor.assert_called_once_with(
        frames, return_tensors="pt", input_data_format="channels_last"
    )
    model._model.vision_model.assert_called_once_with(
        pixel_values=pixels.flatten.return_value, return_dict=True
    )
    projection = model._model.visual_projection
    projection.assert_called_once_with(
        model._model.vision_model.return_value.pooler_output
    )
    projection.return_value.unsqueeze.assert_called_once_with(0)
    model._model.mit.assert_called_once_with(
        projection.return_value.unsqueeze.return_value, return_dict=True
    )
    for invalid in ([0, 0], [1, float("nan")], [1], [True, 1]):
        vector.tolist.return_value = invalid
        with pytest.raises(ResearchGitError):
            model.encode_clip(frames)


def test_token_contract_rejects_reserved_tokens_truncation_and_bad_ids():
    model = object.__new__(native.LocalVideoEncoder)
    model.dimensions = 2
    model._torch = SimpleNamespace(inference_mode=nullcontext, tensor=Mock())
    model._model = Mock()
    model._tokenizer = Mock()
    encoded = model._tokenizer.encode.return_value
    encoded.ids = [49406, 0, 49407]
    vector = Mock()
    vector.tolist.return_value = [0, 2]
    model._model.get_text_features.return_value = [vector]
    assert model.encode_text("test") == [0, 1]
    model._torch.tensor.assert_called_once_with([encoded.ids])
    for invalid in ([], [0, 42, 2], [49406, 49407, 49407], [49406, *([1] * 76), 49407]):
        encoded.ids = invalid
        with pytest.raises(ResearchGitError, match="prompt"):
            model.encode_text("test")
    assert model._model.get_text_features.call_count == 1


def test_model_pin_verified_before_deserialization(tmp_path):
    f = tmp_path / "config.json"
    n, _ = native._FILES[f.name]
    for content in (b"{}", b"X" * n, b"X" * (n + 1)):
        f.write_bytes(content)
        with pytest.raises(ValueError):
            native._verified(tmp_path, f.name)
    with pytest.raises(ResearchGitError):
        native.LocalVideoEncoder(tmp_path)


@pytest.mark.skipif(
    not os.environ.get("XSCIENTIST_XCLIP_DIR"), reason="optional local X-CLIP snapshot"
)
def test_pinned_checkpoint_matches_the_multimodal_video_branch():
    import torch

    model = native.LocalVideoEncoder(os.environ["XSCIENTIST_XCLIP_DIR"])
    frames = _frames(8)
    text = "a red rectangle getting brighter"
    embedding = model.encode_clip(frames)
    assert math.hypot(*embedding) == pytest.approx(1)
    assert math.hypot(*model.encode_text(text)) == pytest.approx(1)
    assert embedding != model.encode_clip(frames[::-1])
    assert embedding == model.encode_clip(frames)
    with torch.inference_mode():
        pixels = model._processor(frames, return_tensors="pt").pixel_values
        tokens = torch.tensor([model._tokenizer.encode(text).ids])
        expected = model._model(pixel_values=pixels, input_ids=tokens).video_embeds[0]
        assert embedding == pytest.approx(expected.tolist(), abs=1e-6)
