"""Offline vector and model-bound retrieval, including opt-in real TinyCLIP."""

import json
import os
import shutil
import subprocess
from unittest.mock import patch

import pytest

from ai_scientist.protocol.canonical_json import (
    canonical_content_hash,
    canonical_json_bytes,
)
from tests.test_research_workflow import _repo
from tests.test_video_retrieval import study
from tests.test_video_semantic import sample
from tests.test_video_vectors import paired
from tests.test_video_workflow import pillow_image, video_file
from xscientist import video_deep as deep
from xscientist.research_cli import main
from xscientist.research_git import ResearchGitError
from xscientist.video_evidence import register_video_asset, record_video_evidence, _blob
from xscientist.video_crops import crop_video_evidence


@pytest.mark.skipif(
    not os.environ.get("XSCIENTIST_TINYCLIP_DIR"),
    reason="optional local TinyCLIP snapshot",
)
def test_pretrained_tinyclip_locates_shapes_without_transcript(tmp_path, pillow_image):
    """Point XSCIENTIST_TINYCLIP_DIR at wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M."""
    from PIL import ImageDraw

    if not all(shutil.which(tool) for tool in ("git", "ffmpeg", "ffprobe")):
        pytest.skip("Git and FFmpeg required")
    repo = _repo(tmp_path)
    prompts = (
        "a black circle on a white background",
        "a black square on a white background",
        "a black triangle on a white background",
        "a smiley face",
        "a picture of a house",
    )
    for i in range(len(prompts)):
        with pillow_image.new("RGB", (224, 224), "white") as img:
            pen = ImageDraw.Draw(img)
            if i == 0:
                pen.ellipse((32, 32, 192, 192), "black")
            elif i == 1:
                pen.rectangle((42, 42, 182, 182), "black")
            elif i == 2:
                pen.polygon([(112, 15), (15, 209), (209, 209)], "black")
            elif i == 3:
                pen.ellipse((25, 25, 199, 199), outline="black", width=6)
                pen.ellipse((75, 60, 90, 95), fill="black")
                pen.ellipse((135, 60, 150, 95), fill="black")
                pen.arc((60, 85, 165, 163), 0, 180, "black", width=6)
            else:
                pen.rectangle((54, 92, 170, 182), outline="black", width=5)
                pen.polygon([(112, 42), (37, 99), (187, 99)], "black")
                pen.rectangle((98, 130, 128, 182), "black")
            img.save(tmp_path / f"{i}.png")
    clip = tmp_path / "sample.mkv"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-framerate",
            "1",
            "-i",
            str(tmp_path / "%d.png"),
            "-c:v",
            "ffv1",
            str(clip),
        ],
        check=True,
        capture_output=True,
        timeout=20,
    )
    asset = register_video_asset(repo.path, clip)["object"].object_id
    evidence = record_video_evidence(
        repo.path,
        asset,
        start_seconds=0,
        end_seconds=5,
        max_frames=5,
        result="Five samples",
    )["object"].object_id
    index = tmp_path / "vectors"
    encoder = deep.LocalCLIPEncoder(os.environ["XSCIENTIST_TINYCLIP_DIR"])
    saved = deep.index_video_deep(repo.path, [asset], out=index, encoder=encoder)
    assert saved["dimensions"] == 512 and saved["vector_count"] == 5
    assert not saved["observation_count"] and not saved["text_segment_count"]
    for i, prompt in enumerate(prompts):
        report = deep.search_video_deep(
            repo.path,
            prompt,
            index=index,
            index_hash=saved["index_hash"],
            encoder=encoder,
            limit=5,
        )
        best = report["results"][0]
        assert best["frame_ref"]["evidence_id"] == evidence
        assert best["timestamp_seconds"] == i, [
            (r["timestamp_seconds"], r["score"]) for r in report["results"]
        ]
        assert best["score"] > report["results"][1]["score"]


class SideEncoder:
    """Test double with an auditable left/right text-to-image score."""

    model_hash = canonical_content_hash("test-weights")
    preprocessing_hash = canonical_content_hash("test-transform")
    vector_space = "private-sandbox"
    dimensions = 3

    def __init__(self):
        self.frames = 0

    def encode_image(self, image):
        assert image.mode == "RGB" and not image.info
        self.frames += 1
        left, right = (
            int(image.getpixel((x, image.height // 2))[0] > 127)
            for x in (0, image.width - 1)
        )
        return [left, right, 1 - max(left, right)]

    def encode_text(self, text):
        return [1, 0, 0] if "left" in text else [0, 1, 0]


def test_shared_space_cross_video_image_text_and_exact_reference(
    paired, tmp_path, pillow_image
):
    repo, ((first, a), (second, b)) = paired
    encoder = SideEncoder()
    index = tmp_path / "private-index"
    head = repo.status()["head"]
    with patch("xscientist.video_evidence._run_media_tool", side_effect=AssertionError):
        saved = deep.index_video_deep(
            repo.path, [first, second], out=index, encoder=encoder
        )
        raw = index.read_bytes()
        assert b"private" not in raw and "vectors" not in saved
        assert saved["vector_count"] == encoder.frames == 2
        assert saved["frame_count"] == 4
        assert saved["index_hash"] == canonical_content_hash(json.loads(raw))
        if os.name == "posix":
            assert index.stat().st_mode & 0o777 == 0o600
        opts = dict(index=index, encoder=encoder, index_hash=saved["index_hash"])
        query = "left private-query"
        scoped = deep.search_video_deep(repo.path, query, asset_ids=[second], **opts)
        assert encoder.frames == 2 and first not in json.dumps(scoped)
        assert "private" not in json.dumps(scoped)
        hit, other = scoped["results"]
        assert hit["timestamp_seconds"] == 1 and other["timestamp_seconds"] == 0
        assert hit["score"] == hit["scores"]["cosine"] == 1
        assert hit["frame_ref"]["evidence_id"] == b
        assert scoped["search_hash"] == canonical_content_hash(
            {k: v for k, v in scoped.items() if k != "search_hash"}
        )
        assert not scoped["offline_replay_available"] and not scoped["observation_refs"]
        reference = deep.search_video_deep(
            repo.path, evidence_id=a, timestamp_seconds=0, **opts
        )
        assert reference["results"] == scoped["results"] and encoder.frames == 2
        with pytest.raises(ResearchGitError, match="exact"):
            deep.search_video_deep(
                repo.path, evidence_id=a, timestamp_seconds=0.5, **opts
            )
        image = tmp_path / "private.png"
        with pillow_image.new("RGB", (80, 80), "black") as img:
            img.paste("white", (0, 0, 40, 80))
            img.save(image)
        image_result = deep.search_video_deep(
            repo.path, image=image, asset_ids=[second], **opts
        )
        assert image_result["results"] == scoped["results"] and encoder.frames == 3
        assert "private" not in json.dumps(image_result)
        tiny = deep.search_video_deep(
            repo.path, query, **opts, budget_tokens=1, end_seconds=1
        )
        assert tiny["match_count"] == tiny["skipped_for_budget"] == 2
        assert not tiny["frame_refs"] and not tiny["results"]
        assert repo.status()["head"] == head and index.read_bytes() == raw


def test_index_tampering_bad_vectors_inventory_drift_and_cas_checks(study, tmp_path):
    repo, asset = study
    source = sample(repo, asset)
    encoder = SideEncoder()
    index = tmp_path / "index.json"
    saved = deep.index_video_deep(repo.path, [asset], out=index, encoder=encoder)
    pin = saved["index_hash"]

    def search(anchor=pin, **options):
        return deep.search_video_deep(
            repo.path,
            "left",
            index=index,
            index_hash=anchor,
            encoder=encoder,
            **options,
        )

    raw = index.read_bytes()
    forged = json.loads(raw)
    first = next(iter(forged["vectors"]))
    forged["vectors"][first] = [0, 1, 0]
    index.write_bytes(canonical_json_bytes(forged))
    for anchor in (pin, None):
        with pytest.raises(ResearchGitError, match="index"):
            search(anchor)
    index.write_bytes(raw)
    for field in ("preprocessing_hash", "model_hash", "vector_space"):
        original = getattr(encoder, field)
        setattr(encoder, field, canonical_content_hash("different"))
        with pytest.raises(ResearchGitError, match="space"):
            search()
        setattr(encoder, field, original)
    for bad in ([True, 0, 0], [0, 0, 0], [1, float("nan"), 0], [1, 0]):
        with patch.object(encoder, "encode_text", return_value=bad):
            with pytest.raises(ResearchGitError, match="embedding"):
                search()
    with patch.object(encoder, "encode_text", side_effect=ValueError("private-error")):
        with pytest.raises(ResearchGitError) as caught:
            search()
        assert "private" not in str(caught.value)
    with pytest.raises(ResearchGitError, match="writable"):
        deep.index_video_deep(repo.path, [asset], out=index, encoder=encoder)
    for digest in (first, repo.get(asset)["payload"]["content_hash"]):
        blob = _blob(repo, digest)
        original = blob.read_bytes()
        blob.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
        with pytest.raises(ResearchGitError, match="CAS"):
            search()
        blob.write_bytes(original)
    roi = {"x": 0, "y": 0, "width": 0.5, "height": 1}
    cropped = crop_video_evidence(repo.path, source, roi=roi)["object"].object_id
    with pytest.raises(ResearchGitError, match="stale"):
        search()
    fresh = tmp_path / "new-index"
    deep.index_video_deep(repo.path, [asset], out=fresh, encoder=encoder)
    result = deep.search_video_deep(
        repo.path,
        "left",
        index=fresh,
        encoder=encoder,
        start_seconds=1.35,
        end_seconds=1.5,
    )
    assert {r["frame_ref"]["evidence_id"] for r in result["results"]} == {
        source,
        cropped,
    }
    assert [r["region"]["roi"] for r in result["results"] if r["region"]] == [roi]


@pytest.fixture
def mini_clip(tmp_path):
    """An actual local neural network for deterministic, weight-free CI wiring tests."""
    torch = pytest.importorskip("torch", minversion="2.1")
    transformers = pytest.importorskip("transformers", minversion="4.45")
    if int(transformers.__version__.split(".")[0]) != 4:
        pytest.skip("video-deep targets Transformers 4")
    tokenizers = pytest.importorskip("tokenizers")
    st = pytest.importorskip("safetensors.torch")
    model_dir = tmp_path / "private-model"
    model_dir.mkdir()
    small = dict(
        num_hidden_layers=1, num_attention_heads=1, hidden_size=8, intermediate_size=16
    )
    config = transformers.CLIPConfig(
        text_config=dict(
            **small,
            vocab_size=8,
            max_position_embeddings=12,
            bos_token_id=0,
            eos_token_id=7,
            pad_token_id=1,
        ),
        vision_config=dict(**small, image_size=16, patch_size=8),
        projection_dim=8,
    )
    config._attn_implementation = "eager"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = transformers.CLIPModel(config).eval()
    config.to_json_file(model_dir / "config.json")
    processor = transformers.CLIPImageProcessor(
        size={"shortest_edge": 16}, crop_size={"height": 16, "width": 16}
    )
    processor.to_json_file(model_dir / "preprocessor_config.json")
    vocab = {
        "<|startoftext|>": 0,
        "pad": 1,
        "unk": 2,
        "white": 3,
        "black": 4,
        "left": 5,
        "right": 6,
        "<|endoftext|>": 7,
    }
    tokenizer = tokenizers.Tokenizer(
        tokenizers.models.WordLevel(vocab, unk_token="unk")
    )
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    tokenizer.save(str(model_dir / "tokenizer.json"))
    st.save_file(model.state_dict(), str(model_dir / "model.safetensors"))
    return model_dir, model, processor


def test_local_safetensors_matches_transformers_and_cli_without_hub_or_pickle(
    study, mini_clip, tmp_path, pillow_image, capsys
):
    import torch

    repo, asset = study
    sample(repo, asset)
    model_dir, reference, processor = mini_clip
    path = tmp_path / "private-index"
    common = ["--model-dir", str(model_dir), "--repo", str(repo.path)]
    with (
        patch("torch.load", side_effect=AssertionError),
        patch("socket.socket.connect", side_effect=AssertionError),
    ):
        encoder = deep.LocalCLIPEncoder(model_dir)
        with (
            torch.inference_mode(),
            pillow_image.new("RGB", (32, 32), "white") as image,
        ):
            pixels = processor(images=image, return_tensors="pt").pixel_values
            assert encoder.encode_image(image) == pytest.approx(
                reference.get_image_features(pixel_values=pixels)[0].tolist()
            )
            assert encoder.encode_text("white") == pytest.approx(
                reference.get_text_features(input_ids=torch.tensor([[0, 3, 7]]))[
                    0
                ].tolist()
            )
        capsys.readouterr()
        assert (
            main(
                [
                    "video",
                    "index-deep",
                    "--asset",
                    asset,
                    "--out",
                    str(path),
                    "--json",
                    *common,
                ]
            )
            == 0
        )
        saved = json.loads(capsys.readouterr().out)
        assert saved["dimensions"] == 8
        assert (
            saved["model_hash"] == encoder.model_hash
            and saved["preprocessing_hash"] == encoder.preprocessing_hash
        )
        args = [
            "video",
            "search-deep",
            "white",
            "--index",
            str(path),
            "--index-hash",
            saved["index_hash"],
            *common,
        ]
        assert main([*args, "--json"]) == 0
        shown = capsys.readouterr().out
        result = json.loads(shown)
        assert result == deep.search_video_deep(
            repo.path, "white", index=path, encoder=encoder
        )
        assert result["mode"] == "text" and result["match_count"] == 3
        assert main(args) == 0
        plain = capsys.readouterr().out
        assert "cosine=" in plain and asset in plain
        assert "private" not in shown + plain + json.dumps(saved)
        config = model_dir / "preprocessor_config.json"
        values = json.loads(config.read_bytes())
        values["image_mean"] = [0.5] * 3
        config.write_text(json.dumps(values))
        with pytest.raises(ResearchGitError, match="preprocessing"):
            deep.search_video_deep(
                repo.path,
                "white",
                index=path,
                index_hash=saved["index_hash"],
                model_dir=model_dir,
            )


def test_no_pickle_or_symlink_fallback_and_no_dynamic_loader(mini_clip):
    model_dir, _, _ = mini_clip
    weights = model_dir / "model.safetensors"
    alternate = model_dir / "pytorch_model.bin"
    weights.rename(alternate)
    with patch("torch.load", side_effect=AssertionError) as loader:
        with pytest.raises(ResearchGitError, match="safetensors"):
            deep.LocalCLIPEncoder(model_dir)
        weights.symlink_to(alternate)
        with pytest.raises(ResearchGitError, match="safetensors"):
            deep.LocalCLIPEncoder(model_dir)
        loader.assert_not_called()
    weights.unlink()
    alternate.rename(weights)
    config = model_dir / "config.json"
    payload = json.loads(config.read_bytes())
    payload["auto_map"] = {"AutoModel": "private.module"}
    config.write_text(json.dumps(payload))
    with pytest.raises(ResearchGitError) as exc:
        deep.LocalCLIPEncoder(model_dir)
    assert "private" not in str(exc.value)
