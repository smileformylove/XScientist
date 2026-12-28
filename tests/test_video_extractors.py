"""Offline OCR protocol checks and an optional local engine smoke test."""

from __future__ import annotations

import json
import shutil
import subprocess
from types import SimpleNamespace
from unittest import mock

import pytest

from tests.test_video_retrieval import study, video_file
from xscientist import video_extractors
from xscientist.research_git import ResearchGitError
from xscientist.research_vcs import ResearchRepository
from xscientist.video_evidence import _blob, record_video_evidence, register_video_asset
from xscientist.video_extractors import extract_video_ocr
from xscientist.video_retrieval import OCR_PRODUCER, search_video_evidence


def _engine(monkeypatch, texts):
    reads = []
    responses = iter(texts)

    def invoke(args, image=b""):
        if args == ["--version"]:
            return "tesseract 5.5.0\nmetadata"
        if args == ["--list-langs"]:
            return "List of languages:\neng\nchi_sim\n"
        assert image.startswith(b"\x89PNG\r\n\x1a\n")
        reads.append(args)
        return next(responses)

    monkeypatch.setattr(video_extractors, "_tesseract", invoke)
    return reads


def test_ocr_reuses_decoded_pts_and_binds_sparse_markers(study, monkeypatch):
    repo, asset = study
    record_video_evidence(
        repo.path,
        asset,
        start_seconds=0.1,
        end_seconds=1.1,
        max_frames=2,
        result="fixture",
    )
    reads = _engine(monkeypatch, ["\nMARKER\tpassword=example-ocr-only\n", "   "])
    with mock.patch(
        "xscientist.video_evidence._extract_frames", side_effect=AssertionError
    ):
        saved = extract_video_ocr(
            repo.path,
            asset,
            start_seconds=0.1,
            end_seconds=1.1,
            max_frames=2,
            language="chi_sim+eng",
            psm=7,
        )
    assert reads == [["stdin", "stdout", "-l", "chi_sim+eng", "--psm", "7"]] * 2
    op = saved["operation"]
    assert op["status"] == "indexed"
    assert op["sampled_seconds"] == [0.25, 0.75]
    assert op["decoded_frames"] == 0 and op["reused_frames"] == 2
    assert not op["continuous_coverage_established"]
    assert op["segment_count"] == 1
    item = repo.get(saved["object"].object_id)
    assert {
        "type": "derived_from",
        "target": op["evidence_id"],
        "role": "ocr_frames",
    } in item["relations"]
    assert item["payload"]["producer"] == {
        "name": OCR_PRODUCER,
        "version": "5.5.0 lang=chi_sim+eng psm=7 sparse-us-v1",
    }
    assert "example-ocr-only" not in json.dumps([op, item])
    raw = _blob(repo, item["payload"]["content_hash"]).read_bytes()
    assert b"example-ocr-only" in raw
    [hit] = search_video_evidence(repo.path, "marker", asset_ids=[asset])["results"]
    assert hit["text"] == "MARKER password=[REDACTED]"
    assert hit["text_kind"] == "ocr"
    assert hit["selector"]["start_seconds"] == 0.25
    assert hit["selector"]["end_seconds"] == 0.250001
    assert not search_video_evidence(repo.path, "marker", start_seconds=0.251)[
        "results"
    ]
    assert repo.fsck()["ok"]


def test_empty_ocr_keeps_frames_without_empty_index_or_checkpoint(study, monkeypatch):
    repo, asset = study
    head = repo.status()["head"]
    _engine(monkeypatch, ["  \n "])
    result = extract_video_ocr(repo.path, asset, max_frames=1, commit=False)
    assert "object" not in result
    assert result["operation"]["status"] == "no_text"
    assert result["operation"]["segment_count"] == 0
    assert [row["object_id"] for row in repo.objects(kind="source_snapshot")] == [asset]
    assert repo.status()["head"] == head
    assert repo.get(result["operation"]["evidence_id"])["kind"] == "evidence"
    _engine(monkeypatch, ["LOCAL CUE"])
    saved = extract_video_ocr(repo.path, asset, max_frames=1, commit=False)
    assert saved["checkpoint"] is None
    assert saved["operation"]["reused_frames"] == 1
    assert repo.status()["head"] == head
    assert repo.get(saved["object"].object_id)["payload"]["segment_count"] == 1


@pytest.mark.parametrize(
    "options",
    [
        {"language": "../eng"},
        {"language": "eng+--help"},
        {"language": "eng+"},
        {"language": "a+b+c+d+e"},
        {"psm": True},
        {"psm": 2},
        {"psm": 14},
        {"max_frames": 0},
        {"max_frames": 17},
    ],
)
def test_invalid_options_rejected_before_io(tmp_path, options):
    with pytest.raises(ResearchGitError):
        extract_video_ocr(tmp_path, "unused", **options)


def test_missing_engine_or_language_and_invalid_window_precede_sampling(
    study, monkeypatch
):
    repo, asset = study
    head = repo.status()["head"]
    with mock.patch.object(
        video_extractors, "shutil", SimpleNamespace(which=lambda _: None)
    ):
        with pytest.raises(ResearchGitError, match="requires tesseract"):
            extract_video_ocr(repo.path, asset)
    _engine(monkeypatch, [])
    with pytest.raises(ResearchGitError, match="language data"):
        extract_video_ocr(repo.path, asset, language="fra")
    with pytest.raises(ResearchGitError, match="interval"):
        extract_video_ocr(repo.path, asset, end_seconds=3)
    assert not repo.objects(kind="evidence")
    assert repo.status()["head"] == head


@pytest.mark.parametrize("failure", ["oversize", "invalid", "nonzero", "timeout"])
def test_tool_diagnostics_never_echo_image_output_or_paths(monkeypatch, failure):
    marker = "private-ocr-canary"

    def run(command, **kwargs):
        assert kwargs["stderr"] == subprocess.DEVNULL
        assert kwargs["input"] == b"image"
        assert kwargs["timeout"] == 15
        if failure == "timeout":
            raise subprocess.TimeoutExpired(command, 15, stderr=marker.encode())
        extra = b"x" * 65536 if failure == "oversize" else b"\xff"
        kwargs["stdout"].write(marker.encode() + extra)
        return SimpleNamespace(returncode=int(failure == "nonzero"))

    monkeypatch.setattr(
        video_extractors, "shutil", SimpleNamespace(which=lambda _: marker)
    )
    monkeypatch.setattr(
        video_extractors,
        "subprocess",
        SimpleNamespace(
            run=run,
            DEVNULL=subprocess.DEVNULL,
            TimeoutExpired=subprocess.TimeoutExpired,
        ),
    )
    with pytest.raises(ResearchGitError) as error:
        video_extractors._tesseract(["stdin", "stdout"], b"image")
    assert marker not in str(error.value)


def test_local_tesseract_smoke(tmp_path):
    if not all(
        shutil.which(tool) for tool in ("git", "ffmpeg", "ffprobe", "tesseract")
    ):
        pytest.skip("Git, FFmpeg and Tesseract are optional")
    if (
        "eng"
        not in subprocess.check_output(["tesseract", "--list-langs"], timeout=10)
        .decode()
        .splitlines()
    ):
        pytest.skip("Tesseract English data unavailable")
    if b"drawtext" not in subprocess.check_output(
        ["ffmpeg", "-hide_banner", "-filters"], timeout=10
    ):
        pytest.skip("FFmpeg drawtext unavailable")
    path = tmp_path / "ocr.mkv"
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=white:s=640x240:r=2:d=1",
            "-vf",
            "drawtext=text=MARKER:fontcolor=black:fontsize=96:x=75:y=62",
            "-c:v",
            "ffv1",
            str(path),
        ],
        check=True,
        timeout=20,
        capture_output=True,
    )
    repo = ResearchRepository.init(
        tmp_path / "study",
        question="OCR smoke",
        git_user_name="Video Test",
        git_user_email="video@example.invalid",
    )
    asset = register_video_asset(repo.path, path)["object"].object_id
    saved = extract_video_ocr(repo.path, asset, max_frames=2, commit=False)
    assert saved["operation"]["sampled_seconds"] == [0, 0.5]
    assert saved["operation"]["ocr_calls"] == 1
    assert saved["operation"]["segment_count"] == 2
    hits = search_video_evidence(repo.path, "marker", asset_ids=[asset])["results"]
    assert [row["selector"]["start_seconds"] for row in hits] == [0, 0.5]
