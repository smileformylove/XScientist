"""Optional local video cue extraction with no model-provider dependency."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from ai_scientist.protocol.canonical_json import canonical_json_bytes

from .research_commands import _ensure_direct_save_is_safe
from .research_git import ResearchGitError
from .research_vcs import ResearchRepository
from .video_evidence import (
    TIME_ORIGIN,
    _VideoArtifacts,
    _asset,
    _frame_limit,
    _number,
    _video_evidence,
    record_video_evidence,
)
from .video_retrieval import OCR_PRODUCER, _point_end, register_video_text_index

_MAX_TOOL_BYTES = 64 * 1024
_LANGUAGE = re.compile(
    r"[A-Za-z][A-Za-z0-9_]{0,15}(?:\+[A-Za-z][A-Za-z0-9_]{0,15}){0,3}"
)


def _window(
    repository: ResearchRepository,
    asset_id: str,
    start_seconds: float,
    end_seconds: float | None,
    commit: bool,
) -> tuple[dict[str, Any], float, float]:
    if type(commit) is not bool:
        raise ResearchGitError("commit must be a boolean")
    _ensure_direct_save_is_safe(repository, commit=commit)
    asset = _asset(repository, asset_id)
    duration = asset["payload"]["media"]["duration_seconds"]
    start = _number(start_seconds, "start_seconds")
    end = (
        duration
        if end_seconds is None
        else _number(end_seconds, "end_seconds", positive=True)
    )
    if not start < end <= duration:
        raise ResearchGitError("extraction interval must be inside the video duration")
    return asset, start, end


def _store_markers(
    repo: str | Path,
    asset_id: str,
    segments: list[dict[str, Any]],
    *,
    kind: str,
    producer: str,
    version: str,
    commit: bool,
    evidence_id: str | None = None,
) -> dict[str, Any]:
    """Keep raw extractor text inside the private CAS and temporary import file."""
    try:
        with tempfile.TemporaryDirectory(prefix="xsci-markers-") as tmp:
            path = Path(tmp) / "markers.json"
            path.write_bytes(
                canonical_json_bytes({"time_origin": TIME_ORIGIN, "segments": segments})
            )
            return register_video_text_index(
                repo,
                asset_id,
                path,
                text_kind=kind,
                producer=producer,
                producer_version=version,
                frame_evidence_id=evidence_id,
                commit=commit,
            )
    except OSError:
        raise ResearchGitError("could not store the local video markers") from None


def _tesseract(arguments: list[str], image: bytes = b"") -> str:
    """Never put a local source path in argv or forward OCR diagnostics."""
    binary = shutil.which("tesseract")
    if binary is None:
        raise ResearchGitError(
            "local OCR requires tesseract and the requested language data"
        )
    try:
        with tempfile.TemporaryFile() as output:
            completed = subprocess.run(
                [binary, *arguments],
                input=image,
                stdout=output,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=15 if image else 10,
            )
            if completed.returncode:
                raise ResearchGitError(
                    "tesseract failed; check the local installation and language data"
                )
            output.seek(0)
            raw = output.read(_MAX_TOOL_BYTES + 1)
    except (OSError, subprocess.TimeoutExpired):
        raise ResearchGitError(
            "tesseract could not complete within its execution limit"
        ) from None
    if len(raw) > _MAX_TOOL_BYTES:
        raise ResearchGitError("tesseract exceeded the output limit")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        raise ResearchGitError("tesseract returned invalid UTF-8") from None


def extract_video_ocr(
    repo: str | Path,
    asset_id: str,
    *,
    start_seconds: float = 0,
    end_seconds: float | None = None,
    max_frames: int = 8,
    language: str = "eng",
    psm: int = 6,
    commit: bool = True,
) -> dict[str, Any]:
    """Index sparse OCR markers; retain prepared visual inputs even on a blank read."""
    _frame_limit(max_frames)
    if (
        not isinstance(language, str)
        or len(language) > 48
        or not _LANGUAGE.fullmatch(language)
    ):
        raise ResearchGitError(
            "OCR language must contain one to four local language codes"
        )
    if type(psm) is not int or not 3 <= psm <= 13:
        raise ResearchGitError("OCR psm must be an integer between 3 and 13")
    repository = ResearchRepository(repo)
    asset, start, end = _window(
        repository, asset_id, start_seconds, end_seconds, commit
    )
    asset_id = asset["object_id"]
    # Fail before preparing new frames if the engine or any requested model is missing.
    match = re.fullmatch(
        r"tesseract\s+([0-9][A-Za-z0-9.+_-]{0,31})",
        _tesseract(["--version"]).partition("\n")[0].strip(),
    )
    if not match:
        raise ResearchGitError("tesseract did not report a usable version")
    version = match.group(1)
    available = set(_tesseract(["--list-langs"]).splitlines())
    if not set(language.split("+")) <= available:
        raise ResearchGitError("the requested tesseract language data is not installed")
    sampling = record_video_evidence(
        repository.path,
        asset_id,
        start_seconds=start,
        end_seconds=end,
        max_frames=max_frames,
        result="Visual inputs sampled for local OCR. No scientific conclusion recorded.",
        commit=commit,
    )
    evidence_id = sampling["object"].object_id
    evidence = repository.get(evidence_id)
    _video_evidence(repository, evidence)
    frames = evidence["payload"]["frames"]
    artifacts = _VideoArtifacts(repository)
    arguments = ["stdin", "stdout", "-l", language, "--psm", str(psm)]
    segments = []
    recognized: dict[str, str] = {}
    for frame in frames:
        digest = frame["artifact_hash"]
        if digest not in recognized:
            output = _tesseract(arguments, artifacts.frame_bytes(digest))
            text = " ".join(output.split())
            if len(text) > 4000 or "\x00" in text:
                raise ResearchGitError(
                    "tesseract returned an invalid or oversized OCR segment"
                )
            recognized[digest] = text
        if recognized[digest]:
            timestamp = frame["timestamp_seconds"]
            segments.append(
                {
                    "start_seconds": timestamp,
                    "end_seconds": _point_end(timestamp, end),
                    "text": recognized[digest],
                }
            )
    operation = {
        "status": "indexed" if segments else "no_text",
        "asset_id": asset_id,
        "evidence_id": evidence_id,
        "segment_count": len(segments),
        "sampled_seconds": [frame["timestamp_seconds"] for frame in frames],
        "decoded_frames": sampling["operation"]["decoded_frames"],
        "reused_frames": sampling["operation"]["reused_frames"],
        "ocr_calls": len(recognized),
        "coverage_kind": "sparse_frames",
        "continuous_coverage_established": False,
        "language": language,
        "psm": psm,
        "tool_version": version,
    }
    if not segments:
        return {"operation": operation}
    saved = _store_markers(
        repository.path,
        asset_id,
        segments,
        kind="ocr",
        producer=OCR_PRODUCER,
        version=f"{version} lang={language} psm={psm} sparse-us-v1",
        evidence_id=evidence_id,
        commit=commit,
    )
    saved["operation"] = operation
    saved["related"] = [sampling["object"]]
    return saved
