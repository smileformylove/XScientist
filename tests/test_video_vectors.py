"""Cross-video offline search on real FFmpeg clips and independently checked pixels."""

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
from ai_scientist.utils.semantic_memory import estimate_text_tokens
from tests.test_video_inspection import provider
from tests.test_video_retrieval import study
from tests.test_video_semantic import cue, observe, sample
from tests.test_video_workflow import pixel_reader, pillow_image, video_file
from xscientist import video_vectors as vectors
from xscientist.research_cli import main
from xscientist.research_git import ResearchGitError
from xscientist.research_vcs import ResearchRepository
from xscientist.video_crops import crop_video_evidence
from xscientist.video_evidence import _blob, record_video_evidence, register_video_asset
from xscientist.video_workflow import VideoReview


@pytest.fixture
def paired(tmp_path_factory):
    if not all(shutil.which(tool) for tool in ("git", "ffmpeg", "ffprobe")):
        pytest.skip("Git and FFmpeg are required")
    root = tmp_path_factory.mktemp("layout")
    repo = ResearchRepository.init(
        root / "study",
        question="Visual comparison",
        git_user_name="Video Test",
        git_user_email="video@example.invalid",
    )
    pairs = []
    # Same average colors, opposite layout order. The matching frame in the
    # second clip is one second later and shares its actual PNG with the first.
    for left_at in (0, 1):
        clip = root / f"private-{left_at}.mkv"
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=64x64:r=1:d=2",
                "-vf",
                f"drawbox=x=0:w=32:h=64:c=white:t=fill:enable='eq(n,{left_at})',"
                f"drawbox=x=32:w=32:h=64:c=white:t=fill:enable='eq(n,{1-left_at})'",
                "-c:v",
                "ffv1",
                str(clip),
            ],
            check=True,
            capture_output=True,
            timeout=20,
        )
        asset = register_video_asset(repo.path, clip, title="private-film")[
            "object"
        ].object_id
        evidence = record_video_evidence(
            repo.path,
            asset,
            start_seconds=0,
            end_seconds=2,
            max_frames=2,
            result="private-annotation",
        )["object"].object_id
        pairs.append((asset, evidence))
    return repo, pairs


def _context(report):
    return {
        key: report[key]
        for key in ("results", "frame_refs", "observation_refs", "event_index_refs")
    }


def test_cross_video_exact_reference_local_image_and_limits(
    paired, tmp_path, pillow_image
):
    repo, ((first, a), (second, b)) = paired
    index = tmp_path / "private-collection.json"
    with pillow_image.new("RGB", (80, 80), "black") as guide:
        guide.paste("white", (0, 0, 40, 80))
        photo = tmp_path / "private-guide.jpg"
        guide.save(photo, quality=99)
    head = repo.status()["head"]
    with patch("xscientist.video_evidence._run_media_tool", side_effect=AssertionError):
        saved = vectors.index_video_vectors(repo.path, [second, first], out=index)
        assert saved["asset_count"] == saved["vector_count"] == 2
        assert saved["frame_count"] == 4 and saved["dimensions"] == 67
        data = index.read_bytes()
        if os.name == "posix":
            assert index.stat().st_mode & 0o777 == 0o600
        assert saved["index_hash"] == canonical_content_hash(json.loads(data))
        for part in ("private", "PNG", str(tmp_path)):
            assert part.encode() not in data

        opts = {"index": index, "index_hash": saved["index_hash"]}
        query = {"evidence_id": a, "timestamp_seconds": 0}
        with patch.object(vectors, "_vector", side_effect=AssertionError):
            report = vectors.search_video_vectors(repo.path, **query, **opts)
        assert report == vectors.search_video_vectors(repo.path, index=index, **query)
        assert report["mode"] == "frame" and report["asset_ids"] == [second]
        assert first not in json.dumps(report) and a not in json.dumps(report)
        matching, reversed_view = report["results"]
        assert matching["timestamp_seconds"] == 1
        assert matching["frame_ref"]["evidence_id"] == b
        assert matching["visual"]["mean_rgb"] == reversed_view["visual"]["mean_rgb"]
        assert matching["score"] == 1 and reversed_view["score"] < 0.5
        assert matching["scores"]["layout"] > reversed_view["scores"]["layout"]
        assert all(row["asset_id"] == second for row in report["results"])
        assert report["estimated_tokens"] == estimate_text_tokens(_context(report))
        assert report["search_hash"] == canonical_content_hash(
            {k: v for k, v in report.items() if k != "search_hash"}
        )
        assert not report["observation_refs"] and not report["event_index_refs"]
        assert not report["offline_replay_available"]
        assert (
            not report["audio_inspected"]
            and not report["continuous_coverage_established"]
        )
        assert (
            report["estimated_replay_tokens"] == 0 and report["replay_asset_ids"] == []
        )
        photo_hits = vectors.search_video_vectors(
            repo.path, image=photo, limit=2, **opts
        )
        assert {
            (r["asset_id"], r["timestamp_seconds"]) for r in photo_hits["results"]
        } == {(first, 0), (second, 1)}
        assert photo_hits["mode"] == "image" and "private" not in json.dumps(photo_hits)
        assert photo_hits["omitted_count"] == 2
        (other,) = vectors.search_video_vectors(
            repo.path, asset_ids=[first], **query, **opts
        )["results"]
        assert other["asset_id"] == first and other["timestamp_seconds"] == 1
        (early,) = vectors.search_video_vectors(
            repo.path, end_seconds=1, **query, **opts
        )["results"]
        assert early["timestamp_seconds"] == 0
        tiny = vectors.search_video_vectors(repo.path, budget_tokens=1, **query, **opts)
        assert tiny["skipped_for_budget"] == tiny["match_count"] == 2
        assert not any(_context(tiny).values())
        for args in (
            {"timestamp_seconds": 0.5},
            {"asset_ids": ["rso-0000000000000000"]},
            {"start_seconds": 2},
            {"end_seconds": 3},
        ):
            with pytest.raises(ResearchGitError):
                vectors.search_video_vectors(repo.path, **{**query, **args}, **opts)
        assert repo.status()["head"] == head
        assert index.read_bytes() == data


def test_cli_and_replay_of_scoped_text_matches(paired, tmp_path, capsys, pixel_reader):
    repo, ((first, a), (second, b)) = paired
    observation = observe(repo, a, pixel_reader)
    locator = cue(
        tmp_path,
        repo,
        second,
        text="Pulsar password=private-secret /mnt/private-mount/source.jpg",
        start=1,
        end=2,
    )
    index = tmp_path / "private-search.json"
    common = ["--repo", str(repo.path)]
    build = ["video", "index-vectors", "--asset", first, "--asset", second, *common]
    capsys.readouterr()
    assert main([*build, "--out", str(index), "--json"]) == 0
    saved = json.loads(capsys.readouterr().out)
    reverse = tmp_path / "another-cache"
    assert (
        main(
            [
                "video",
                "index-vectors",
                "--asset",
                second,
                "--asset",
                first,
                *common,
                "--out",
                str(reverse),
            ]
        )
        == 0
    )
    built = capsys.readouterr().out
    assert "dimensions=67" in built and saved["index_hash"] in built
    assert index.read_bytes() == reverse.read_bytes()
    assert not any(
        word in index.read_bytes()
        for word in (b"white", b"Pulsar", b"private", b"/Users")
    )
    query = f"Pulsar white private-query {tmp_path / 'private-source.jpg'}"
    search = [
        "video",
        "search-vectors",
        "--index",
        str(index),
        "--index-hash",
        saved["index_hash"],
        *common,
    ]
    assert main([*search, query, "--json"]) == 0
    printed = capsys.readouterr().out
    report = json.loads(printed)
    assert report == vectors.search_video_vectors(repo.path, query, index=index)
    assert report["mode"] == "text" and report["observation_refs"] == [observation]
    assert report["offline_replay_available"]
    assert report["replay_asset_ids"] == sorted([first, second])
    assert report["event_index_refs"] == [locator] and report["match_count"] == 2
    hits = {r["asset_id"]: r for r in report["results"]}
    assert hits[first]["findings"][0]["frame_refs"] == [hits[first]["frame_ref"]]
    assert hits[first]["frame_ref"]["evidence_id"] == a
    assert (
        hits[first]["observation_refs"] == [observation]
        and not hits[first]["text_matches"]
    )
    assert (
        hits[second]["frame_ref"]["evidence_id"] == b
        and not hits[second]["observation_refs"]
    )
    assert hits[second]["text_matches"][0]["index_ref"] == locator
    assert report["estimated_replay_tokens"] == estimate_text_tokens(
        VideoReview(
            repo,
            report["replay_asset_ids"],
            client=None,
            model=None,
            task=query,
            observation_refs=[observation],
            index_refs=[locator],
            max_calls=1,
            max_frames=1,
            max_decodes=0,
        ).view(report["replay_asset_ids"])
    )
    assert main([*search, query, "--asset", second, "--json"]) == 0
    scoped = capsys.readouterr().out
    assert json.loads(scoped)["asset_ids"] == [second]
    assert json.loads(scoped)["replay_asset_ids"] == [second]
    assert all(value not in scoped for value in (first, a, observation))
    only_cue = vectors.search_video_vectors(repo.path, "Pulsar", index=index)
    assert only_cue["replay_asset_ids"] == [second] and only_cue["asset_ids"] == sorted(
        [first, second]
    )
    assert main([*search, "--evidence", a, "--timestamp", "0", "--limit", "1"]) == 0
    plain = capsys.readouterr().out
    assert (
        second in plain
        and b in plain
        and "1.000s" in plain
        and "visual_similarity=1.000" in plain
    )
    for value in ("private", "/Users", str(tmp_path), '"vectors":'):
        assert value not in built + printed + plain + scoped + json.dumps(saved)


def test_tampered_bytes_stale_inventory_and_hidden_pixels(
    study, tmp_path, pillow_image
):
    repo, asset = study
    evidence = sample(repo, asset)
    path = tmp_path / "vectors"
    saved = vectors.index_video_vectors(repo.path, [asset], out=path)
    pin = saved["index_hash"]
    raw = path.read_bytes()
    with pytest.raises(ResearchGitError, match="writable"):
        vectors.index_video_vectors(repo.path, [asset], out=path)
    assert path.read_bytes() == raw
    forged = json.loads(raw)
    vector = next(iter(forged["vectors"].values()))
    vector[14] = 255 - vector[14]
    path.write_bytes(canonical_json_bytes(forged))
    for anchor in (pin, None):
        with pytest.raises(ResearchGitError, match="index"):
            vectors.search_video_vectors(
                repo.path, "white", index=path, index_hash=anchor
            )
    path.write_bytes(raw)
    for digest in (
        repo.get(asset)["payload"]["content_hash"],
        repo.get(evidence)["payload"]["frames"][0]["artifact_hash"],
    ):
        blob = _blob(repo, digest)
        original = blob.read_bytes()
        blob.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
        with pytest.raises(ResearchGitError, match="CAS"):
            vectors.search_video_vectors(repo.path, "white", index=path, index_hash=pin)
        blob.write_bytes(original)

    crop = crop_video_evidence(
        repo.path, evidence, roi={"x": 0, "y": 0, "width": 0.5, "height": 1}
    )["object"].object_id
    with pytest.raises(ResearchGitError, match="stale"):
        vectors.search_video_vectors(repo.path, "white", index=path, index_hash=pin)
    fresh = tmp_path / "fresh"
    vectors.index_video_vectors(repo.path, [asset], out=fresh)
    target = tmp_path / "private-guide.png"
    with pillow_image.new("RGB", (4, 4), "white") as white:
        white.save(target)
    hits = vectors.search_video_vectors(repo.path, image=target, index=fresh, limit=2)[
        "results"
    ]
    assert {row["frame_ref"]["evidence_id"] for row in hits} == {crop, evidence}
    assert sum(row["region"] is not None for row in hits) == 1
    assert all(row["timestamp_seconds"] == 1.35 for row in hits)
    cue(tmp_path, repo, asset)
    with pytest.raises(ResearchGitError, match="stale"):
        vectors.search_video_vectors(repo.path, "white", index=fresh)


def test_image_bounds_and_argument_validation(tmp_path, pillow_image):
    image = tmp_path / "private-guide.png"
    index = tmp_path / "private-index"
    index.write_bytes(b"private-metadata")
    linked = tmp_path / "private-link"
    linked.symlink_to(image)
    for size, mode in (((4097, 1), "RGB"), ((3, 3), "RGBA")):
        with pillow_image.new(mode, size) as invalid:
            invalid.save(image)
        for path in (image, linked, index):
            with pytest.raises(ResearchGitError, match="opaque") as caught:
                vectors.search_video_vectors(tmp_path, image=path, index=index)
            assert "private" not in str(caught.value)
    for kwargs in (
        {},
        {"query": "   "},
        {"query": "x", "image": image},
        {"query": "x", "limit": True},
        {"query": "x", "budget_tokens": 0},
        {"query": "x", "asset_ids": "not-an-array"},
        {"evidence_id": "rso-0000000000000000"},
        {"timestamp_seconds": 0},
        {"query": "x", "timestamp_seconds": 1},
    ):
        with pytest.raises(ResearchGitError):
            vectors.search_video_vectors(tmp_path, index=index, **kwargs)
    for ids in ([], ["rso-0000000000000000"] * 2, [f"rso-{i:016x}" for i in range(17)]):
        with pytest.raises(ResearchGitError, match="asset IDs"):
            vectors.index_video_vectors(tmp_path, ids, out=index)


def test_replay_capacity_limits_are_separate_from_tokens(study, tmp_path):
    repo, asset = study
    times = [0, 0.5, 1, 1.5, 2]
    record_video_evidence(
        repo.path,
        asset,
        start_seconds=0,
        end_seconds=3,
        result="five samples",
        requested_seconds=times,
        max_frames=5,
    )
    indexes = []
    for at in times:
        for kind in ("caption", "transcript"):
            indexes.append(
                cue(
                    tmp_path,
                    repo,
                    asset,
                    kind=kind,
                    text="pulsar",
                    start=at,
                    end=at + 0.1,
                )
            )
    path = tmp_path / "vectors"
    vectors.index_video_vectors(repo.path, [asset], out=path)
    report = vectors.search_video_vectors(
        repo.path, "pulsar", index=path, limit=16, budget_tokens=8192
    )
    assert report["event_index_refs"] == sorted(indexes[:8])
    assert not report["offline_replay_available"]
    assert report["skipped_for_budget"] == 0
    assert report["skipped_for_replay_limit"] == report["omitted_count"] == 1
    assert report["estimated_replay_tokens"] == estimate_text_tokens(
        VideoReview(
            repo,
            report["replay_asset_ids"],
            client=None,
            model=None,
            task="pulsar",
            observation_refs=[],
            index_refs=report["event_index_refs"],
            max_calls=1,
            max_frames=1,
            max_decodes=0,
        ).view(report["replay_asset_ids"])
    )
