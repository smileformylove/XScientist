"""Motion-aware probe budget, frame identities and cache replay."""

import json
import shutil
import subprocess
from unittest.mock import patch

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash
from xscientist.research_cli import main
from xscientist.research_git import ResearchGitError
from xscientist.research_vcs import ResearchRepository
from xscientist.video_evidence import record_video_evidence, register_video_asset
from xscientist.video_motion import _pixels, _schedule


def test_static_irregular_and_separated_motion():
    times = list(range(64))
    changes = [0.0] * 63
    assert _schedule(times, changes, 8, 0, 64)[:2] == (list(range(0, 64, 8)), [])
    changes[6:8] = [1.0, 0.99]
    changes[33] = 0.75
    chosen, peaks, _ = _schedule(times, changes, 8, 0, 64)
    assert chosen == [0, 7, 16, 24, 34, 40, 48, 56]
    assert peaks == [7, 34]
    assert _schedule([0.1, 0.2], [1], 8, 0, 1)[0] == [0, 1]
    assert _schedule([0.1], [], 8, 0, 1)[0] == [0]


def test_clusters_at_either_end_do_not_displace_the_uniform_grid():
    times = list(range(128))
    for offset in range(1, 128):
        changes = [
            (
                1.0
                if i in (offset, offset + 1, offset + 10, offset + 25, offset + 50)
                else 0.0
            )
            for i in range(1, 128)
        ]
        chosen, peaks, _ = _schedule(times, changes, 16, 0, 128)
        assert len(set(chosen)) == 16 and chosen == sorted(chosen) and chosen[0] == 0
        assert all(0 < b - a <= 12 for a, b in zip(chosen, chosen[1:] + [128]))
        assert len(peaks) <= 4 and set(peaks) <= set(chosen)
        assert sum(i != j * 8 for j, i in enumerate(chosen)) <= 4


def test_invalid_probe_file(tmp_path):
    bad = tmp_path / "unexpected.pgm"
    bad.write_bytes(b"P5\n48 32\n255\n123")
    with pytest.raises(ResearchGitError, match="grayscale"):
        _pixels(bad)


@pytest.fixture
def clip(tmp_path):
    if not all(shutil.which(x) for x in ("ffmpeg", "ffprobe", "git")):
        pytest.skip("Git and FFmpeg required")
    repo = ResearchRepository.init(
        tmp_path / "study",
        question="Motion sampling",
        git_user_name="Tester",
        git_user_email="t@example.invalid",
    )
    path = tmp_path / "clip.mkv"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=64x64:r=10:d=4",
            "-vf",
            "drawbox=w=64:h=64:c=white:t=fill:enable='between(n,13,15)'",
            "-c:v",
            "ffv1",
            str(path),
        ],
        check=True,
        timeout=20,
    )
    return repo, register_video_asset(repo.path, path)["object"].object_id


def test_motion_cli_timestamps_cache_and_no_probe_artifacts(clip, capsys):
    repo, asset = clip
    options = dict(start_seconds=0, end_seconds=4, result="Short pulse", max_frames=8)
    first = record_video_evidence(repo.path, asset, motion=True, **options)
    plan = first["operation"]["motion_sampling"]
    assert plan["plan_hash"] == canonical_content_hash(
        {k: v for k, v in plan.items() if k != "plan_hash"}
    )
    assert plan["probe_count"] == 40 and 1.3 in plan["requested_seconds"]
    payload = repo.get(first["object"].object_id)["payload"]
    assert payload["protocol_kind"] == "xscientist.video-evidence.v2"
    assert payload["sampling"]["requested_seconds"] == plan["requested_seconds"]
    assert [f["timestamp_seconds"] for f in payload["frames"]] == plan[
        "requested_seconds"
    ]
    assert len(payload["frames"]) == first["operation"]["decoded_frames"] == 8
    assert not list(repo.path.rglob("*.pgm"))
    capsys.readouterr()
    assert (
        main(
            [
                "video",
                "observe",
                "--repo",
                str(repo.path),
                "--asset",
                asset,
                "--start",
                "0",
                "--end",
                "4",
                "--max-frames",
                "8",
                "--result",
                "Second observation",
                "--motion",
                "--json",
            ]
        )
        == 0
    )
    op = json.loads(capsys.readouterr().out)["operation"]
    assert op["motion_sampling"] == plan
    assert op["cache_hit"] and op["decoded_frames"] == 0 and op["reused_frames"] == 8


def test_motion_fails_closed_on_incompatible_request_and_pts_drift(clip):
    repo, asset = clip
    head = repo.status()["head"]
    opts = dict(start_seconds=0, end_seconds=4, result="test", motion=True)
    for extra in (
        {"motion": 1},
        {"max_frames": 3},
        {"requested_seconds": [0, 1, 2, 3]},
    ):
        with pytest.raises(ResearchGitError, match="motion"):
            record_video_evidence(repo.path, asset, **{**opts, **extra})
    with patch(
        "xscientist.video_motion.motion_plan",
        return_value={"requested_seconds": [0, 0.001, 1, 2]},
    ):
        with pytest.raises(ResearchGitError, match="motion probes"):
            record_video_evidence(repo.path, asset, **opts)
    assert repo.status()["head"] == head
