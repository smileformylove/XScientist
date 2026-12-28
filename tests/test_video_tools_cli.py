"""Check CLI routing without reading any user videos or calling model providers."""

import json
from unittest.mock import patch

import pytest

from xscientist.research_cli import main


@pytest.mark.parametrize("as_json", [False, True])
def test_extract_ocr_empty(as_json, capsys):
    operation = {"status": "no_text", "segment_count": 0, "evidence_id": "ev"}
    with patch(
        "xscientist.video_extractors.extract_video_ocr",
        return_value={"operation": operation},
    ) as run:
        args = [
            "video",
            "extract-ocr",
            "--asset",
            "asset",
            "--start",
            "1.5",
            "--end",
            "4",
            "--repo",
            "study",
            "--language",
            "eng+chi_sim",
            "--psm",
            "11",
            "--max-frames",
            "3",
            "--no-commit",
        ]
        assert main(args + (["--json"] if as_json else [])) == 0
    run.assert_called_once_with(
        "study",
        "asset",
        start_seconds=1.5,
        end_seconds=4,
        max_frames=3,
        language="eng+chi_sim",
        psm=11,
        commit=False,
    )
    output = json.loads(capsys.readouterr().out)
    assert (output["operation"] if as_json else output) == operation
