"""Validate provider-bound text without rewriting original video source records."""

from __future__ import annotations

import json

from ai_scientist.protocol.canonical_json import (
    canonical_content_hash,
    canonical_json_bytes,
)
from ai_scientist.utils.privacy import REDACTED_EMAIL, REDACTED_PRIVATE
from tests.test_video_inspection import provider
from tests.test_video_retrieval import import_text, study, video_file
from xscientist.video_evidence import TIME_ORIGIN, _blob, record_video_evidence
from xscientist.video_planning import run_video_inspection


def test_provider_sees_redacted_annotations_and_timed_cues_before_truncation(
    study, provider, tmp_path, monkeypatch
):
    repo, asset = study
    # The address spans both the search (192 tokens) and model (128 tokens)
    # boundaries. Truncating it first would expose its unrecognizable prefix.
    hostname = "private-annotation-example-machine"
    original = {
        "observation": "marker " + "field " * 80 + hostname,
        "ocr": "marker password=example-private-ocr",
        "transcript": "marker "
        + "field " * 80
        + "private-caption-"
        + "x" * 300
        + "@example.invalid",
    }
    evidence = record_video_evidence(
        repo.path,
        asset,
        start_seconds=0,
        end_seconds=2,
        max_frames=2,
        result=original["observation"],
    )["object"].object_id
    source_data = {}
    for kind in ("ocr", "transcript"):
        body = {
            "time_origin": TIME_ORIGIN,
            "segments": [
                {"start_seconds": 0, "end_seconds": 2, "text": original[kind]}
            ],
        }
        index = import_text(tmp_path, repo, asset, body=body, kind=kind)[
            "object"
        ].object_id
        source_data[index] = body

    # The repository rejects known private literals at write time. A hostname
    # can become private only on a subsequent reader's machine.
    monkeypatch.setattr("socket.gethostname", lambda: hostname)
    create = provider.chat.completions.create
    create.return_value.choices[0].message.content = json.dumps(
        {"findings": [], "gaps": ["More frames needed."]}
    )
    saved = run_video_inspection(
        repo.path,
        asset,
        "marker",
        client=provider,
        model="openai_compat/glm-5.3",
        max_frames=2,
        max_decodes=0,
        structured=True,
    )
    create.assert_called_once()
    messages = create.call_args.kwargs["messages"]
    parts = messages[-1]["content"]
    cues = json.loads(parts[0]["text"].splitlines()[-1])
    pack = json.loads(parts[1]["text"])
    [item] = pack["items"]
    assert item["evidence_id"] == evidence
    assert "marker" in item["observation"] and REDACTED_PRIVATE in item["observation"]
    texts = {row["text_kind"]: row["text"] for row in cues["items"]}
    assert texts["observation"] == item["observation"]
    assert texts["ocr"] == "marker password=[REDACTED]"
    assert REDACTED_EMAIL in texts["transcript"]
    for private in ("private-annotation", "example-private-ocr", "private-caption"):
        assert private not in json.dumps(messages)
        assert private not in json.dumps(saved["plan"])

    # Commitments to source content and to the actual sent view have separate roles.
    for hit in saved["plan"]["retrieval_cues"]:
        assert hit["text_hash"] == canonical_content_hash(original[hit["text_kind"]])
    assert repo.get(evidence)["payload"]["result"] == original["observation"]
    for index, body in source_data.items():
        digest = repo.get(index)["payload"]["content_hash"]
        assert digest == canonical_content_hash(body)
        assert _blob(repo, digest).read_bytes() == canonical_json_bytes(body)
    assert saved["inspection"]["pack_hash"] == pack.pop("pack_hash")
    assert saved["inspection"]["pack_hash"] == canonical_content_hash(pack)
    assert saved["inspection"]["query_hash"] == canonical_content_hash(parts[0]["text"])
