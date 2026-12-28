"""Wire-level commitments for skill events, independent of the library reducer."""

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from ai_scientist.protocol.research_vcs import research_payload_issues
from ai_scientist.protocol.schemas import schema_validator


def _event(event="version", **fields):
    row = {
        "protocol_kind": "xscientist.skill-event.v1",
        "title": "Sample review",
        "event": event,
        "sequence": 0,
        "previous_ref": None,
        "skill_id": "review",
        "domain": "sampling",
    }
    artifact = digest("sample")
    refs = ["rso-aaaaaaaaaaaaaaaa"]
    if event == "version":
        row.update(
            version=1,
            parent_ref=None,
            producer_id="agent:worker",
            source_run_id="run-1",
            skill_type="procedure_template",
            input_hashes=[digest("input")],
            step_refs=refs,
            action_refs=["rso-bbbbbbbbbbbbbbbb"],
            skill_artifact_hash=artifact,
            artifact_hashes=[artifact],
            run_snapshot_hash=digest(refs),
        )
    row.update(fields)
    row.setdefault("content_hash", artifact if event == "version" else digest(row))
    row.setdefault("source_hash", digest(row))
    return row


def test_event_schema_and_commitments():
    validator = schema_validator("skill_event")
    validator.check_schema(validator.schema)
    for row in (
        _event(),
        _event("select", version_ref="rso-1122334455667788", reason_code="validated"),
        _event("retire", version_ref="rso-1122334455667788", reason_code="unsafe"),
        _event("rollback", version_ref="rso-1122334455667788", reason_code="manual"),
    ):
        assert research_payload_issues("source_snapshot", row) == []
        assert research_payload_issues("evidence", row)
        assert research_payload_issues("source_snapshot", {**row, "title": "changed"})


@pytest.mark.parametrize(
    "fields",
    [
        {"protocol_kind": "xscientist.skill-event.v2"},
        {"step_refs": []},
        {"action_refs": ["not-an-object"]},
        {"artifact_hashes": [digest("other")]},
        {"run_snapshot_hash": digest("other")},
        {"content_hash": digest("other")},
        {"source_hash": digest("other")},
        {"skill_id": "../agent"},
        {"reason_code": "unsafe"},
        {"prompt": "raw context"},
        {"passed": True},
        {"event": "evaluation", "evaluation": {"passed": True}},
        {
            "event": "select",
            "reason_code": "manual",
            "version_ref": "rso-1122334455667788",
        },
    ],
)
def test_unbound_or_open_ended_events_are_invalid(fields):
    assert research_payload_issues("source_snapshot", _event(**fields))
