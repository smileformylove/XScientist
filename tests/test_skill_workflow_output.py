"""Workflow text summarizes Skill receipts without printing their contents."""

import json

from xscientist import research_cli


def test_workflow_output_shows_skill_retirement_and_preserves_json(monkeypatch, capsys):
    report = {
        "run_id": "review",
        "status": "completed",
        "reason": "Reviewed.",
        "terminal_step_ref": "rso-ffffffffffffffff",
        "skill_usage": [
            {
                "version_ref": "rso-1111111111111111",
                "outcome": "success",
                "reason_code": "reviewed_completion",
                "status": "reusable",
                "markdown": "private-template",
            },
            {
                "version_ref": "rso-2222222222222222",
                "outcome": "failure",
                "reason_code": "invalid_worker_response",
                "status": "retired",
                "health": {"case_hashes": ["private-case"]},
            },
            {
                "version_ref": "rso-3333333333333333",
                "outcome": "inconclusive",
                "reason_code": "observation_not_recorded",
                "detail": "private-detail",
            },
        ],
    }
    monkeypatch.setattr(research_cli, "_workflow_model_responder", lambda model: None)
    monkeypatch.setattr(research_cli, "run_research_workflow", lambda *a, **kw: report)
    args = [
        "workflow",
        "run",
        "review",
        "--task",
        "Check measurements.",
        "--target",
        "rso-aaaaaaaaaaaaaaaa",
        "--model",
        "offline",
        "--auto-skills",
        "measurement",
    ]
    assert research_cli.main(args) == 0
    captured = capsys.readouterr()
    assert "private-" not in captured.out + captured.err
    assert captured.out.splitlines() == [
        "review completed  Reviewed.",
        "Skill rso-1111111111111111 outcome=success reason_code=reviewed_completion status=reusable",
        "Skill rso-2222222222222222 outcome=failure reason_code=invalid_worker_response status=retired",
        "Skill rso-3333333333333333 outcome=inconclusive reason_code=observation_not_recorded",
        report["terminal_step_ref"],
    ]
    assert research_cli.main([*args, "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == report

    report.pop("skill_usage")
    assert research_cli.main(args) == 0
    assert capsys.readouterr().out.splitlines() == [
        "review completed  Reviewed.",
        report["terminal_step_ref"],
    ]
