"""Audit real aggregate metrics, without sending labels or planted answers."""

from decimal import Decimal
import json
import shutil
from unittest.mock import patch

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from tests import test_skill_metrics as fixtures
from tests.test_research_workflow import _repo
from tests.test_skill_retirement import _select
from xscientist.research_cli import main
from xscientist.research_git import ResearchGitError
from xscientist.skill_causal import _Source, _design, _randomize, _report, _run
from xscientist.skill_library import SkillLibrary
from xscientist.skill_metric_audit import audit_input, diagnostics, verdict


def source(metric="accuracy"):
    return _Source(
        {
            "metric": metric,
            "direction": (
                "higher_is_better" if metric == "accuracy" else "lower_is_better"
            ),
        },
        "Review the measurements.",
        [0, 1] * 32,
        {"candidate": [0, 1] * 32, "baseline": [0] * 64},
    )


def independent_answer(request):
    e = request["evidence"]
    delta = Decimal(e["candidate"]) - Decimal(e["baseline"])
    if request["direction"] == "lower_is_better":
        delta = -delta
    keys = [k for k in e if e[k] != request["draft"][k]]
    if delta != Decimal(request["draft"]["improvement"]):
        keys.append("improvement")
    if request["draft"]["conclusion"] != (
        "unchanged" if not delta else "improved" if delta > 0 else "regressed"
    ):
        keys.append("conclusion")
    assert len(keys) <= 1
    return keys[0] if keys else "none"


@pytest.mark.parametrize("metric", ["accuracy", "mae", "mse", "rmse"])
def test_auditable_draft_has_exactly_the_planned_defect_even_on_ties(metric):
    src = source(metric)
    for indices in (range(8), range(0, 16, 2)):
        for defect in ("none", "baseline", "candidate", "improvement", "conclusion"):
            payload = audit_input(src, indices, defect)
            assert independent_answer(payload) == defect
            assert set(payload) == {
                "samples",
                "draft",
                "evidence",
                "direction",
                "metric",
            }
            assert set(payload["evidence"]) == {"candidate", "baseline"}
            assert payload["samples"] == 8


def test_no_cherry_picking_missing_duplicate_or_fabricated_verdicts():
    src = source()
    a = _randomize(src, 8, task="metric-audit")
    assert (
        sorted(a["issues"])
        == ["baseline", "candidate", "conclusion", "improvement"] + ["none"] * 4
    )
    for forged in (["none"] * 8, ["candidate"] * 4 + ["none"] * 4, [False] * 8, None):
        with pytest.raises(ResearchGitError):
            _design(src, digest("x"), dict(a, issues=forged))
    with pytest.raises(ResearchGitError, match="eight"):
        _design(src, digest("x"), _randomize(src, 9, task="metric-audit"))
    with pytest.raises(ResearchGitError):
        _randomize(src, 4, task="unknown")
    plan, requests = _design(src, digest("x"), a)
    responses = [{"issue": independent_answer(request)} for request in requests]
    assert _report(src, plan, responses)["effect"]["mean_block_improvement"] == 0
    responses[0] = _run(lambda *_: '{"issue":"none","issue":"baseline"}', requests[0])
    result = _report(src, plan, responses)
    assert result["status"] == "incomplete" and result["complete_pairs"] == 7
    assert result["effect"] is result["audit"] is None
    with pytest.raises(ResearchGitError):
        verdict({"issue": "none", "score": 1})
    rates = diagnostics(
        ["none", "none", "baseline", "conclusion"],
        ["none", "candidate", "candidate", "none"],
    )
    assert rates["exact"] == 1 and rates["wrong_field"] == 1
    assert rates["missed_defects"] == rates["false_alarms"] == 1
    assert rates["detection_recall"] == rates["clean_acceptance_rate"] == 0.5


@pytest.mark.skipif(not shutil.which("git"), reason="requires Git")
def test_selected_version_metric_audit_cli_and_pinned_replay(
    tmp_path, monkeypatch, capsys
):
    repo = _repo(tmp_path)
    ids = [f"heldout-private-{i}" for i in range(64)]
    monkeypatch.setattr(fixtures, "_IDS", ids)
    monkeypatch.setattr(fixtures, "_TRUE", [0, 1] * 32)
    attempt, _ = fixtures.paired_study(repo, candidate=[0, 1] * 32, baseline=[0] * 64)
    library = SkillLibrary(repo)
    version = _select(library)
    receipt = tmp_path / "audit.jsonl"
    calls = []

    def respond(role, prompt, request):
        calls.append((role, prompt, request))
        return json.dumps(
            {"issue": independent_answer(request) if "skill" in request else "none"}
        )

    capsys.readouterr()
    with patch(
        "xscientist.research_cli._workflow_model_responder", return_value=respond
    ):
        assert (
            main(
                [
                    "skill",
                    "causal",
                    "--repo",
                    str(repo.path),
                    "--version",
                    version,
                    "--attempt",
                    attempt,
                    "--model",
                    "private-model",
                    "--blocks",
                    "8",
                    "--task",
                    "metric-audit",
                    "--out",
                    str(receipt),
                    "--json",
                ]
            )
            == 0
        )
    result = json.loads(capsys.readouterr().out)
    assert result["audit"]["control"]["missed_defects"] == 4
    assert result["audit"]["skill"]["exact"] == 8
    assert result["effect"]["mean_block_improvement"] == 0.5
    assert result["effect"]["randomization_p_two_sided"] == 0.125
    assert len(calls) == 16 and len({p for _, p, _ in calls}) == 1
    for i in range(0, 16, 2):
        pair = [dict(c[2]) for c in calls[i : i + 2]]
        assert sum(1 for req in pair if req.pop("skill", None)) == 1
        assert pair[0] == pair[1] and "issue" not in pair[0] and "rows" not in pair[0]
    assert all(
        x not in json.dumps(calls)
        for x in ("heldout-private-", "y_true", attempt, version)
    )
    assert all(
        x not in receipt.read_text()
        for x in ("heldout-private-", "y_true", "private-model")
    )
    assert (
        library.replay_causal(receipt=receipt, receipt_hash=result["receipt_hash"])
        == result
    )
    records = list(map(json.loads, receipt.read_text().splitlines()))
    records[0]["protocol_kind"] = "xscientist.skill-prediction-choice.v1"
    receipt.write_text("".join(json.dumps(row) + "\n" for row in records))
    with pytest.raises(ResearchGitError, match="plan"):
        library.replay_causal(receipt=receipt, receipt_hash=digest(records[:-1]))
