"""Prospective paired Skill intervention on a locked research experiment."""

import json
import shutil
from unittest.mock import Mock, patch

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from tests.test_research_workflow import _repo
from tests.test_skill_metrics import paired_study
from tests.test_skill_retirement import _select
from xscientist.research_cli import main
from xscientist.research_git import ResearchGitError
from xscientist.skill_causal import (
    _Source,
    _design,
    _inference,
    _randomize,
    _report,
    _run,
    evaluate_skill_causal,
    replay_skill_causal,
)
from xscientist.skill_library import SkillLibrary


def _choose(request):
    return {
        "choices": ["candidate" if "skill" in request else "baseline"]
        * len(request["rows"])
    }


@pytest.mark.skipif(shutil.which("git") is None, reason="Git is required")
def test_paired_arms_cli_precommit_and_trusted_replay(tmp_path, capsys):
    repo = _repo(tmp_path)
    attempt, evidence = paired_study(repo)
    library = SkillLibrary(repo)
    ref = _select(library)
    before = library.history("calibrate")
    markdown = library.show(ref)["markdown"]
    receipt = tmp_path / "study.jsonl"
    calls, snapshots = [], []

    def record(role, prompt, request):
        snapshots.append(receipt.read_text().splitlines())
        calls.append((role, prompt, request))
        return json.dumps(_choose(request))

    capsys.readouterr()
    with patch(
        "xscientist.research_cli._workflow_model_responder", return_value=record
    ) as adapter:
        assert (
            main(
                [
                    "skill",
                    "causal",
                    "--repo",
                    str(repo.path),
                    "--version",
                    ref,
                    "--attempt",
                    attempt,
                    "--model",
                    "private-model",
                    "--out",
                    str(receipt),
                    "--json",
                ]
            )
            == 0
        )
    adapter.assert_called_once_with("private-model")
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "completed"
    assert report["complete_pairs"] == 4
    assert report["minimum_possible_p_two_sided"] == 0.125
    assert report["inference_scope"] == "single_run_unadjusted"
    assert "block_scores" not in report
    assert report["effect"]["mean_block_improvement"] == 0.25
    assert report["effect"]["randomization_p_two_sided"] == 1.0
    assert report["effect"]["better"] == 2
    assert report["effect"]["worse"] == 1
    assert report["effect"]["tied"] == 1
    assert receipt.stat().st_mode & 0o077 == 0
    raw = receipt.read_text()
    lines = raw.splitlines()
    plan = json.loads(lines[0])
    assert report["plan_hash"] == digest(plan)
    assert len(calls) == 8
    assert sorted(plan["assignment"]["rows"]) == [0, 1, 2, 3]
    assert len({(role, prompt) for role, prompt, _ in calls}) == 1
    for i, (_, _, request) in enumerate(calls):
        assert snapshots[i] == lines[: i + 1]
        assert plan["calls"][i]["input_hash"] == digest(request)
        assert ("skill" in request) == (plan["calls"][i]["arm"] == "skill")
        assert set(request["rows"][0]) == {"candidate", "baseline"}
    for i in range(0, 8, 2):
        left, right = calls[i][2], calls[i + 1][2]
        assert left["rows"] == right["rows"]
        assert {left.get("skill"), right.get("skill")} == {None, markdown}
    assert all(
        x not in json.dumps(calls)
        for x in [attempt, evidence, ref, "y_true", "heldout-A", "method-v2"]
    )
    assert all(
        x not in raw
        for x in ["heldout-", "Private candidate", "y_true", "private-model", markdown]
    )
    assert library.history("calibrate") == before

    pin = report["receipt_hash"]
    with patch(
        "xscientist.research_cli._workflow_model_responder", side_effect=AssertionError
    ):
        assert (
            main(
                [
                    "skill",
                    "causal-replay",
                    "--receipt",
                    str(receipt),
                    "--receipt-hash",
                    pin,
                    "--repo",
                    str(repo.path),
                    "--json",
                ]
            )
            == 0
        )
    assert json.loads(capsys.readouterr().out) == report
    blocked = Mock()
    for filename, target in (
        (receipt, attempt),
        (tmp_path / "wrong", evidence),
        (repo.path / ".xscientist" / "receipt", attempt),
    ):
        with pytest.raises(ResearchGitError):
            evaluate_skill_causal(
                repo,
                ref,
                attempt_ref=target,
                responder=blocked,
                responder_id="private-model",
                out=filename,
            )
    blocked.assert_not_called()
    assert receipt.read_text() == raw
    receipt.write_text(
        raw.replace('"choices":["candidate"]', '"choices":["baseline"]', 1)
    )
    with pytest.raises(ResearchGitError, match="hash mismatch"):
        replay_skill_causal(repo, receipt=receipt, receipt_hash=pin)
    receipt.write_text(raw)
    repo.record("claim", {"statement": "Additional study."})
    repo.commit(stage="review", subject="Change the pinned checkpoint")
    with pytest.raises(ResearchGitError, match="sources changed"):
        replay_skill_causal(repo, receipt=receipt, receipt_hash=pin)


def test_exact_randomization_and_ties():
    assert _inference([0.25] * 4)["randomization_p_two_sided"] == 0.125
    assert _inference([0.25] * 4)["paired_standard_error"] == 0
    assert _inference([0.0, 0.0])["randomization_p_two_sided"] == 1
    assert _inference([-1.0, 0.0, 1.0])["leave_one_out_range"] == [-0.5, 0.5]
    assert _inference([-0.5] * 5)["randomization_p_two_sided"] == 0.0625


def _source(n=5):
    return _Source(
        {"metric": "mae", "direction": "lower_is_better"},
        "Use care.",
        [1] * n,
        {"candidate": [1] * n, "baseline": [3] * n},
    )


def test_lower_is_better_balanced_blocks_and_no_replacement():
    source = _source()
    allocation = {"rows": [4, 3, 0, 1, 2], "skill_first": [True, False]}
    plan, calls = _design(source, digest("model"), allocation)
    assert [len(x["rows"]) for x in calls] == [3, 3, 2, 2]
    assert ["skill" in x for x in calls] == [True, False, False, True]
    assert (
        _report(source, plan, [_choose(x) for x in calls])["effect"][
            "mean_block_improvement"
        ]
        == 2
    )
    chosen = _randomize(_source(5000), 16)
    assert len(chosen["rows"]) == len(set(chosen["rows"])) == 1024
    for n in (True, 1, 6, 17, 2.0):
        with pytest.raises(ResearchGitError):
            _randomize(source, n)
    for rows in ([1, 1, 2, 3, 4], [1, 2, 3, 4], [1, 2, 3, 4, 5], [0, True, 2, 3, 4]):
        with pytest.raises(ResearchGitError):
            _design(source, digest("model"), dict(allocation, rows=rows))


@pytest.mark.parametrize(
    "invalid",
    [
        '{"choices":[],"choices":["baseline"]}',
        {"choices": ["candidate"], "score": 1},
        {"choices": ["candidate", "candidate"]},
        {"choices": ["bad"]},
        "private free-form answer",
    ],
)
def test_strict_choices_and_mutable_provider_isolation(invalid):
    request = {"rows": [{"candidate": 0, "baseline": 1}]}

    def provider(role, prompt, row):
        row["rows"][0].clear()
        return invalid

    assert _run(provider, request) == {"missing": "invalid_response"}
    assert request["rows"][0]["candidate"] == 0


def test_incomplete_arms_never_cherry_pick_and_source_drift_stops_scoring(
    tmp_path, capsys
):
    repo = _repo(tmp_path)
    source = _source()
    responder = Mock(
        side_effect=[ConnectionError("private provider error"), "unparseable"]
        + [{"choices": ["candidate"] * n} for n in (2, 2)]
    )
    receipt = tmp_path / "partial"
    with patch("xscientist.skill_causal._source", return_value=source):
        result = evaluate_skill_causal(
            repo,
            "ref",
            attempt_ref="attempt",
            responder=responder,
            responder_id="model",
            out=receipt,
            blocks=2,
        )
    assert responder.call_count == 4
    assert result["status"] == "incomplete" and result["effect"] is None
    assert result["complete_pairs"] == 1 and "block_scores" not in result
    assert [m["reason_code"] for m in result["missing"]] == [
        "provider_error",
        "invalid_response",
    ]
    assert (
        "private" not in receipt.read_text()
        and "unparseable" not in receipt.read_text()
    )
    with patch("xscientist.skill_causal._source", return_value=source):
        capsys.readouterr()
        with patch(
            "xscientist.research_cli._workflow_model_responder", return_value=responder
        ):
            responder.side_effect = ValueError("private error")
            assert (
                main(
                    [
                        "skill",
                        "causal",
                        "--version",
                        "ref",
                        "--attempt",
                        "attempt",
                        "--repo",
                        str(repo.path),
                        "--blocks",
                        "2",
                        "--model",
                        "model",
                        "--out",
                        str(tmp_path / "rejected"),
                    ]
                )
                == 3
            )
            assert json.loads(capsys.readouterr().out)["effect"] is None
    changed = _source()
    changed.pins["selection_ref"] = "new"
    with patch("xscientist.skill_causal._source", side_effect=[source, changed]):
        with pytest.raises(ResearchGitError, match="changed during"):
            evaluate_skill_causal(
                repo,
                "ref",
                attempt_ref="attempt",
                responder=lambda *args: _choose(args[-1]),
                responder_id="model",
                out=tmp_path / "changed",
                blocks=2,
            )
    assert "report_hash" not in (tmp_path / "changed").read_text()
