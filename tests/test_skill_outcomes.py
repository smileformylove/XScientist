"""Longitudinal signals are source-weighted, version-specific and advisory."""

import json
import shutil

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from tests.test_research_workflow import _repo
from tests.test_skill_evidence import verified_claim
from tests.test_skill_metrics import paired_study
from tests.test_skill_retirement import _review, _select
from xscientist.research_cli import main
from xscientist.research_git import ResearchGitError
from xscientist.skill_library import SkillLibrary
from xscientist.skill_outcomes import _axis, _cases, _evolution, skill_outcomes

requires_git = pytest.mark.skipif(shutil.which("git") is None, reason="Git is required")


def axis(name, statuses):
    rows, cases = [], []
    for i, outcome in enumerate(statuses):
        ref = f"target-{i}"
        cases.append({"case_hash": digest(i), "target_refs": [ref]})
        rows.append(
            {
                "unit_hash": digest(ref),
                "comparison_hash": digest(ref),
                "subject_ref": ref,
                "source_refs": [ref],
                "reason_code": "check",
                "status": outcome,
                "metric": "accuracy",
                "metric_hash": digest("accuracy"),
                "comparison_scope_hash": digest("cohort"),
                "delta": float(i),
            }
        )
    return _axis(name, rows, cases)


@pytest.mark.parametrize(
    "name,good,bad",
    [
        ("evidence", "verified", "deficient"),
        ("reproductions", "verified", "failed"),
        ("metrics", "improved", "regressed"),
    ],
)
def test_sparse_unknown_or_conflicting_signals_do_not_boost_reuse(name, good, bad):
    empty = axis(name, ["unverified"] * 20)
    assert empty["lifetime"]["rate"] is None
    assert empty["lifetime"]["samples"] == 0
    assert empty["trend"] == "insufficient"
    assert axis(name, [good])["trend"] == "insufficient"
    assert axis(name, [good, bad])["trend"] == "mixed"
    assert axis(name, [good] * 2)["trend"] == "supported"
    drift = axis(name, [good] * 8 + [bad] * 3 + ["unverified"] * 7)
    assert drift["recent"]["rate"] == 2 / 5
    assert drift["lifetime"]["rate"] == 8 / 11
    assert drift["trend"] == "review"
    assert _evolution({name: drift})["score_delta"] == -2
    assert axis(name, [bad] * 8 + [good] * 4)["trend"] == "mixed"


def test_case_weighting_duplicate_targets_and_conflicting_sources():
    cases = [
        {"case_hash": "one", "target_refs": ["a", "b", "c"]},
        {"case_hash": "two", "target_refs": ["a", "d"]},
    ]
    rows = [
        {
            "unit_hash": unit,
            "subject_ref": ref,
            "source_refs": [ref],
            "status": "verified",
            "reason_code": "tested",
        }
        for ref, unit in (("a", "foo"), ("b", "bar"), ("c", "baz"), ("d", "foo"))
    ]
    report = _axis("reproductions", rows, cases)
    assert report["lifetime"]["samples"] == 3
    assert report["lifetime"]["case_count"] == 1
    assert report["trend"] == "insufficient"
    assert _axis("reproductions", list(reversed(rows)), cases) == report
    rows[-1]["status"] = "failed"
    conflict = _axis("reproductions", rows, cases)
    assert conflict["lifetime"]["unverified"] == 1
    assert conflict["lifetime"]["samples"] == 2
    assert any(u["reason_code"] == "conflicting_sources" for u in conflict["units"])


def test_current_targets_hold_out_sibling_evidence_attempts_and_repeated_measurements():
    from types import SimpleNamespace
    from xscientist.skill_outcomes import _holdout

    objects = {
        "trial": {"kind": "experiment_attempt"},
        "other": {"kind": "experiment_attempt"},
        "duplicate": {"kind": "experiment_attempt"},
        "measurement": {
            "kind": "evidence",
            "relations": [{"target": "trial", "type": "derived_from"}],
        },
        "sibling": {
            "kind": "evidence",
            "relations": [{"target": "trial", "type": "derived_from"}],
        },
        "claim": {
            "kind": "claim",
            "relations": [{"target": "measurement", "type": "depends_on"}],
        },
    }
    for current in ("measurement", "sibling", "trial", "claim"):
        rows = {
            "metrics": [
                {
                    "subject_ref": ref,
                    "comparison_hash": digest("paired" if ref != "other" else ref),
                    "source_refs": [ref],
                }
                for ref in ("trial", "duplicate", "measurement", "other")
            ],
            "evidence": [
                {
                    "subject_ref": "claim",
                    "unit_hash": "source",
                    "source_refs": ["measurement", "trial"],
                }
            ],
        }
        _holdout(SimpleNamespace(get=objects.__getitem__), rows, [current])
        assert [item["subject_ref"] for item in rows["metrics"]] == ["other"]
        assert not rows["evidence"]


def test_only_the_reviewed_handoff_supplies_the_research_targets(monkeypatch):
    from types import SimpleNamespace
    import xscientist.skill_outcomes as outcomes

    judge = {"role": "judge", "handoff_step_refs": ["last"]}
    steps = {"judge": {"payload": {"agent_call": judge}}}
    repo = SimpleNamespace(get=steps.__getitem__)
    observed = {
        "case_hash": "case",
        "outcome": "success",
        "observation_ref": "observation",
        "activation_refs": ["earlier", "last"],
        "step_refs": ["earlier", "last", "judge"],
    }

    def scope(repo, row):
        assert "earlier" not in row["activation_refs"]
        return ["reviewed"], ["context"]

    monkeypatch.setattr(outcomes, "_scope", scope)
    version = {"observations": [observed]}
    cases, skipped = _cases(repo, version, set())
    assert cases[0]["activation_refs"] == ["last"]
    assert cases[0]["target_refs"] == ["reviewed"] and not skipped
    judge["handoff_step_refs"] = ["earlier"]
    assert _cases(repo, version, set()) == ([], {"missing_review_handoff": 1})


def test_missing_alias_cannot_erase_a_measured_failure():
    entries = [
        {
            "subject_ref": ref,
            "status": status,
            "reason_code": "checked",
            "source_refs": [],
            "unit_hash": digest("shared"),
        }
        for ref, status in (("a", "unverified"), ("b", "failed"))
    ]
    row = _axis(
        "reproductions",
        entries,
        [
            {"case_hash": "one", "target_refs": ["a"]},
            {"case_hash": "two", "target_refs": ["b"]},
        ],
    )
    assert row["lifetime"]["failed"] == 1
    assert row["recent_case_hashes"] == ["two"]
    assert row["units"][0]["unverified_aliases"] == [
        {"subject_ref": "a", "reason_code": "checked"}
    ]


def test_incomparable_datasets_never_share_a_median():
    entries = [
        {
            "subject_ref": ref,
            "status": "improved",
            "reason_code": "checked",
            "source_refs": [],
            "comparison_hash": digest(ref),
            "metric": "mae",
            "metric_hash": digest("mae"),
            "comparison_scope_hash": digest(ref),
            "delta": delta,
        }
        for ref, delta in (("a", 0.01), ("b", 10000.0))
    ]
    row = _axis("metrics", entries, [{"case_hash": "a", "target_refs": ["a", "b"]}])
    assert sorted(r["median_delta"] for r in row["lifetime"]["metric_deltas"]) == [
        0.01,
        10000.0,
    ]


def test_repeated_rerun_failures_cannot_be_hidden_by_other_signals():
    axes = {
        "metrics": axis("metrics", ["improved"] * 4),
        "evidence": axis("evidence", ["verified"] * 2),
        "reproductions": axis("reproductions", ["failed"] * 3),
    }
    revision = _evolution(axes)
    assert revision["action"] == "review_revision"
    assert revision["next_checks"] == ["investigate_failed_reruns"]
    assert revision["score_delta"] == -2
    axes["reproductions"] = axis("reproductions", ["verified"] * 2)
    supported = _evolution(axes)
    assert supported["action"] == "prioritize_holdout" and supported["score_delta"] == 6
    assert not any(v for k, v in supported.items() if k.startswith("automatic_"))


def test_skip_combined_and_failed_workflows_and_retries():
    version = {
        "observations": [
            {
                "case_hash": "one",
                "outcome": "inconclusive",
                "reason_code": "combined_use",
            },
            {"case_hash": "two", "outcome": "failure"},
            {"case_hash": "two", "outcome": "success"},
        ]
    }
    assert _cases(None, version, set()) == (
        [],
        {
            "combined_use": 1,
            "repeated_case": 1,
            "workflow_failure": 1,
        },
    )


@requires_git
def test_real_recomputed_pair_remains_one_measurement_across_uses(tmp_path, capsys):
    repo = _repo(tmp_path)
    attempt, evidence = paired_study(repo)
    library = SkillLibrary(repo)
    ref = _select(library)
    for i, target in enumerate([evidence, attempt, attempt]):
        _review(repo, ref, f"check-{i}", target, "Check accuracy", invalid=False)
    before = repo.objects()
    report = skill_outcomes(repo, ref)
    assert report["observation_count"] == 3
    assert report["reviewed_case_count"] == 2 and report["skipped"] == {
        "repeated_case": 1
    }
    assert report["metrics"]["lifetime"]["improved"] == 1
    assert report["metrics"]["units"][0]["metric"] == "accuracy"
    assert report["cases"][0]["judge_ref"]
    assert report["metrics"]["lifetime"]["metric_deltas"][0]["median_delta"] == 0.25
    assert report["metrics"]["units"][0]["target_refs"] == sorted([attempt, evidence])
    assert report["evolution"]["score_delta"] == 0
    assert report["report_hash"] == digest(
        {k: v for k, v in report.items() if k != "report_hash"}
    )
    capsys.readouterr()
    assert (
        main(
            ["skill", "outcomes", "--version", ref, "--repo", str(repo.path), "--json"]
        )
        == 0
    )
    encoded = capsys.readouterr().out
    assert "Check accuracy" not in encoded and "heldout-A" not in encoded
    assert json.loads(encoded) == report == library.outcomes(ref)
    assert repo.objects() == before
    with pytest.raises(ResearchGitError):
        library.outcomes("calibrate")


@requires_git
@pytest.mark.parametrize("failed", [False, True])
def test_real_claim_reproduction_and_evidence_are_separate(tmp_path, failed):
    repo = _repo(tmp_path)
    case = verified_claim(repo, tmp_path, fail=failed)
    library = SkillLibrary(repo)
    ref = _select(library)
    _review(repo, ref, "mean", case["claim_id"], "Check private mean", invalid=False)
    report = library.outcomes(ref)
    assert report["evidence"]["lifetime"]["rate"] == 1
    assert report["reproductions"]["lifetime"]["rate"] == int(not failed)
    assert report["reproductions"]["units"][0]["source_refs"] == [
        case["reproduction_id"]
    ]
    assert report["metrics"]["lifetime"]["rate"] is None
    assert "private" not in json.dumps(report).lower()
    assert library.show(ref)["health"]["failures"] == 0
