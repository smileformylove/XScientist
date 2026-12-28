"""Automatic retrieval only exposes complete, relevant, selected Skills."""

from copy import deepcopy
import hashlib
from itertools import permutations
import json

import pytest

from ai_scientist.utils.semantic_memory import estimate_text_tokens
from xscientist.research_git import ResearchGitError
from xscientist.skill_distill import _PROCEDURE, _render
from xscientist.skill_retrieval import compose_skills


def _skill(name, action="inspect", *, repair=False, markdown=None, **fields):
    domain = "measurement"
    if markdown is None:
        markdown = _render(
            name,
            domain,
            [_PROCEDURE[op] for op in ("plan", action, "judge")],
            ["failed"] if repair else [],
        )
    ref = "rso-" + hashlib.sha256(name.encode()).hexdigest()[:16]
    return {
        "skill_id": name,
        "version_ref": ref,
        "current_ref": ref,
        "version": 1,
        "skill_artifact_hash": "sha256:"
        + hashlib.sha256(markdown.encode()).hexdigest(),
        "markdown": markdown,
        "domain": domain,
        "selected": True,
        "status": "reusable",
        "skill_type": "repair_strategy" if repair else "procedure_template",
        "health": {"samples": 0, "failures": 0},
        "automatic_application_allowed": False,
        "production_promotion_allowed": False,
        **fields,
    }


def _compose(*rows, **options):
    args = {"domain": "measurement", "task": "Check the calibration.", **options}
    return compose_skills(list(rows), **args)


def _names(result):
    return [item["skill_id"] for item in result["skills"]]


def test_mixed_language_literal_and_concept_matches_on_real_procedures():
    calibration = _skill("calibrate")
    frames = _skill("trace-motion", "video.inspect")
    repaired = _skill("calibration-fix", "execute", repair=True)
    items = [calibration, frames, repaired]
    assert _names(_compose(*items, task="检查视频时间戳")) == ["trace-motion"]
    assert _names(_compose(*items, task="对照录像中的 frame 数据")) == ["trace-motion"]
    result = _compose(*items, task="复核 Calibration 并检查录屏中的画面")
    assert _names(result)[0] == "calibrate"
    assert "trace-motion" in _names(result)
    explicit = _compose(
        *items, task="请用 ＣＡＬＩＢＲＡＴＩＯＮ－ＦＩＸ 检查校准", limit=1
    )
    assert _names(explicit) == ["calibration-fix"]
    assert "exact_id" in explicit["matches"][0]["reasons"]


def test_role_and_subject_must_both_be_considered():
    inspect = _skill("calibration-check")
    repair = _skill("calibration-repair", repair=True)
    common = {"task": "核对并修复校准", "limit": 1}
    assert _names(_compose(inspect, repair, role="inspector", **common)) == [
        "calibration-check"
    ]
    hit = _compose(inspect, repair, role="repair_planner", **common)
    assert _names(hit) == ["calibration-repair"]
    assert "role_fit" in hit["matches"][0]["reasons"]
    assert _names(
        _compose(inspect, repair, task="修复故障", role="repair_planner")
    ) == ["calibration-repair"]


@pytest.mark.parametrize(
    "task",
    [
        "Translate a poem about the moon",
        "Review a recipe for 1 apple",
        "检查折纸步骤",
        "修复厨房水管",
        "measurement",
        "private-query-canary",
        "recalibratex",
    ],
)
def test_wrong_topic_does_not_disclose_candidates_or_query(task):
    result = _compose(
        _skill("calibrate"), _skill("calibration-repair", repair=True), task=task
    )
    assert result == {"skills": [], "matches": [], "estimated_tokens": 0}


@pytest.mark.parametrize(
    "changes",
    [
        {"status": "candidate"},
        {"status": "quarantined"},
        {"status": "retired"},
        {"operating_available": False},
        {"pending_runs": ["review-5"]},
        {"selected": False},
        {"selected": 1},
        {"current_ref": None},
        {"current_ref": "rso-" + "f" * 16},
        {"version_ref": "not-an-id", "current_ref": "not-an-id"},
        {"domain": "other"},
        {"skill_type": "shell"},
        {"automatic_application_allowed": True},
        {"production_promotion_allowed": True},
        {"skill_artifact_hash": "sha256:" + "a" * 64},
        {"health": {"samples": 5, "failures": 3, "retire": False}},
        {"health": {"samples": 1, "failures": 0, "retire": True}},
        {"health": {"samples": 1, "failures": 2}},
        {"health": {"samples": True, "failures": 1}},
        {"health": {"samples": 2, "failures": -1}},
        {"health": {"samples": 6, "failures": 2}},
        {"health": None},
        {"skill_id": "Untrusted_id"},
        {"markdown": "private-body-canary"},
        {"markdown": "\ud800"},
        {"markdown": "x" * 6145},
    ],
)
def test_ineligible_or_unverifiable_candidates_are_excluded(changes):
    candidate = {**_skill("calibrate"), **changes}
    result = _compose(candidate, None, {}, _skill("calibration-good"))
    assert _names(result) == ["calibration-good"]
    assert "private-body-canary" not in json.dumps(result)


def test_same_procedure_reuses_one_slot_and_health_can_break_a_tie():
    old = _skill("calibration-a", health={"samples": 5, "failures": 2})
    new = _skill("calibration-b", health={"samples": 5, "failures": 0})
    assert old["skill_artifact_hash"] != new["skill_artifact_hash"]
    assert _names(_compose(old, new)) == ["calibration-b"]
    match = _compose(old)["matches"][0]
    assert "recent_failures" in match["reasons"]
    assert match["samples"] == 5 and match["failures"] == 2


def test_induced_shared_operation_can_break_a_tie_without_disclosing_metadata():
    plain = _skill("calibration-a")
    induced = _skill(
        "calibration-b",
        induction={
            "method": "ordered_common_steps.v1",
            "run_count": 2,
            "shared_steps": ["plan", "inspect", "judge"],
            "branches": [
                {
                    "after_step": 1,
                    "steps": ["video.inspect"],
                    "support": 1,
                    "run_indices": [0],
                }
            ],
            "repairs": [],
        },
    )
    hit = _compose(plain, induced)
    assert _names(hit) == ["calibration-b"]
    assert "shared_steps" in hit["matches"][0]["reasons"]
    assert "induction" not in json.dumps(hit)
    assert _names(_compose(induced, task="检查录像片段")) == []


def test_only_selected_prompt_fields_and_fixed_reasons_leave_retrieval():
    candidate = _skill("calibrate", notes="private-metadata-canary")
    candidate["health"]["case_hashes"] = ["private-history-canary"]
    before = deepcopy(candidate)
    result = _compose(candidate, task="calibrate private-query-canary")
    assert _names(result) == ["calibrate"]
    assert "canary" not in json.dumps(result)
    assert candidate == before
    (chosen,) = result["skills"]
    assert chosen == {
        **{
            k: candidate[k]
            for k in (
                "skill_id",
                "domain",
                "version_ref",
                "skill_artifact_hash",
                "markdown",
            )
        },
        "mode": "automatic",
    }
    (match,) = result["matches"]
    assert match["version_ref"] == chosen["version_ref"]
    assert match["score"] > 0 and "exact_id" in match["reasons"]


def test_json_budget_includes_escapes_and_wrapper_and_skips_oversized_top_choice():
    long = _skill("calibrate", markdown="检查引号\n" + '"校准\\' * 125)
    short = _skill("calibration-check", markdown="Short.")
    result = _compose(long)
    cost = estimate_text_tokens({"skills": result["skills"]})
    assert cost == result["estimated_tokens"]
    assert cost > estimate_text_tokens(long["markdown"])
    assert _compose(long, budget_tokens=cost) == result
    assert not _compose(long, budget_tokens=cost - 1)["skills"]
    fallback = _compose(long, short, task="calibrate", budget_tokens=cost - 1, limit=1)
    assert _names(fallback) == ["calibration-check"]
    assert fallback["skills"][0]["markdown"] == short["markdown"]
    assert _compose(short, budget_tokens=1)["estimated_tokens"] == 0


def test_stable_order_and_budget_apply_to_the_whole_combination():
    items = [
        _skill(f"calibration-{letter}", markdown=f"Procedure {letter}.")
        for letter in "dcba"
    ]
    result = _compose(*items)
    assert _names(result) == ["calibration-a", "calibration-b", "calibration-c"]
    assert [m["skill_id"] for m in result["matches"]] == _names(result)
    for order in permutations(items):
        assert _compose(*order) == result
    cost = result["estimated_tokens"]
    assert cost == estimate_text_tokens({"skills": result["skills"]})
    assert _compose(*items, budget_tokens=cost - 1) == _compose(*items, limit=2)


@pytest.mark.parametrize(
    "fields",
    [
        {"task": None},
        {"task": "  "},
        {"task": "x" * 4097},
        {"domain": "Bad_Domain"},
        {"domain": "x" * 65},
        {"role": "judge"},
        {"role": []},
        {"limit": True},
        {"limit": 0},
        {"limit": 4},
        {"budget_tokens": False},
        {"budget_tokens": 1537},
        {"budget_tokens": 0},
    ],
)
def test_invalid_requests_reject_without_echoing_task(fields):
    with pytest.raises(ResearchGitError) as error:
        _compose(_skill("calibrate"), **{"task": "private-query-canary", **fields})
    assert "canary" not in str(error.value)
