"""Local concept similarity and optional, content-bound embedding scores."""

from __future__ import annotations

import json
import socket

import pytest

from tests.test_skill_retrieval import _compose, _names, _skill
from xscientist.research_git import ResearchGitError
from xscientist.skill_semantic import concept_similarity, terms


@pytest.mark.parametrize(
    "task",
    [
        "在时间轴上找到最早出现的片段",
        "检查相邻画面的变化",
        "核对镜头切换时刻",
        "Locate the transition in the 录屏",
        "Which frames match this playback timecode?",
        "Review the screencast at the playhead",
        "When does the picture change?",
    ],
)
def test_bilingual_paraphrases_match_the_generated_video_procedure(task, monkeypatch):
    def offline(*args, **kwargs):
        pytest.fail("automatic retrieval attempted to open a network connection")

    monkeypatch.setattr(socket, "create_connection", offline)
    response = _compose(
        _skill("calibrate"), _skill("trace-motion", "video.inspect"), task=task
    )
    assert _names(response) == ["trace-motion"]
    (match,) = response["matches"]
    assert "semantic_similarity" in match["reasons"]
    assert 0.4 <= match["semantic_score"] <= 1.0
    assert "embedding_score" not in match


def test_related_concepts_can_match_without_any_literal_topic_overlap():
    footage = _skill("locate-cues", "video.inspect")
    scores = []
    for task in ("转场出现在第几秒", "Find the shot boundary", "scene change"):
        (hit,) = _compose(footage, task=task)["matches"]
        assert {"name_terms", "procedure_terms", "exact_id"}.isdisjoint(hit["reasons"])
        assert "semantic_similarity" in hit["reasons"]
        scores.append(hit["semantic_score"])
    assert len(set(scores)) == 1
    assert 0 < scores[0] < 1
    assert concept_similarity(terms("画面切换"), terms("scene cut"), set()) == 1
    assert concept_similarity(terms("画面切换"), terms("calibration"), set()) == 0


def test_direct_procedure_outranks_a_related_one_independent_of_library_order():
    temporal = _skill("index-playback", "video.inspect")
    specific = _skill("scene-cut", markdown="Identify transitions between scenes.")
    result = _compose(temporal, specific, task="寻找转场")
    assert _names(result) == ["scene-cut", "index-playback"]
    direct, related = result["matches"]
    assert direct["semantic_score"] > related["semantic_score"]
    assert result == _compose(
        specific, _skill("calibration"), temporal, task="寻找转场"
    )
    assert _names(_compose(temporal, specific, task="寻找转场", limit=1)) == [
        "scene-cut"
    ]


@pytest.mark.parametrize(
    "task",
    [
        "检查",
        "review evidence",
        "核对来源和结果",
        "分析变化",
        "Review a change in prices",
        "Check the time frame for grant funding",
        "Discuss phase transitions in water",
        "Inspect code snippet changes",
        "比较文本片段的变化",
        "分析代码片段",
        "检查项目时间轴",
        "Review the project timeline",
        "Check calibration samples",
        "How did sample prices change?",
        "请翻译这段诗",
    ],
)
def test_generic_or_nonvisual_meanings_do_not_match_video(task):
    report = _compose(_skill("trace-motion", "video.inspect"), task=task)
    assert report == {"skills": [], "matches": [], "estimated_tokens": 0}


def test_semantic_relatedness_also_applies_to_recovery():
    repair = _skill("recover-failures", "repair", repair=True)
    report = _compose(
        repair, _skill("calibrate"), task="处理运行超时", role="repair_planner"
    )
    assert _names(report) == ["recover-failures"]
    assert "semantic_similarity" in report["matches"][0]["reasons"]


def test_precomputed_similarity_is_scoped_to_exact_bytes_and_kept_off_prompt():
    skill = _skill("compare-standards")
    unrelated = _skill("sample-material", "execute")
    query = "private task, align a meter with a certified reference"
    assert not _compose(skill, unrelated, task=query)["skills"]
    vectors = {
        skill["skill_artifact_hash"]: [3.25, 4.5],
        unrelated["skill_artifact_hash"]: [-3.25, -4.5],
    }
    matched = _compose(
        skill, unrelated, task=query, query_vector=(6.5, 9), skill_vectors=vectors
    )
    assert _names(matched) == ["compare-standards"]
    (hit,) = matched["matches"]
    assert hit["semantic_score"] == 0
    assert hit["embedding_score"] == 1
    assert "embedding_similarity" in hit["reasons"]
    assert "embedding_score" not in matched["skills"][0]
    report = json.dumps(matched)
    for hidden in ("private", "3.25", "certified", unrelated["version_ref"]):
        assert hidden not in report
    revised = _skill("compare-standards", markdown="Another version.")
    assert not _compose(
        revised, task=query, query_vector=(6.5, 9), skill_vectors=vectors
    )["skills"]


@pytest.mark.parametrize(
    "overrides",
    [
        {"domain": "elsewhere"},
        {"current_ref": None},
        {"status": "retired"},
        {"selected": False},
        {"pending_runs": ["pending"]},
        {"operating_available": False},
        {"health": {"samples": 5, "failures": 3}},
        {"markdown": "mismatched bytes"},
    ],
)
def test_vectors_never_override_eligibility(overrides):
    entry = {**_skill("inspect-footage", "video.inspect"), **overrides}
    result = _compose(
        entry,
        task="定位转场",
        query_vector=[1, 0],
        skill_vectors={entry["skill_artifact_hash"]: [1, 0]},
    )
    assert not result["skills"]


def test_weak_similarity_and_unqualified_queries_cannot_trigger_retrieval():
    item = _skill("index-motion", "video.inspect")
    for task, vector in (("Check the soil", [0.8, 0.6]), ("检查证据", [1, 0])):
        assert not _compose(
            item,
            task=task,
            query_vector=[1, 0],
            skill_vectors={item["skill_artifact_hash"]: vector},
        )["skills"]
    # A sparse embedding index must not disable local matching.
    assert _compose(
        item, task="场景切换", query_vector=[1, 0], skill_vectors={}
    ) == _compose(item, task="场景切换")


@pytest.mark.parametrize(
    "invalid",
    [
        [],
        [0, 0],
        [1],
        [True, 1],
        ["private-vector", 1],
        [1, float("nan")],
        [1, float("inf")],
        [1, -float("inf")],
        [1] * 4097,
        [1, 10**1000],
    ],
)
def test_malformed_vectors_fail_without_echoing_values(invalid):
    item = _skill("calibrate")
    for query, candidate in ((invalid, [1, 0]), ([1, 0], invalid)):
        with pytest.raises(ResearchGitError) as error:
            _compose(
                item,
                task="private-query-canary",
                query_vector=query,
                skill_vectors={item["skill_artifact_hash"]: candidate},
            )
        assert "private" not in str(error.value)


@pytest.mark.parametrize(
    "arguments",
    [
        {"query_vector": [1, 0]},
        {"skill_vectors": {}},
        {"query_vector": [1, 0], "skill_vectors": []},
    ],
)
def test_vectors_must_be_supplied_as_a_pair(arguments):
    with pytest.raises(ResearchGitError):
        _compose(_skill("calibrate"), **arguments)


def test_cosine_needs_matching_dimensions_and_is_invariant_to_scale():
    candidate = _skill("local-template")

    def retrieve(vector):
        return _compose(
            candidate,
            task="private custom request",
            query_vector=[1, 1],
            skill_vectors={candidate["skill_artifact_hash"]: vector},
        )

    assert retrieve([1e308, 1e308]) == retrieve([5e-324, 5e-324])
    assert retrieve([5e-324, 5e-324])["matches"][0]["embedding_score"] == 1
    with pytest.raises(ResearchGitError):
        retrieve([1, 0, 1])
