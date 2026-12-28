"""Offline bilingual concept vectors and optional caller-supplied embeddings.

Exact terms and shared semantic dimensions are separate signals. A shot cut
and a timecode are distinct concepts but both have a visual component. A
generic "change" has no such component without a visual context.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Mapping, Sequence

from ai_scientist.utils.semantic_memory import semantic_tokens

from .research_git import ResearchGitError

# Longest phrases take precedence over individual characters, e.g. 闪帧 / 帧.
_ALIASES = {
    "inspect": "check checks checking inspector inspection review audit verify validate compare 检查 评估 分析 检验 核对 核查 审查 复核 对照 比对 验证",
    "repair": "fix fixes recover recovery retry debug troubleshoot 修复 修正 修补 补救 恢复 重试 排错 纠正",
    "video": "videos footage movie movies screencast playback 视频 录像 录屏 影像 影片 回放",
    "frame": "frames keyframe keyframes 关键帧 帧 画面 镜头",
    "clip": "clips 片段 影片片段",
    "timeline": "timecode timecodes timestamp timestamps playhead 时间轴 时间码 时间戳 播放进度",
    "transition": "transitions 转场 切镜 跳切 闪帧 画面突变 镜头切换 场景切换 画面切换",
    "change": "cut cuts switch switches changes changed shifted shift jump jumps flash motion 变化 突变 变动 跳变 切换 白闪",
    "scene": "scenes shot shots visual visuals view picture 场景 视觉",
    "calibrate": "calibration calibrated calibrating recalibration 校准 标定 校验 校正 校表",
    "sample": "samples sampling sampled 样本 采样 抽样",
    "measure": "measurement measurements measuring 测量 量测",
    "repeat": "replicate replication repeated 重复 复测 复现",
    "evidence": "source sources observation observations 证据 观测 来源",
    "failure": "failed fails failures error errors regression 失败 故障 错误 回归",
    "execute": "execution run action actions 执行 运行",
    "timeout": "超时",
}
_WORDS = {
    word: concept for concept, aliases in _ALIASES.items() for word in aliases.split()
}
_HAN = re.compile(
    "|".join(sorted((w for w in _WORDS if not w.isascii()), key=len, reverse=True))
)
_FILLER = frozenset(
    "an the or to of in on this these with against using please help me task skill skills "
    "results result data procedure template strategy 请 需要 帮我 数据 结果 任务 技能".split()
)
ACTIONS = frozenset({"inspect", "repair", "execute"})
# These words do not identify a subject by themselves.
GENERIC = ACTIONS | {"evidence", "change", "scene"}
VISUAL = frozenset({"video", "frame", "clip", "timeline", "transition"})
CONCEPTS = frozenset(_ALIASES) - GENERIC


def terms(text: str) -> set[str]:
    """Keep unknown words for literal ID matches, never individual CJK characters."""
    text = unicodedata.normalize("NFKC", text).casefold()
    text = re.sub(
        r"\b(?:time|data|window|picture) frames?\b|\bphase transitions?\b", " ", text
    )
    text = _HAN.sub(lambda m: f" {_WORDS[m[0]]} ", text)
    words = semantic_tokens(text.replace("-", " ").replace("_", " "))
    result = {_WORDS.get(w, w) for w in words if w.isascii() and not w.isdigit()}
    result.update(re.findall(r"[\u3400-\u9fff]{2,}", text))
    result.difference_update(_FILLER)
    # Only connect ambiguous clips and timelines to video in a visual context.
    if not result & {"video", "frame", "scene"}:
        if result & {"schedule", "roadmap", "project"} or "项目" in text:
            result.discard("timeline")
        if result & {"code", "snippet"} or "代码" in text or "文本" in text:
            result.difference_update(("clip", "timeline"))
    if "change" in result and result & (VISUAL | {"scene"}):
        result.add("transition")
    if "scene" in result and result & {"boundary", "boundaries"}:
        result.add("transition")
    return result


# Explicit one-hop projection. Fixed weights keep a given pair's score stable
# when the library is reordered, expanded or filtered to a smaller domain.
_RELATED = {
    "video": ("frame", "timeline", "clip", "transition"),
    "frame": ("video", "transition"),
    "clip": ("video", "timeline"),
    "timeline": ("video", "clip"),
    "transition": ("video", "frame"),
    "timeout": ("failure",),
    "failure": ("timeout",),
}


def _project(primary: set[str], secondary: set[str]) -> dict[str, float]:
    weights = dict.fromkeys(secondary & CONCEPTS, 0.65)
    weights.update(dict.fromkeys(primary & CONCEPTS, 1.0))
    projected = weights.copy()
    for key, weight in weights.items():
        for neighbor in _RELATED.get(key, ()):
            projected[neighbor] = max(projected.get(neighbor, 0.0), weight * 0.5)
    return projected


def concept_similarity(query: set[str], name: set[str], procedure: set[str]) -> float:
    """Return the cosine of the task and the name-weighted Skill concept vector."""
    left = _project(query, set())
    right = _project(name, procedure)
    shared = sorted(left.keys() & right.keys())
    if not shared:
        return 0.0
    dot = math.fsum(left[k] * right[k] for k in shared)
    return round(dot / (math.hypot(*left.values()) * math.hypot(*right.values())), 6)


def _unit(vector: Sequence[float]) -> tuple[float, ...]:
    if (
        not isinstance(vector, Sequence)
        or isinstance(vector, (str, bytes, bytearray))
        or not 2 <= len(vector) <= 4096
        or any(type(value) not in (float, int) for value in vector)
    ):
        raise ResearchGitError("expected a bounded numeric Skill embedding")
    try:
        if not all(math.isfinite(value) for value in vector):
            raise ResearchGitError("expected a finite Skill embedding")
    except OverflowError:
        raise ResearchGitError("invalid Skill embedding magnitude") from None
    scale = max(map(abs, vector))
    if not scale:
        raise ResearchGitError("expected a nonzero Skill embedding")
    # Scale first, even for subnormal or very large finite components.
    scaled = [value / scale for value in vector]
    norm = math.hypot(*scaled)
    return tuple(value / norm for value in scaled)


class PrecomputedEmbeddings:
    """Use only vectors explicitly supplied by the caller for exact artifact bytes."""

    def __init__(
        self,
        query_vector: Sequence[float] | None,
        skill_vectors: Mapping[str, Sequence[float]] | None,
    ):
        if (query_vector is None) != (skill_vectors is None) or (
            skill_vectors is not None and not isinstance(skill_vectors, Mapping)
        ):
            raise ResearchGitError("supply both query and artifact embeddings")
        self._query = _unit(query_vector) if query_vector is not None else ()
        self._vectors = skill_vectors

    def similarity(self, artifact_hash: str) -> float:
        if self._vectors is None or artifact_hash not in self._vectors:
            return 0.0
        skill = _unit(self._vectors[artifact_hash])
        if len(skill) != len(self._query):
            raise ResearchGitError("Skill embedding dimensions differ")
        dot = math.fsum(a * b for a, b in zip(self._query, skill, strict=True))
        return round(max(0.0, min(dot, 1.0)), 6)
