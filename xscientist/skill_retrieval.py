"""Deterministic, offline retrieval of selected advisory procedures."""

from __future__ import annotations

import hashlib
import re
import unicodedata

from ai_scientist.utils.semantic_memory import estimate_text_tokens

from .research_git import ResearchGitError

_SLUG = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_ROLE_TYPE = {"inspector": "procedure_template", "repair_planner": "repair_strategy"}
_CONTEXT = ("skill_id", "domain", "version_ref", "skill_artifact_hash", "markdown")

# Deliberately small vocabulary. Keep unknown terms for literal name matches.
_ALIASES = {
    "inspect": "check checks checking inspect inspector inspection review audit verify validate compare 检查 评估 分析 检验 核对 核查 审查 复核 对照 比对 验证",
    "repair": "fix fixes repair recover recovery retry debug troubleshoot 修复 修正 修补 补救 恢复 重试 排错 纠正",
    "video": "videos frame frames footage clip clips timestamp timestamps 视频 录像 录屏 帧 画面 镜头 时间戳",
    "calibrate": "calibration calibrated calibrating 校准 标定 校验 校正",
    "sample": "samples sampling sampled 样本 采样 抽样",
    "measure": "measurement measurements measuring 测量 量测",
    "repeat": "replicate replication repeated 重复 复测 复现",
    "evidence": "source sources observation observations 证据 观测 来源",
    "failure": "failed fails failures error errors regression 失败 故障 错误 回归",
    "execute": "execution run action actions 执行 运行",
    "timeout": "timeout 超时",
}
_ALIASES_BY_WORD = {
    word: concept for concept, aliases in _ALIASES.items() for word in aliases.split()
}
_HAN = re.compile(
    "|".join(
        sorted((w for w in _ALIASES_BY_WORD if not w.isascii()), key=len, reverse=True)
    )
)
_ACTIONS = {"inspect", "repair", "execute"}
_FILLER = set(
    "a an the and or to for of in on this these that with against using please help me task skill skills results result data procedure template strategy 请 需要 帮我 数据 结果 任务 技能".split()
)


def _terms(text: str) -> set[str]:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    normalized = _HAN.sub(lambda m: f" {_ALIASES_BY_WORD[m[0]]} ", normalized)
    return {
        _ALIASES_BY_WORD.get(word, word)
        for word in re.findall(r"[a-z0-9]+|[\u3400-\u9fff]{2,}", normalized)
        if word not in _FILLER
    }


def _slug(value: object) -> bool:
    return (
        isinstance(value, str)
        and 1 <= len(value) <= 64
        and bool(_SLUG.fullmatch(value))
    )


def _eligible(candidate: dict, domain: str) -> bool:
    if not isinstance(candidate, dict):
        return False
    ref = candidate.get("version_ref")
    text = candidate.get("markdown")
    health = candidate.get("health")
    if (
        candidate.get("domain") != domain
        or candidate.get("status") != "reusable"
        or candidate.get("operating_available", True) is not True
        or candidate.get("pending_runs")
        or candidate.get("selected") is not True
        or candidate.get("current_ref") != ref
        or candidate.get("automatic_application_allowed", False) is not False
        or candidate.get("production_promotion_allowed", False) is not False
        or not _slug(candidate.get("skill_id"))
        or candidate.get("skill_type") not in _ROLE_TYPE.values()
        or not isinstance(ref, str)
        or not re.fullmatch(r"rso-[0-9a-f]{16}", ref)
        or not isinstance(text, str)
        or len(text) > 6144
        or not text.strip()
        or not isinstance(health, dict)
    ):
        return False
    samples, failures = health.get("samples"), health.get("failures")
    if (
        type(samples) is not int
        or type(failures) is not int
        or not 0 <= failures <= samples <= 5
        or health.get("retire", False) is not False
        or (samples == 5 and failures >= 3)
    ):
        return False
    try:
        digest = "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()
    except UnicodeEncodeError:
        return False
    return digest == candidate.get("skill_artifact_hash")


def _induced_terms(induction: dict | None) -> set[str]:
    # Only shared operations count. A one-off branch may not apply to this task.
    if (
        not isinstance(induction, dict)
        or induction.get("method") != "ordered_common_steps.v1"
    ):
        return set()
    steps = induction.get("shared_steps")
    count = induction.get("run_count")
    if type(count) is not int or not 2 <= count <= 8 or not isinstance(steps, list):
        return set()
    terms = {step for step in steps if isinstance(step, str) and step in _ACTIONS}
    if "video.inspect" in steps:
        terms.update(("inspect", "video"))
    return terms


def _procedure(markdown: str) -> str:
    # Generated SKILL.md files vary in name and description even when their
    # actual procedure is identical. Ignore front matter and generic guard text.
    body = markdown.replace("\r\n", "\n").strip()
    if body.startswith("---\n"):
        _, separator, content = body[4:].partition("\n---\n")
        if separator:
            body = content
    if "## Procedure\n" in body:
        body = body.partition("## Procedure\n")[2].partition("\n## Exit checks")[0]
    return " ".join(body.casefold().split())


def _match(
    candidate: dict, task: str, query: set[str], role: str, procedure: str
) -> dict | None:
    name = candidate["skill_id"]
    name_terms = _terms(name)
    # Repeated guard language and step numbers cannot establish relevance.
    procedure_terms = (
        _terms(procedure.partition("## failure handling")[0]) & _ALIASES.keys()
    )
    if candidate["skill_type"] == "repair_strategy":
        procedure_terms.update(("repair", "failure"))
    exact = re.search(r"(?<![a-z0-9-])" + re.escape(name) + r"(?![a-z0-9-])", task)
    topics = query - _ACTIONS
    if topics and not name_terms - _ACTIONS:
        exact = False
    named = topics & name_terms
    described = topics & procedure_terms
    actions = query & _ACTIONS & (name_terms | procedure_terms)
    # A generic verb cannot turn an unrelated subject into a match.
    if not (exact or named or described or (actions and not topics)):
        return None
    health = candidate["health"]
    samples, failures = health["samples"], health["failures"]
    signals = {
        "exact_id": 128 if exact else 0,
        "name_terms": 18 * min(3, len(named)),
        "procedure_terms": 10 * min(3, len(described)),
        "operation": 8 if actions else 0,
        "role_fit": 10 if candidate["skill_type"] == _ROLE_TYPE[role] else 0,
        "shared_steps": 6 if query & _induced_terms(candidate.get("induction")) else 0,
        "successful_use": samples - failures,
        "recent_failures": -3 * failures,
    }
    return {
        "skill_id": name,
        "version_ref": candidate["version_ref"],
        "score": sum(signals.values()),
        "reasons": [reason for reason, points in signals.items() if points],
        "samples": samples,
        "failures": failures,
    }


def compose_skills(
    candidates: list[dict],
    *,
    task: str,
    domain: str,
    role: str = "inspector",
    limit: int = 3,
    budget_tokens: int = 1536,
) -> dict:
    """Rank SkillLibrary.show results enriched with type and recent usage.

    The caller verifies the stored history and CAS bytes. Only the complete
    `skills` array enters role context. Match explanations stay on the host and
    never include query terms. No field is sent for an empty selection.
    """
    if (
        not isinstance(candidates, list)
        or not _slug(domain)
        or not isinstance(role, str)
        or role not in _ROLE_TYPE
        or not isinstance(task, str)
        or len(task) > 4096
        or not task.strip()
        or type(limit) is not int
        or not 1 <= limit <= 3
        or type(budget_tokens) is not int
        or not 1 <= budget_tokens <= 1536
    ):
        raise ResearchGitError("invalid automatic Skill retrieval request")

    task = unicodedata.normalize("NFKC", task).casefold()
    query = _terms(task)
    ranked = []
    for candidate in candidates:
        if not _eligible(candidate, domain):
            continue
        procedure = _procedure(candidate["markdown"])
        if not procedure:
            continue
        match = _match(candidate, task, query, role, procedure)
        if match is not None:
            ranked.append((match, candidate, procedure))
    ranked.sort(
        key=lambda row: (-row[0]["score"], row[0]["skill_id"], row[0]["version_ref"])
    )

    skills, matches = [], []
    procedures = set()
    estimated_tokens = 0
    for match, candidate, procedure in ranked:
        if procedure in procedures or any(
            row["skill_id"] == candidate["skill_id"]
            or row["version_ref"] == candidate["version_ref"]
            for row in skills
        ):
            continue
        context = {key: candidate[key] for key in _CONTEXT}
        context["mode"] = "automatic"
        cost = estimate_text_tokens({"skills": [*skills, context]})
        if cost > budget_tokens:
            continue
        skills.append(context)
        matches.append(match)
        procedures.add(procedure)
        estimated_tokens = cost
        if len(skills) == limit:
            break
    return {"skills": skills, "matches": matches, "estimated_tokens": estimated_tokens}
