"""Attribution of actual delivered gains to changes in semantic gating."""

from copy import deepcopy

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from xscientist.research_git import ResearchGitError
from xscientist.research_semantic_audit import semantic_audit


def _effect(gain, code=0, visual=0):
    return dict(gain=gain, components=dict(code=code, visual=visual))


def _panel(*cases, margin=0):
    settings = dict(baseline="ref", programs={k: digest(k) for k in ("ref", "a", "b")})
    decisions, observed = {}, {}
    for j, (strict, incremental, selected, vetoes, a, b) in enumerate(cases):
        source = digest(j)
        decisions[source] = dict(
            strict=strict,
            incremental=incremental,
            selected=selected,
            candidates={
                k: dict(strict_reason="semantic_risk" if k in vetoes else "eligible")
                for k in ("a", "b")
            },
        )
        observed[source] = dict(
            incremental=incremental, selected=selected, alternatives=dict(a=a, b=b)
        )
    plan = dict(settings=settings, min_gain=margin, decisions=decisions)
    plan["plan_hash"] = digest(plan)
    return plan, dict(
        plan_hash=plan["plan_hash"],
        baseline="ref",
        sources=len(cases),
        by_source=observed,
    )


def test_only_recovered_vetoed_actions_receive_credit():
    args = _panel(
        # Two vetoed winners on one source count once. A net win can lose code.
        ("ref", "a", "a", "ab", _effect(2, code=-0.1), _effect(4)),
        # The new action itself was not vetoed.
        ("ref", "a", "b", "a", _effect(1), _effect(2)),
        # Incorrect release from the semantic veto.
        ("ref", "ref", "b", "b", _effect(-2), _effect(-1, visual=-0.5)),
        # Strict picked a rival, hence this is a switch, not a rejection.
        ("a", "a", "b", "b", _effect(-1), _effect(2)),
        # An unrecovered opportunity for all three policies.
        ("ref", "ref", "ref", "a", _effect(2), _effect(0)),
    )
    before = deepcopy(args)
    result = semantic_audit(*args)
    assert args == before
    assert result["semantic_veto"] == dict(
        sources=4,
        false_rejections=3,
        released=2,
        recovered=1,
        harmful_reuse=1,
        total_gain=1,
        code_regressions=1,
        visual_regressions=1,
    )
    assert result["strict"]["false_rejections"] == 3
    assert result["selected"]["false_rejections"] == 1
    assert result["selected"]["effective_reuse"] == 3
    assert result["selected"]["harmful_reuse"] == 1
    assert result["selected"]["total_gain"] == 5
    assert result["vs_strict"] == dict(
        changed=4,
        recovered=3,
        lost_wins=0,
        prevented_harm=1,
        introduced_harm=1,
        mean_net_delta=6 / 5,
        code_regressions=1,
        visual_regressions=1,
    )
    assert result["vs_incremental"]["mean_net_delta"] == 3 / 5
    r = result["by_source"][digest(0)]
    assert r["strict"] == dict(method="ref", gain=0, code=0, visual=0)
    assert r["semantic_vetoes"] == ["a", "b"]
    assert r["best_vetoed_gain"] == 4 and r["selected"]["gain"] == 2


def test_zero_and_margin_are_neither_negative_transfer_nor_effective_reuse():
    result = semantic_audit(
        *_panel(
            ("ref", "b", "a", "a", _effect(0.2), _effect(1, visual=0.2)),
            ("ref", "a", "a", "a", _effect(0), _effect(-1)),
            ("a", "b", "ref", "", _effect(-1), _effect(0)),
            margin=0.2,
        )
    )
    assert result["strict"]["false_rejections"] == 1
    assert result["semantic_veto"]["false_rejections"] == 0
    assert result["semantic_veto"]["released"] == 2
    assert result["semantic_veto"]["recovered"] == 0
    assert result["selected"]["harmful_reuse"] == 0
    assert result["selected"]["visual_regressions"] == 0
    assert result["vs_strict"]["prevented_harm"] == 1
    assert result["vs_incremental"]["lost_wins"] == 1
    assert result["vs_incremental"]["visual_regressions"] == 1


@pytest.mark.parametrize(
    "invalid",
    ["source", "route", "plan", "strict", "candidate", "effect", "reason", "baseline"],
)
def test_unbound_references_are_rejected(invalid):
    plan, report = _panel(("ref", "a", "b", "b", _effect(1), _effect(2)))
    dec = plan["decisions"][digest(0)]
    row = report["by_source"][digest(0)]
    if invalid == "source":
        report["by_source"] = {digest(1): row}
    elif invalid == "route":
        row["incremental"] = "b"
    elif invalid == "plan":
        report["plan_hash"] = digest(2)
    elif invalid == "strict":
        dec["strict"] = "unknown"
    elif invalid == "candidate":
        del dec["candidates"]["a"]
    elif invalid == "effect":
        del row["alternatives"]["a"]
    elif invalid == "reason":
        dec["candidates"]["a"]["strict_reason"] = None
    else:
        report["baseline"] = "a"
    with pytest.raises(ResearchGitError):
        semantic_audit(plan, report)
