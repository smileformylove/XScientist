"""Bounded proposals, model transport and repair with paired feedback."""

import json

import pytest

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest
from tests.test_research_proposals import _context, _proposal, _accept
from xscientist import research_proposal_agent as agent
from xscientist.research_cli import main
from xscientist.research_git import ResearchGitError


def _wire(**changes):
    return json.dumps({"result": _proposal(**changes)})


def test_repair_is_bounded_and_cannot_relabel_an_ablation():
    old = _accept()
    obs = dict(
        proposal_hash=old["proposal_hash"],
        source_hash=digest("dev"),
        parent_score=18,
        baseline_score=18,
        candidate_score=17,
    )
    outputs = iter(
        [
            _wire(changes={"priority": None, "tolerance": "1+noise/20"}),
            _wire(changes={"priority": "area/edge", "tolerance": None}),
            _wire(changes={"priority": "area/(1+edge)", "tolerance": None}),
        ]
    )
    calls = []

    def respond(system, request, schema):
        assert obs["source_hash"] not in json.dumps(request)
        assert request["recent"][0]["feedback"]["mean_gain_vs_baseline"] == -1
        calls.append(request["correction"])
        request["context"].clear()
        schema.clear()
        return next(outputs)

    def check(plan):
        result = plan["proposal"]["changes"]["priority"] != "area/edge"
        plan.clear()
        return result

    result = agent.propose_intervention(
        _context(), respond=respond, history=[old], observations=[obs], feasible=check
    )
    assert result["design"]["proposal"]["changes"] == {"priority": "area/(1+edge)"}
    assert calls[0] is None and "duplicate" in calls[1] and "numerical" in calls[2]
    assert result["feasibility_checked"] and not result["scientific_promotion_allowed"]
    assert [a["status"] for a in result["attempts"]] == [
        "rejected",
        "rejected",
        "accepted",
    ]


@pytest.mark.parametrize(
    "bad",
    [
        "untrusted source text",
        None,
        _wire(parent="wrong"),
        _wire(changes={"extra": "x"}),
        _wire(hypothesis="a" * 1025),
        _wire().replace('"result":', '"result":null,"result":'),
    ],
)
def test_invalid_outputs_stop_without_leaking_responses(bad):
    res = agent.propose_intervention(_context(), respond=lambda *a: bad, attempts=2)
    assert res["needs_review"] and res["design"] is None
    assert len(res["attempts"]) == 2
    assert "untrusted source" not in json.dumps(res)


def test_host_validation_before_dispatch():
    for kw in [
        dict(attempts=True),
        dict(attempts=0),
        dict(attempts=6),
        dict(history=[{}]),
        dict(observations=[{}]),
        dict(feasible=1),
    ]:
        with pytest.raises(ResearchGitError):
            agent.propose_intervention(
                _context(), respond=lambda *a: pytest.fail(), **kw
            )


def test_model_cli_and_offline_replay(monkeypatch, tmp_path, capsys):
    paths = [tmp_path / x for x in ("context", "proposal")]
    for path, obj in zip(paths, [_context(), _proposal()]):
        path.write_text(json.dumps(obj))
    args = ["--context", str(paths[0])]
    assert main(["methods", "proposal-check", *args, "--proposal", str(paths[1])]) == 0
    expected = json.loads(capsys.readouterr().out)
    replies = iter([_wire(), "{}"])
    monkeypatch.setattr(
        agent, "proposal_responder", lambda name: lambda *a: next(replies)
    )
    generate = ["methods", "propose", *args, "--model", "test", "--attempts", "1"]
    assert main(generate) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["design"] == expected and not report["feasibility_checked"]
    assert main(generate) == 3
    assert json.loads(capsys.readouterr().out)["next_action"] == "reconsider_design"


def test_two_matched_losses_change_design_but_unmeasured_or_unrelated_trials_do_not():
    previous = _accept()
    another = _accept(
        history=[previous], changes={"priority": "sqrt(area)", "tolerance": "1.1"}
    )
    history = [previous, another]
    paired = [
        dict(
            proposal_hash=d["proposal_hash"],
            source_hash=digest("dev"),
            parent_score=21,
            baseline_score=21,
            candidate_score=20,
        )
        for d in history
    ]
    replies = iter(
        [
            _wire(changes={"priority": "area*edge", "tolerance": "0.7"}),
            _wire(changes={"component": "priority", "expression": "area*edge"}),
        ]
    )
    result = agent.propose_intervention(
        _context(),
        history=history,
        observations=paired,
        respond=lambda *a: next(replies),
    )
    assert result["design_mode"] == "single_factor"
    assert "schema" in result["attempts"][0]["reason"]
    assert result["design"]["proposal"]["changes"] == {"priority": "area*edge"}
    for ctx, scores in [
        (_context(), paired[:1]),
        (_context(stratum="other"), paired),
        (_context(), [paired[0], dict(paired[1], candidate_score=22)]),
    ]:
        trial = agent.propose_intervention(
            ctx,
            history=history,
            observations=scores,
            respond=lambda *a: _wire(
                stratum=ctx["stratum"],
                changes={"priority": "area*edge", "tolerance": "0.7"},
            ),
        )
        assert trial["design_mode"] == "open" and trial["design"]
