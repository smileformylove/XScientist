"""Run a fixed sequence of training tasks, learning from each completed trial."""

from functools import partial

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest

from .research_experiment_design import design_research_experiment
from .research_git import ResearchGitError
from .research_trials import propose_research_method, run_method_trial
from .workflow_comparison import _number


def _freeze(profiles, methods, domain, memory, budget):
    if not isinstance(profiles, (list, tuple)) or not profiles:
        raise ResearchGitError("expected ordered training profiles")
    frozen = {}
    for item in profiles:
        if not isinstance(item, dict):
            raise ResearchGitError("invalid training profile")
        # Preflight every source, including any beyond the budget. No history
        # or decisions from this validation pass enter the actual experiment.
        check = design_research_experiment(
            methods,
            [],
            domain=domain,
            source_hash=item.get("source_hash"),
            profile=item,
            memory=memory,
            budget=budget,
            phase="learn",
        )
        source = check["source_hash"]
        if source in frozen:
            raise ResearchGitError("duplicate campaign source")
        frozen[source] = check["profile"]
    return list(frozen.values())


def run_research_campaign(
    repo, *, methods, domain, profiles, budget, evaluate, quality, memory="conditional"
):
    """Spend at most one paired trial per source in the supplied order.

    The host isolates training data and provides evaluate(source_hash, method)
    with the same result contract as run_method_trial. Errors propagate, leaving
    earlier reviewed trials committed. Inspect the study before retrying.
    """
    if not callable(evaluate) or not _number(quality):
        raise ResearchGitError("expected a quality in [0,1] and a campaign evaluator")
    tasks = _freeze(profiles, methods, domain, memory, budget)
    settings = dict(methods=list(methods), domain=domain, memory=memory)
    schedule = [
        {"source_hash": p["source_hash"], "profile_hash": p["profile_hash"]}
        for p in tasks
    ]
    remaining, trace, blocked = budget, [], None
    status = "completed"
    for profile in tasks:
        if remaining == 0:
            status = "budget_exhausted"
            break
        source = profile["source_hash"]
        opts = dict(**settings, source_hash=source, profile=profile, budget=remaining)
        plan = propose_research_method(repo, **opts, phase="learn")
        if plan["needs_review"]:
            status, blocked = "waiting", plan
            break
        if plan["cost"] != 1:
            raise ResearchGitError("expected a single paired campaign trial")
        trial = run_method_trial(
            repo,
            **opts,
            decision_hash=plan["decision_hash"],
            quality=quality,
            evaluate=partial(evaluate, source),
        )
        remaining -= plan["cost"]
        trace.append(
            {
                "source_hash": source,
                "decision_hash": plan["decision_hash"],
                "selected": plan["selected"],
                "action": plan["action"],
                "reason": plan["reason"],
                "cost": plan["cost"],
                "remaining": remaining,
                "retrieved_evidence_ids": [r["evidence_id"] for r in plan["retrieved"]],
                "trial_hash": trial["trial_hash"],
                "attempt_id": trial["attempt_id"],
                "evidence_id": trial["evidence_id"],
                "outcome_id": trial["outcome_id"],
                "gain": trial["gain"],
                "replication_gain": trial["replication_gain"],
            }
        )

    report = {
        "protocol_kind": "xscientist.research-campaign.v1",
        **settings,
        "quality": quality,
        "schedule": schedule,
        "budget": budget,
        "spent": budget - remaining,
        "remaining": remaining,
        "status": status,
        "needs_review": blocked is not None,
        "blocked": blocked,
        "trace": trace,
        "summary": {
            "planned": len(tasks),
            "completed": len(trace),
            "unrun": len(tasks) - len(trace),
        },
        "scientific_promotion_allowed": False,
    }
    return {**report, "campaign_hash": digest(report)}
