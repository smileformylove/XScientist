"""One bounded, replicated method experiment on a source not used in ranking.

The host supplies the method implementations and controls data access. The
selector gets only IDs and past measurements. No model text becomes code.
"""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
import math

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest

from .research_commands import (
    _ensure_direct_save_is_safe,
    save_evidence,
    save_experiment,
)
from .research_git import (
    ResearchGitError,
    _repository_lock,
    research_object_introduction_order,
)
from .research_method_assets import (
    _require_fresh_trial,
    method_history,
    record_method_outcome,
)
from .research_method_learning import rank_research_methods
from .research_experiment_design import design_research_experiment
from .research_run import ResearchRunLedger
from .research_vcs import ResearchRepository
from .research_workflow import run_research_workflow
from .video_action_calibration import _hash
from .workflow_comparison import _project, _MAX_DISCORDANT, _number


def propose_research_method(
    repo,
    *,
    methods,
    domain,
    source_hash,
    include_other_domains=False,
    profile=None,
    memory=None,
    budget=None,
    phase=None,
):
    """Plan the next experiment or deployment without seeing query outcomes.

    Unprofiled calls retain the original ranking API. Profiled proposals use
    a fixed, comparable domain and may choose to wait or keep the baseline.
    """
    if profile is None and any(x is not None for x in (memory, budget, phase)):
        raise ResearchGitError("experimental design options require a task profile")
    if profile is not None and include_other_domains is not False:
        raise ResearchGitError("profiled designs require a single comparable domain")
    rows = (
        []
        if memory == "none"
        else method_history(
            ResearchRepository(repo),
            methods=methods,
            domain=domain,
            source_hash=source_hash,
            include_other_domains=include_other_domains,
            include_profiles=profile is not None,
        )
    )
    if profile is not None:
        return design_research_experiment(
            methods,
            rows,
            domain=domain,
            source_hash=source_hash,
            profile=profile,
            memory="conditional" if memory is None else memory,
            budget=1 if budget is None else budget,
            phase="learn" if phase is None else phase,
        )
    return rank_research_methods(methods, rows, domain=domain, source_hash=source_hash)


def _paired(samples, seen):
    if not isinstance(samples, list) or not 1 <= len(samples) <= 100_000:
        raise ResearchGitError("expected 1 to 100000 paired test rows")
    candidate = baseline = a = b = 0
    for row in samples:
        if not isinstance(row, (list, tuple)) or len(row) != 3:
            raise ResearchGitError("expected sample hash and two correctness flags")
        key, x, y = row
        if not _hash(key) or key in seen or type(x) is not bool or type(y) is not bool:
            raise ResearchGitError("invalid or overlapping paired observations")
        seen.add(key)
        candidate += x
        baseline += y
        a += x and not y
        b += y and not x
    n = len(samples)
    result = {
        "n": n,
        "candidate_accuracy": candidate / n,
        "candidate_correct": candidate,
        "baseline_accuracy": baseline / n,
        "baseline_correct": baseline,
        "pairs_hash": digest([list(row) for row in samples]),
    }
    # Keep the original paired-test verifier's exact arithmetic and size bound.
    discordant = a + b
    if discordant <= _MAX_DISCORDANT:
        tail = sum(math.comb(discordant, i) for i in range(min(a, b) + 1))
        result["paired_test"] = {
            "method": "mcnemar_exact_two_sided",
            "candidate_metric": "candidate_accuracy",
            "baseline_metric": "baseline_accuracy",
            "candidate_only": a,
            "baseline_only": b,
            "p_value": min(1.0, 2 * tail / (1 << discordant)),
        }
    _project(
        result, ("candidate_accuracy", "baseline_accuracy"), "paired_test" in result
    )
    return result


def _metrics(report, data, quality):
    if (
        not isinstance(data, dict)
        or set(data) != {"method", "source_hash", "primary", "replication"}
        or data["method"] != report["selected"]
        or data["source_hash"] != report["source_hash"]
    ):
        raise ResearchGitError(
            "trial observations do not match the selected method and source"
        )
    seen = set()
    first = _paired(data["primary"], seen)
    repeat = _paired(data["replication"], seen)
    return {
        "method": report["selected"],
        "domain": report["domain"],
        "source_hash": report["source_hash"],
        "quality": quality,
        **({"task_profile": report["profile"]} if "profile" in report else {}),
        **first,
        **{"replication_" + k: v for k, v in repeat.items()},
    }


def _judge(role, prompt, request):
    """Report only the native, checked measurement. No scientific promotion."""
    if role != "judge":
        raise ResearchGitError("expected a measured judgment")
    m = request["measurement"]
    values = {
        k: m[k]
        for k in (
            "source_id",
            "candidate",
            "baseline",
            "unit",
            "difference",
            "difference_unit",
            "inference",
            "p_value",
        )
        if k in m
    }
    gap = m["difference"]
    return {
        "source_ids": [m["source_id"]],
        "verdict": "sufficient",
        "comparison": {
            **values,
            "direction": "higher" if gap > 0 else "lower" if gap < 0 else "equal",
        },
    }


def _checkpoint(repository, stage, subject, required):
    checkpoint = repository.commit(stage=stage, subject=subject)
    if not checkpoint.committed or not set(required).issubset(
        research_object_introduction_order(repository.path)
    ):
        raise ResearchGitError(
            "incomplete method checkpoint, inspect the study before retry"
        )


def run_method_trial(
    repo,
    *,
    methods,
    domain,
    source_hash,
    quality,
    evaluate: Callable[[str], dict],
    include_other_domains=False,
    decision_hash=None,
    profile=None,
    memory=None,
    budget=None,
):
    """Select, evaluate, check and checkpoint one host-supplied experiment.

    The evaluator receives one method ID and returns method, source_hash,
    primary and replication. Each test row is [sample hash, candidate correct,
    baseline correct]. The host is responsible for honest sample IDs, training
    separation and identical baseline semantics within a versioned domain.
    """
    repository = ResearchRepository(repo)
    if not _number(quality) or not callable(evaluate):
        raise ResearchGitError("expected a quality in [0,1] and a method evaluator")
    opts = dict(
        methods=deepcopy(methods),
        domain=domain,
        source_hash=source_hash,
        include_other_domains=include_other_domains,
        profile=deepcopy(profile),
        memory=memory,
        budget=budget,
    )
    with _repository_lock(repository.path):
        _ensure_direct_save_is_safe(repository, commit=True)
        if repository.experiment_admission_mode() == "required":
            raise ResearchGitError(
                "use the study's approved experiment admission workflow"
            )
        status = repository.status()
        plan = propose_research_method(repo, **opts)
        if decision_hash is not None and decision_hash != plan["decision_hash"]:
            raise ResearchGitError("stale method decision")
        if plan["needs_review"]:
            if "action" in plan:
                raise ResearchGitError("trial blocked: " + plan["reason"])
            raise ResearchGitError("all methods demoted, independent review required")
        if plan.get("action") == "retain_baseline":
            raise ResearchGitError("retaining the baseline requires no trial")
        run_id = "method-" + digest([source_hash, domain, plan["selected"]])[7:31]
        if ResearchRunLedger(repository).history(run_id):
            raise ResearchGitError("method trial already reviewed on this source")
        _require_fresh_trial(repository, plan["selected"], source_hash)

    # Release the repository lease for the user-supplied computation.
    metrics = _metrics(plan, evaluate(plan["selected"]), quality)
    method = plan["selected"]
    gain = metrics["candidate_accuracy"] - metrics["baseline_accuracy"]
    repeat = (
        metrics["replication_candidate_accuracy"]
        - metrics["replication_baseline_accuracy"]
    )
    summary = f"Observed accuracy gaps for {method} vs baseline were {gain:+.6g} and {repeat:+.6g} on disjoint test IDs."
    with _repository_lock(repository.path):
        _ensure_direct_save_is_safe(repository, commit=True)
        now = repository.status()
        if any(status[k] != now[k] for k in ("head", "branch")):
            raise ResearchGitError("study changed during the method trial")
        attempt = save_experiment(
            str(repository.path),
            summary=summary,
            status="completed",
            configuration={"ranking": plan, "review": "paired-accuracy-v1"},
            metrics=metrics,
            dataset_hashes=[source_hash],
            commit=False,
        )["object"].object_id
        evidence = save_evidence(
            str(repository.path),
            result_summary=summary,
            metrics=metrics,
            attempt_ids=[attempt],
            commit=False,
        )["object"].object_id
        review = run_research_workflow(
            repository.path,
            run_id=run_id,
            task="Report the measured primary candidate and baseline accuracies and the observed gap.",
            target_ids=[evidence],
            autonomous=True,
            max_dispatches=1,
            responder=_judge,
            responder_id="paired-accuracy-v1",
            compare_accuracy=[evidence, "candidate_accuracy", "baseline_accuracy"],
            require_paired_test="paired_test" in metrics,
        )
        if review["status"] != "completed" or "comparison" not in review:
            raise ResearchGitError(
                "trial review incomplete, inspect pending study before retry"
            )
        _checkpoint(
            repository,
            "review",
            "Check paired method measurements",
            [attempt, evidence, review["terminal_step_ref"]],
        )
        outcome = record_method_outcome(
            repository,
            method=method,
            domain=domain,
            source_hash=source_hash,
            gain=gain,
            replication_gain=repeat,
            quality=quality,
            evidence_id=evidence,
        )
        _checkpoint(
            repository,
            "evidence",
            "Record a replicated method outcome",
            [outcome.object_id],
        )
        result = {
            "protocol_kind": "xscientist.research-method-trial.v1",
            "decision": plan,
            "attempt_id": attempt,
            "evidence_id": evidence,
            "outcome_id": outcome.object_id,
            "review": review,
            "gain": gain,
            "replication_gain": repeat,
            "scientific_promotion_allowed": False,
        }
        return {**result, "trial_hash": digest(result)}
