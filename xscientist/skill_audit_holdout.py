"""Compare an audit revision with its parent using a separate verified study."""

from pathlib import Path

from ai_scientist.protocol.canonical_json import canonical_content_hash as digest

from .research_git import ResearchGitError, _head, _repository_read_lock
from .skill_causal import _Source, _experiment, _replay, _require, _source
from .skill_evidence import _Committed
from .skill_improvement import AUDIT_REVISION, audit_change
from .skill_metrics import _split, _verified_pair
from .skill_statistics import _StudySnapshot


def training_report(repo, parent, receipt, pin, checkpoint):
    def load(plan):
        _require(plan["version_ref"] == parent, "audit belongs to a different parent")
        return _source(repo, parent, plan["attempt_ref"], checkpoint=checkpoint)

    return _replay(receipt, pin, load)


def _revision_inputs(repo, child, receipt):
    """The receipt remains private. Check the full pinned recipe again here."""
    with _repository_read_lock(repo.path):
        head = _head(repo.path)
        _require(
            head and repo.show(head).get("checkpoint_hash_valid") is True,
            "commit the audit candidate before evaluation",
        )
        graph = _Committed(repo, head)
        snapshot = _StudySnapshot(repo)
        version = snapshot.version(child)
        _require(graph.get(child) == version, "candidate is not committed")
        row = version["payload"]
        state = snapshot.verify(row["skill_id"])
        change = row.get("improvement", {})
        _require(
            change.get("method") == AUDIT_REVISION, "expected a metric audit revision"
        )
        parent = row["parent_ref"]
        candidate = snapshot.read(child, state)
        selected = snapshot.read(parent, state)
        _require(
            candidate["status"] == "candidate" and selected["operating_available"],
            "expected an unselected candidate and its available parent",
        )
        report = training_report(
            repo, parent, receipt, change["receipt_hash"], change["checkpoint_commit"]
        )
        _require(
            audit_change(report, fixes=change["fixes"]) == change,
            "audit recipe does not match the pinned trial",
        )
        seen = set()
        # A later revision must not recycle an earlier ancestor's audit split.
        for ancestor in state["versions"]:
            previous = ancestor.get("improvement", {})
            if previous.get("method") == AUDIT_REVISION:
                item = graph.get(previous["attempt_ref"])
                ids, _ = _split(
                    repo,
                    previous["checkpoint_commit"],
                    item["payload"],
                    item["payload"].get("metric", report["metric"]),
                    historical=True,
                )
                seen.update(ids)
            if ancestor["version_ref"] == child:
                break
        return (
            {
                "checkpoint_commit": head,
                "version_ref": child,
                "skill_artifact_hash": candidate["skill_artifact_hash"],
                "parent_ref": parent,
                "parent_artifact_hash": selected["skill_artifact_hash"],
                "selection_ref": change["selection_ref"],
                "training_receipt_hash": change["receipt_hash"],
                "training_comparison_hash": change["comparison_hash"],
            },
            candidate["markdown"],
            selected["markdown"],
            seen,
            report,
        )


def _inputs(repo, child, training_receipt, study, attempt_ref):
    _require(
        repo.path.resolve() != study.path.resolve(), "use a separate holdout study"
    )
    try:
        revision = _revision_inputs(repo, child, training_receipt)
        source, _ = _holdout_source(revision, study, attempt_ref)
        return source
    except ResearchGitError:
        raise
    except (KeyError, OSError, TypeError, ValueError, ArithmeticError, RecursionError):
        raise ResearchGitError("invalid audit or confirmatory holdout study") from None


def _holdout_source(revision, study, attempt_ref):
    """Rebuild one comparison and retain the whole verified split for deduplication."""
    pins, candidate, parent, seen, train = revision
    with _repository_read_lock(study.path):
        head = _head(study.path)
        _require(
            head
            and study.show(head).get("checkpoint_hash_valid") is True
            and head != pins["checkpoint_commit"],
            "expected a separate verified holdout checkpoint",
        )
        graph = _Committed(study, head)
        attempt = study.get(attempt_ref)
        _require(
            attempt["kind"] == "experiment_attempt", "expected a holdout experiment"
        )
        (pair, _, metric, _), labels, predictions = _verified_pair(
            study, graph, attempt
        )
        _require(
            pair["metric"] == train["metric"]
            and pair["direction"] == train["direction"],
            "holdout metric or direction changed",
        )
        ids, _ = _split(study, head, attempt["payload"], metric)
        _require(
            seen.isdisjoint(ids)
            and pair["comparison_hash"] != train["comparison_hash"],
            "holdout sample IDs must be disjoint from all audit sources",
        )
        pins = dict(
            pins,
            holdout_checkpoint=head,
            attempt_ref=attempt_ref,
            disjoint_sample_ids=True,
            **{
                k: pair[k]
                for k in ("metric", "direction", "comparison_hash", "sample_count")
            },
        )
        return (
            _Source(pins, candidate, labels, predictions, control_markdown=parent),
            ids,
        )


def evaluate(
    repo,
    child,
    training_receipt,
    study,
    attempt_ref,
    responder,
    responder_id,
    out,
    blocks,
    *,
    match_receipt=None,
    match_receipt_hash=None,
):
    _require(
        not Path(out).resolve().is_relative_to(study.path.resolve()),
        "write the private comparison outside the holdout study",
    )

    anchor = {}

    def sibling(plan):
        _require(
            plan["version_ref"] != child and plan["attempt_ref"] == attempt_ref,
            "match a different candidate on this holdout",
        )
        source = _inputs(
            repo, plan["version_ref"], training_receipt, study, attempt_ref
        )
        anchor.update(pins=source.pins, assignment=plan["assignment"])
        return source

    if match_receipt is not None or match_receipt_hash is not None:
        _require(
            match_receipt is not None and match_receipt_hash is not None,
            "provide both the matching receipt and its trusted hash",
        )
        report = _replay(match_receipt, match_receipt_hash, sibling)
        _require(
            report["status"] == "completed"
            and isinstance(responder_id, str)
            and report["model_hash"] == digest(responder_id)
            and type(blocks) is int
            and report["blocks"] == blocks,
            "match a completed comparison with identical model and blocks",
        )

    def load():
        source = _inputs(repo, child, training_receipt, study, attempt_ref)
        if anchor:
            _require(
                source.pins
                == {
                    **anchor["pins"],
                    "version_ref": child,
                    "skill_artifact_hash": source.pins["skill_artifact_hash"],
                },
                "matched candidates must share parent, audit and study",
            )
        return source

    return _experiment(
        repo,
        load,
        responder,
        responder_id,
        out,
        blocks,
        "metric-audit",
        assignment=anchor.get("assignment"),
    )


def replay(repo, training_receipt, study, receipt, receipt_hash):
    def load(plan):
        return _inputs(
            repo, plan["version_ref"], training_receipt, study, plan["attempt_ref"]
        )

    return _replay(receipt, receipt_hash, load)
