"""A local, evidence-backed advisory skill library on top of Research VCS."""

from __future__ import annotations

import difflib
import hashlib
import re
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ai_scientist.protocol.canonical_json import canonical_content_hash
from ai_scientist.protocol.research_vcs import (
    ResearchObjectError,
    build_research_object,
)
from ai_scientist.utils.safe_files import BoundedFileError, read_bounded_regular_file

from .research_commands import _ensure_direct_save_is_safe, _finish
from .research_git import (
    ResearchGitError,
    _add_research_objects_atomically,
    _git_paths,
    _head,
    _load_exact_research_object,
    _pointer_records,
    _pointer_store_path,
    _repository_lock,
    _repository_read_lock,
    _repository_root,
    _rollback_new_research_object_pointers_locked,
)
from .research_vcs import ResearchRepository
from .skill_distill import distill_skill, distill_skills
from .skill_evaluation import evaluate_skill_pair
from .skill_health import measure_skill_use
from .skill_improvement import (
    REVISER,
    AUDIT_REVISION,
    audit_change,
    revise_audit,
    SCIENCE_REVISION,
    replay_outcomes,
    revise,
    revise_outcomes,
)
from .skill_lifecycle import REASON_CODES, reduce_skill_history

if TYPE_CHECKING:
    from .research_workflow import Responder

SKILL_EVENT = "xscientist.skill-event.v1"
_KIND = "source_snapshot"
_AUTHORITY = {
    "version": "research_agent",
    "evaluation": "independent_evaluator",
    "observation": "deterministic_gate",
}
_MONITOR = "tool:skill-health"


def _path(digest: str) -> str:
    return f"skills/{digest[7:]}/SKILL.md"


def _digest(markdown: str) -> str:
    return "sha256:" + hashlib.sha256(markdown.encode("utf-8")).hexdigest()


def _derive(repository, runs: str | Sequence[str], skill_id: str, domain: str) -> dict:
    if isinstance(runs, str):
        return distill_skill(repository, runs, skill_id=skill_id, domain=domain)
    return distill_skills(repository, runs, skill_id=skill_id, domain=domain)


def _relations(row: dict) -> list[dict]:
    edges = []

    def edge(kind: str, target: str | None, role: str) -> None:
        if target is not None:
            edges.append({"type": kind, "target": target, "role": role})

    edge("supersedes", row["previous_ref"], "skill_event")
    if row["event"] == "version":
        edge("depends_on", row["parent_ref"], "skill_parent")
        if row.get("improvement", {}).get("method") == SCIENCE_REVISION:
            for ref in row["improvement"]["observation_refs"]:
                edge("derived_from", ref, "scientific_outcome")
        elif row.get("improvement", {}).get("method") == AUDIT_REVISION:
            edge("derived_from", row["improvement"]["attempt_ref"], "audit_comparison")
            edge("depends_on", row["improvement"]["selection_ref"], "audit_selection")
        elif "improvement" in row:
            edge("derived_from", row["improvement"]["observation_ref"], "failure")
            edge("derived_from", row["improvement"]["failed_step_ref"], "failed_step")
        for key in ("step", "action"):
            for ref in row[f"{key}_refs"]:
                edge("derived_from", ref, key)
    else:
        edge("depends_on", row["version_ref"], "skill_version")
        if "health_guard" in row:
            guard = row["health_guard"]
            edge("depends_on", guard["child_ref"], "retired_child")
            edge("depends_on", guard["child_selection_ref"], "child_selection")
            edge("depends_on", guard["parent_selection_ref"], "parent_selection")
            for ref in guard["observation_refs"]:
                edge("derived_from", ref, "health_window")
        if row["event"] == "observation":
            edge("depends_on", row["selection_ref"], "skill_selection")
            for ref in row["observation"]["step_refs"]:
                edge("derived_from", ref, "usage")
        if row["event"] == "evaluation":
            for key in ("baseline", "trial"):
                for ref in row["evaluation"][f"{key}_steps"]:
                    edge("derived_from", ref, key)
    return sorted(edges, key=lambda e: (e["type"], e["target"], e["role"]))


def _actor(event: str, actor_id: str) -> dict:
    if not isinstance(actor_id, str) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}", actor_id
    ):
        raise ResearchGitError("invalid skill actor")
    return {"actor_id": actor_id, "authority": _AUTHORITY.get(event, "recorder")}


def _pending_order(stops: dict[str, dict]) -> tuple[list[str], bool]:
    """Recover a unique causal order, never guessing from IDs or wall clocks."""
    nodes = {item["object_id"]: run for run, item in stops.items()}
    previous = {
        run: {nodes[ref] for ref in item["payload"]["context_refs"] if ref in nodes}
        for run, item in stops.items()
    }
    ordered = []
    while previous:
        ready = [run for run, deps in previous.items() if not deps]
        if len(ready) != 1:
            return sorted(stops), False
        run = ready[0]
        ordered.append(run)
        del previous[run]
        for deps in previous.values():
            deps.discard(run)
    return ordered, True


class _Snapshot(ResearchRepository):
    """Reuse verified receipts only within one locked read or append operation."""

    def __init__(self, repo: ResearchRepository):
        super().__init__(repo.path)
        self._by_id = {}
        self._runs = None
        self._pointers = None
        self._last_stop: dict[str, str] = {}
        self.groups: dict[str, list[dict]] = {}
        self.templates: dict[str, str] = {}
        self.versions: dict[str, dict] = {}
        # A missing tail would silently resurrect the selection before a retirement.
        if _head(self.path) and _git_paths(
            self.path,
            [
                "diff",
                "--name-only",
                "--no-renames",
                "--diff-filter=DMT",
                "-z",
                "HEAD",
                "--",
                ".xscientist/objects/source_snapshot",
            ],
        ):
            raise ResearchGitError(
                "restore changed or deleted source snapshots before reading skills"
            )
        for item in repo.objects(kind=_KIND):
            row = item["payload"]
            if row.get("protocol_kind") == SKILL_EVENT:
                self.groups.setdefault(row["skill_id"], []).append(item)
                if row["event"] == "version":
                    self.versions[item["object_id"]] = item
        for events in self.groups.values():
            events.sort(key=lambda e: e["payload"]["sequence"])

    def objects(self, *, kind=None, state=None):
        if kind != "research_run" or state is not None:
            return super().objects(kind=kind, state=state)
        if self._runs is None:
            self._runs = super().objects(kind=kind)
        return self._runs

    def get(self, object_id: str) -> dict:
        if object_id not in self._by_id:
            value = _load_exact_research_object(self.path, object_id)
            if value["object_id"] != object_id:
                raise ResearchGitError("skill provenance requires exact object IDs")
            self._by_id[object_id] = value
        return self._by_id[object_id]

    def version(self, ref: str) -> dict:
        if ref not in self.versions:
            raise ResearchGitError("unknown skill version, expected a full version ID")
        return self.versions[ref]

    def check_action_owners(self, state: dict) -> None:
        """One action and all its attempts belong to one run in this history."""
        runs = set()
        for version in state["versions"]:
            runs.update(version["source_run_ids"])
            runs.update(item["run_id"] for item in version["observations"])
            for pair in version["evaluations"]:
                runs.update((pair["baseline_run"], pair["trial_run"]))
        # Limit the check to admitted runs. A pending or unrelated run must
        # not invalidate a verified history. Reusing the same baseline is OK.
        owners = {}
        for item in self.objects(kind="research_run"):
            step = item["payload"]
            run = step.get("run_id")
            ref = step.get("action_ref")
            if run not in runs or not ref:
                continue
            # Distillation and pair evaluation already validated the receipts
            # and their retry chains. Different attempts share the action ID.
            action = self.get(ref)["payload"]["action_id"]
            if owners.setdefault(action, run) != run:
                raise ResearchGitError("skill history cannot reuse actions across runs")

    def verify(self, skill_id: str) -> dict:
        events = self.groups.get(skill_id)
        if not events:
            raise ResearchGitError("unknown skill")
        state = reduce_skill_history(events)
        observations = {}
        for item in events:
            row = item["payload"]
            event = row["event"]
            actor_id = item["actor"]["actor_id"]
            if (
                item["state"] != "completed"
                or item["relations"] != _relations(row)
                or item["actor"] != _actor(event, actor_id)
            ):
                raise ResearchGitError("inconsistent skill provenance")
            if event == "version":
                if "improvement" in row:
                    if row["improvement"]["method"] == SCIENCE_REVISION:
                        derived = replay_outcomes(
                            self, row, observations[row["parent_ref"]]
                        )
                    elif row["improvement"]["method"] == AUDIT_REVISION:
                        derived = revise_audit(
                            self, row["parent_ref"], row["improvement"]
                        )
                    else:
                        derived = revise(
                            self,
                            row["parent_ref"],
                            row["improvement"]["observation_ref"],
                        )
                    if ("induction" in row) != ("induction" in derived):
                        raise ResearchGitError(
                            "revision changed its original training set"
                        )
                else:
                    derived = _derive(
                        self,
                        row.get("source_run_ids", row["source_run_id"]),
                        skill_id,
                        row["domain"],
                    )
                text = derived.pop("markdown")
                if (
                    row["producer_id"] != actor_id
                    or _digest(text) != row["skill_artifact_hash"]
                    or any(row[k] != v for k, v in derived.items())
                ):
                    raise ResearchGitError(
                        "skill version does not match its source run"
                    )
                self.templates[item["object_id"]] = text
            elif event == "observation":
                observed = row["observation"]
                expected = self.measure(
                    row["version_ref"], row["selection_ref"], observed["run_id"]
                )
                if actor_id != _MONITOR or observed != expected:
                    raise ResearchGitError(
                        "skill observation does not match workflow receipts"
                    )
                observations.setdefault(row["version_ref"], []).append(
                    {**observed, "observation_ref": item["object_id"]}
                )
            elif event == "evaluation":
                pair = row["evaluation"]
                expected = evaluate_skill_pair(
                    self,
                    self.version(row["version_ref"]),
                    baseline_run=pair["baseline_run"],
                    trial_run=pair["trial_run"],
                    split=pair["backtest"]["split"],
                    evaluator_id=actor_id,
                )
                if pair != expected:
                    raise ResearchGitError(
                        "skill evaluation does not match its run receipts"
                    )
        self.check_action_owners(state)
        self.check_coverage(state)
        return state

    def check_coverage(self, state: dict) -> None:
        """Prevent a missing tail receipt from silently restoring a selection.

        A process can stop after writing workflow-stop but before recording
        its observation. Look for such runs also when no observation survives.
        Only this selection epoch is eligible for recovery.
        """
        state["pending_runs"] = []
        state["reserved_events"] = 0
        state["pending_order_known"] = True
        ref = state["current_ref"]
        if not ref:
            return
        excluded, recorded = set(), set()
        for version in state["versions"]:
            excluded.update(version["input_hashes"])
            excluded.update(item["case_hash"] for item in version["evaluations"])
            recorded.update(item["run_id"] for item in version["observations"])
        plans, mounted, closed = set(), set(), {}
        for record in self.objects(kind="research_run"):
            step = record["payload"]
            run = step["run_id"]
            if run in recorded:
                continue
            if (
                step["sequence"] == 0
                and step.get("skill_mode") in {"selected", "automatic"}
                and "skill_omission" not in step
                and state["selection_ref"] in step["context_refs"]
                and step["input_hash"] not in excluded
            ):
                plans.add(run)
            if step["action_ref"] and ref in step["context_refs"]:
                mounted.add(run)
            if step["step_type"] == "stop" and step["step_id"] == "workflow-stop":
                closed[run] = record
        state["reserved_events"] = len(plans - closed.keys())
        pending = {run: closed[run] for run in plans & mounted & closed.keys()}
        order, known = _pending_order(pending)
        state["pending_runs"] = order
        state["pending_order_known"] = known
        self._last_stop.pop(ref, None)
        if order:
            state["operating_available"] = False
            if known:
                self._last_stop[ref] = closed[order[-1]]["object_id"]
        else:
            version = next(v for v in state["versions"] if v["version_ref"] == ref)
            if version["observations"]:
                self._last_stop[ref] = version["observations"][-1]["step_refs"][-1]

    def measure(self, ref: str, selection: str, run_id: str) -> dict:
        observed = measure_skill_use(self, self.version(ref), run_id=run_id)
        first = self.get(observed["step_refs"][0])["payload"]
        if selection not in first["context_refs"]:
            raise ResearchGitError("workflow does not bind the active skill selection")
        return observed

    def available_skills(self, domain: str) -> tuple[list, dict]:
        """Resolve currently usable pins under the same lease used for planning."""
        candidates = []
        pins = {}
        for name, events in sorted(self.groups.items()):
            if events[0]["payload"]["domain"] != domain:
                continue
            state = self.verify(name)
            ref = state["current_ref"]
            if (
                state["operating_available"]
                and state["remaining_events"] > 1 + state["reserved_events"]
            ):
                candidates.append(self.read(ref, state))
                pins[ref] = state["selection_ref"]
        return candidates, pins

    def read(self, ref: str, state: dict) -> dict:
        """Check the exact CAS pointer and bytes before exposing a template."""
        row = self.version(ref)["payload"]
        if row["skill_id"] != state["skill_id"]:
            raise ResearchGitError("expected versions of the same skill")
        digest = row["skill_artifact_hash"]
        expected = self.templates[ref].encode("utf-8")
        if self._pointers is None:
            self._pointers = _pointer_records(self.path, strict=True)
        pointers = [
            p
            for p in self._pointers.get(digest, [])
            if p["logical_path"] == _path(digest) and p["size"] == len(expected)
        ]
        if len(pointers) != 1:
            raise ResearchGitError("missing or ambiguous skill artifact pointer")
        try:
            data = read_bounded_regular_file(
                _pointer_store_path(self.path, pointers[0]),
                maximum=len(expected),
                label="skill_artifact",
            )
        except BoundedFileError as exc:
            raise ResearchGitError("unreadable skill artifact") from exc
        if data != expected:
            raise ResearchGitError("skill artifact differs from its verified procedure")
        version = _summary(state, ref)
        return {
            **version,
            "markdown": self.templates[ref],
            **({"induction": row["induction"]} if "induction" in row else {}),
            "selected": ref == state["current_ref"],
        }


def _summary(state: dict, ref: str) -> dict:
    version = next(v for v in state["versions"] if v["version_ref"] == ref)
    return {
        "skill_id": state["skill_id"],
        "domain": state["domain"],
        "current_ref": state["current_ref"],
        "selection_ref": (
            state["selection_ref"] if state["current_ref"] == ref else None
        ),
        "health": version["health"],
        "remaining_events": state["remaining_events"],
        "pending_runs": state["pending_runs"],
        "operating_available": state["operating_available"]
        and state["current_ref"] == ref,
        "version_ref": ref,
        "version": version["version"],
        "skill_type": version["skill_type"],
        "source_run_ids": version["source_run_ids"],
        **({"improvement": version["improvement"]} if "improvement" in version else {}),
        "skill_artifact_hash": version["skill_artifact_hash"],
        "status": version["status"],
        "automatic_application_allowed": False,
        "production_promotion_allowed": False,
    }


class SkillLibrary:
    """Append versioned procedures and backtests. Never execute or install a skill."""

    def __init__(self, repository: ResearchRepository):
        root = _repository_root(repository.path)
        self.repo = repository if repository.path == root else ResearchRepository(root)

    def _append(
        self,
        snapshot: _Snapshot,
        skill_id: str,
        domain: str,
        event: str,
        fields: dict,
        *,
        actor_id: str,
        commit: bool,
        markdown: str | None = None,
    ) -> dict[str, Any]:
        events = snapshot.groups.get(skill_id, [])
        row = {
            "protocol_kind": SKILL_EVENT,
            "title": f"Skill {skill_id} {event}",
            "event": event,
            "skill_id": skill_id,
            "domain": domain,
            "sequence": len(events),
            "previous_ref": events[-1]["object_id"] if events else None,
            **fields,
        }
        row["content_hash"] = (
            _digest(markdown) if markdown else canonical_content_hash(row)
        )
        row["source_hash"] = canonical_content_hash(row)
        record = dict(
            kind=_KIND,
            payload=row,
            state="completed",
            actor=_actor(event, actor_id),
            relations=_relations(row),
        )
        try:
            proposed = build_research_object(**record)
        except ResearchObjectError as exc:
            raise ResearchGitError(str(exc)) from exc
        state = reduce_skill_history([*events, proposed])
        snapshot.check_coverage(state)
        if (
            state["current_ref"]
            and state["remaining_events"] <= state["reserved_events"]
        ):
            raise ResearchGitError(
                "skill events reserved for active workflows and withdrawal"
            )
        if event in {"version", "evaluation", "observation"}:
            snapshot.check_action_owners(state)
        _ensure_direct_save_is_safe(self.repo, commit=commit)
        head = _head(self.repo.path)
        pointers = []
        if markdown:
            digest = row["content_hash"]
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "SKILL.md"
                path.write_bytes(markdown.encode("utf-8"))
                pointers = _add_research_objects_atomically(
                    self.repo.path, [(path, _path(digest), "text/markdown", digest)]
                )
        result = None
        try:
            result = self.repo.record(**record)
            if result.object_id != proposed["object_id"]:
                raise ResearchGitError("skill event identity changed during recording")
            saved = _finish(
                self.repo,
                result,
                stage="evolve",
                subject=row["title"],
                status="completed",
                commit=commit,
                include_paths=[
                    p.pointer_path.relative_to(self.repo.path).as_posix()
                    for p in pointers
                    if not p.linked
                ],
                object_refs=row.get("artifact_hashes", []),
            )
        except BaseException:
            if _head(self.repo.path) == head:
                if result is not None and result.created:
                    result.path.unlink(missing_ok=True)
                _rollback_new_research_object_pointers_locked(pointers)
            raise
        checkpoint = saved["checkpoint"]
        ref = row.get("version_ref", result.object_id)
        answer = {
            **_summary(state, ref),
            "event_ref": result.object_id,
            "event": event,
            "commit": checkpoint.commit if checkpoint else None,
        }
        if event == "observation":
            answer.update(
                outcome=row["observation"]["outcome"],
                reason_code=row["observation"]["reason_code"],
            )
        if "induction" in row:
            answer["induction"] = row["induction"]
        if event == "evaluation":
            answer["evaluation"] = row["evaluation"]
        return answer

    def distill(
        self,
        run_id: str | Sequence[str],
        *,
        skill_id: str,
        domain: str,
        producer_id: str,
        parent_ref: str | None = None,
        commit: bool = True,
    ) -> dict:
        with _repository_lock(self.repo.path):
            snapshot = _Snapshot(self.repo)
            version = 1
            if skill_id in snapshot.groups:
                state = snapshot.verify(skill_id)
                if state["pending_runs"]:
                    raise ResearchGitError(
                        "replay pending skill observations before adding a version"
                    )
                version += len(state["versions"])
                if parent_ref != state["versions"][-1]["version_ref"]:
                    raise ResearchGitError(
                        "expected --parent to match the latest skill version"
                    )
            derived = _derive(snapshot, run_id, skill_id, domain)
            primary = (
                derived["source_run_ids"][0] if "source_run_ids" in derived else run_id
            )
            text = derived.pop("markdown")
            digest = _digest(text)
            return self._append(
                snapshot,
                skill_id,
                domain,
                "version",
                {
                    **derived,
                    "source_run_id": primary,
                    "producer_id": producer_id,
                    "skill_artifact_hash": digest,
                    "artifact_hashes": [digest],
                    "version": version,
                    "parent_ref": parent_ref,
                },
                actor_id=producer_id,
                commit=commit,
                markdown=text,
            )

    def improve(self, version_ref: str, *, run_id: str, commit: bool = True) -> dict:
        """Append one candidate from a verified failure, never replace a selection."""
        with _repository_lock(self.repo.path):
            snapshot = _Snapshot(self.repo)
            parent = snapshot.version(version_ref)["payload"]
            state = snapshot.verify(parent["skill_id"])
            versions = state["versions"]
            for version in versions:
                if (
                    version["parent_ref"] == version_ref
                    and "improvement" in version
                    and version["improvement"]["method"] == "worker_contract.v1"
                    and version["improvement"]["run_id"] == run_id
                ):
                    ref = version["version_ref"]
                    snapshot.read(ref, state)
                    return {
                        **_summary(state, ref),
                        "event": "version",
                        "event_ref": ref,
                        "commit": None,
                    }
            latest = versions[-1]
            if latest["version_ref"] != version_ref or state["pending_runs"]:
                raise ResearchGitError(
                    "revision requires the latest version with no pending observations"
                )
            failure = next(
                (
                    item
                    for item in latest["observations"]
                    if item["run_id"] == run_id and item["outcome"] == "failure"
                ),
                None,
            )
            if not failure or (
                state["current_ref"] != version_ref and not latest["health"]["retire"]
            ):
                raise ResearchGitError(
                    "revision requires a recorded failure on a selected or automatically retired version"
                )
            # Leave room for two tests, selection, observation and withdrawal.
            if state["remaining_events"] - state["reserved_events"] < 6:
                raise ResearchGitError(
                    "insufficient skill history capacity for a revision"
                )
            snapshot.read(version_ref, state)
            derived = revise(snapshot, version_ref, failure["observation_ref"])
            return self._append_revision(snapshot, state, version_ref, derived, commit)

    def _append_revision(self, snapshot, state, parent_ref, derived, commit):
        text = derived.pop("markdown")
        digest = _digest(text)
        return self._append(
            snapshot,
            state["skill_id"],
            state["domain"],
            "version",
            {
                **derived,
                "skill_artifact_hash": digest,
                "artifact_hashes": [digest],
                "version": len(state["versions"]) + 1,
                "parent_ref": parent_ref,
            },
            actor_id=REVISER,
            commit=commit,
            markdown=text,
        )

    def revise_from_outcomes(
        self,
        version_ref: str,
        *,
        trigger_run_id: str | None = None,
        commit: bool = True,
    ) -> dict:
        """Propose a child from a trend in reviewed cases. Never change the selection."""
        from .skill_outcomes import _reports
        from .skill_statistics import _StudySnapshot

        if not isinstance(version_ref, str) or (
            trigger_run_id is not None and not isinstance(trigger_run_id, str)
        ):
            raise ResearchGitError("expected an exact skill version ID")
        with _repository_lock(self.repo.path):
            snapshot = _StudySnapshot(self.repo)
            parent = snapshot.version(version_ref)["payload"]
            state = snapshot.verify(parent["skill_id"])

            def require_trigger(revision):
                if trigger_run_id is None:
                    return
                if (
                    state["current_ref"] != version_ref
                    or not state["operating_available"]
                    or not any(
                        snapshot.get(ref)["payload"]["observation"]["run_id"]
                        == trigger_run_id
                        for ref in revision["observation_refs"]
                    )
                ):
                    raise ResearchGitError(
                        "workflow did not trigger this scientific revision"
                    )

            for version in state["versions"]:
                if (
                    version["parent_ref"] == version_ref
                    and version.get("improvement", {}).get("method") == SCIENCE_REVISION
                ):
                    require_trigger(version["improvement"])
                    ref = version["version_ref"]
                    snapshot.read(ref, state)
                    return {
                        **_summary(state, ref),
                        "event": "version",
                        "event_ref": ref,
                        "commit": None,
                    }
            if (
                not state["operating_available"]
                or state["current_ref"] != version_ref
                or state["versions"][-1]["version_ref"] != version_ref
            ):
                raise ResearchGitError(
                    "revision requires the latest selected and available version"
                )
            if state["remaining_events"] - state["reserved_events"] < 6:
                raise ResearchGitError(
                    "insufficient skill history capacity for a revision"
                )
            report = _reports(snapshot, [version_ref])[version_ref]
            derived = revise_outcomes(snapshot, version_ref, report)
            require_trigger(derived["improvement"])
            # Check re-playability against the immutable inputs before publishing
            # the object. A live-only registry, for example, is not sufficient.
            replayed = replay_outcomes(
                snapshot,
                {"parent_ref": version_ref, "improvement": derived["improvement"]},
                state["versions"][-1]["observations"],
            )
            if derived != replayed:
                raise ResearchGitError("scientific revision cannot be reproduced")
            return self._append_revision(snapshot, state, version_ref, derived, commit)

    def revise_from_audit(
        self,
        version_ref: str,
        *,
        receipt: str | Path,
        receipt_hash: str,
        fixes: Sequence[str] | None = None,
        commit: bool = True,
    ) -> dict:
        """Append a candidate from the selected arm of a pinned private metric audit."""
        from .skill_audit_holdout import training_report

        with _repository_lock(self.repo.path):
            snapshot = _Snapshot(self.repo)
            parent = snapshot.version(version_ref)["payload"]
            state = snapshot.verify(parent["skill_id"])
            versions = state["versions"]
            siblings = [
                v
                for v in versions
                if v["parent_ref"] == version_ref
                and v.get("improvement", {}).get("method") == AUDIT_REVISION
            ]
            if not state["operating_available"] or state["current_ref"] != version_ref:
                raise ResearchGitError(
                    "audit revision requires the selected available parent"
                )
            report = training_report(
                self.repo,
                version_ref,
                receipt,
                receipt_hash,
                siblings[0]["improvement"]["checkpoint_commit"] if siblings else None,
            )
            change = audit_change(report, fixes=fixes)
            for existing in siblings:
                previous = existing["improvement"]
                if change != {**previous, "fixes": change["fixes"]}:
                    raise ResearchGitError(
                        "a different audit already produced this child"
                    )
                if change != previous:
                    continue
                ref = existing["version_ref"]
                snapshot.read(ref, state)
                return {
                    **_summary(state, ref),
                    "event": "version",
                    "event_ref": ref,
                    "commit": None,
                }
            if (
                versions[-1]["version_ref"] != version_ref
                and versions[-1] not in siblings
            ) or state["remaining_events"] - state["reserved_events"] < 6:
                raise ResearchGitError(
                    "expected the latest selected parent and capacity for a revision"
                )
            derived = revise_audit(snapshot, version_ref, change)
            return self._append_revision(snapshot, state, version_ref, derived, commit)

    def audit_holdout(
        self,
        version_ref: str,
        *,
        training_receipt: str | Path,
        study: ResearchRepository,
        attempt_ref: str,
        responder: Responder,
        responder_id: str,
        out: str | Path,
        blocks: int = 8,
        match_receipt: str | Path | None = None,
        match_receipt_hash: str | None = None,
    ) -> dict:
        """Compare a revision against its selected parent on a disjoint study."""
        from .skill_audit_holdout import evaluate

        return evaluate(
            self.repo,
            version_ref,
            training_receipt,
            study,
            attempt_ref,
            responder,
            responder_id,
            out,
            blocks,
            match_receipt=match_receipt,
            match_receipt_hash=match_receipt_hash,
        )

    def replay_audit_holdout(
        self,
        *,
        training_receipt: str | Path,
        study: ResearchRepository,
        receipt: str | Path,
        receipt_hash: str,
    ) -> dict:
        """Re-verify both experiments, the candidate recipe and the private holdout."""
        from .skill_audit_holdout import replay

        return replay(self.repo, training_receipt, study, receipt, receipt_hash)

    def audit_rounds(
        self,
        version_ref: str,
        *,
        training_receipt: str | Path,
        rounds: Sequence[tuple[ResearchRepository, str | Path, str]],
        min_rounds: int = 3,
    ) -> dict:
        """Replay pinned, disjoint holdouts. Each study receives one vote."""
        from .skill_audit_rounds import review

        return review(self.repo, version_ref, training_receipt, rounds, min_rounds)

    def audit_competition(
        self,
        *,
        training_receipt: str | Path,
        responder_id: str,
        entries: Sequence[tuple[str, str, ResearchRepository, str | Path, str]],
        min_rounds: int = 3,
    ) -> dict:
        """Replay paired candidate comparisons across declared study domains."""
        from .skill_competition import compete

        return compete(self.repo, training_receipt, responder_id, entries, min_rounds)

    def causal(
        self,
        version_ref: str,
        *,
        attempt_ref: str,
        responder: Responder,
        responder_id: str,
        out: str | Path,
        blocks: int = 4,
        task: str = "prediction-choice",
        auto_revise_audit: bool = False,
    ) -> dict:
        """Run paired calls, optionally recording one audited child after scoring."""
        from .skill_causal import evaluate_skill_causal
        from .skill_metric_audit import ERRORS

        if type(auto_revise_audit) is not bool or (
            auto_revise_audit and task != "metric-audit"
        ):
            raise ResearchGitError(
                "automatic audit revision requires task metric-audit"
            )
        if auto_revise_audit and Path(out).resolve().is_relative_to(
            self.repo.path.resolve()
        ):
            raise ResearchGitError(
                "keep the private auto-revision receipt outside the study"
            )
        report = evaluate_skill_causal(
            self.repo,
            version_ref,
            attempt_ref=attempt_ref,
            responder=responder,
            responder_id=responder_id,
            out=out,
            blocks=blocks,
            task=task,
        )
        if not auto_revise_audit:
            return report
        if report["status"] != "completed":
            revision = {"status": "skipped", "reason": "incomplete_audit"}
        elif not any(report["audit"]["skill"][key] for key in ERRORS):
            revision = {"status": "skipped", "reason": "no_treatment_errors"}
        else:
            try:
                revision = self.revise_from_audit(
                    version_ref, receipt=out, receipt_hash=report["receipt_hash"]
                )
            except ResearchGitError:
                # Keep the scored receipt usable even if concurrent changes prevent appending.
                revision = {"status": "blocked", "reason": "revision_not_recorded"}
        return {**report, "revision": revision}

    def replay_causal(self, *, receipt: str | Path, receipt_hash: str) -> dict:
        """Verify a private causal receipt without invoking a model."""
        from .skill_causal import replay_skill_causal

        return replay_skill_causal(
            self.repo, receipt=receipt, receipt_hash=receipt_hash
        )

    def outcomes(self, version_ref: str) -> dict:
        """Audit longitudinal research signals associated with this exact version."""
        from .skill_outcomes import skill_outcomes

        return skill_outcomes(self.repo, version_ref)

    def reflect(self, version_ref: str, *, run_id: str) -> dict:
        """Trace scientific findings to the activated version and verified targets."""
        from .skill_reflection import reflect_skill

        return reflect_skill(self.repo, version_ref, run_id=run_id)

    def dependencies(
        self, *, domain: str, studies: Mapping[str, Sequence[str]] | None = None
    ) -> dict:
        """Suggest role-specific prerequisites from verified control runs."""
        from .skill_learning import learn_skill_dependencies

        return learn_skill_dependencies(self.repo, domain=domain, studies=studies)

    def statistics(self, *, studies: Mapping[str, Sequence[str]]) -> dict:
        """Summarize paired omissions across unique cases and exact versions."""
        from .skill_statistics import aggregate_skill_contributions

        return aggregate_skill_contributions(self.repo, studies=studies)

    def contribution(self, *, full_run: str, ablated_runs: Sequence[str]) -> dict:
        """Compare a composition with its recorded leave-one-out controls."""
        from .skill_contribution import evaluate_skill_contribution

        return evaluate_skill_contribution(
            self.repo, full_run=full_run, ablated_runs=ablated_runs
        )

    def evaluate(
        self,
        version_ref: str,
        *,
        baseline_run: str,
        trial_run: str,
        split: str,
        evaluator_id: str,
        commit: bool = True,
    ) -> dict:
        with _repository_lock(self.repo.path):
            snapshot = _Snapshot(self.repo)
            item = snapshot.version(version_ref)
            row = item["payload"]
            state = snapshot.verify(row["skill_id"])
            if state["pending_runs"]:
                raise ResearchGitError(
                    "replay pending skill observations before evaluation"
                )
            snapshot.read(version_ref, state)
            evaluation = evaluate_skill_pair(
                snapshot,
                item,
                baseline_run=baseline_run,
                trial_run=trial_run,
                split=split,
                evaluator_id=evaluator_id,
            )
            return self._append(
                snapshot,
                row["skill_id"],
                row["domain"],
                "evaluation",
                {"version_ref": version_ref, "evaluation": evaluation},
                actor_id=evaluator_id,
                commit=commit,
            )

    def observe(
        self,
        version_ref: str,
        *,
        run_id: str,
        commit: bool = True,
        auto_rollback: bool = False,
    ) -> dict:
        """Record one operating run, optionally recovering from this exact retirement."""
        if type(auto_rollback) is not bool or (auto_rollback and commit is not True):
            raise ResearchGitError("automatic rollback requires committed observations")
        with _repository_lock(self.repo.path):
            observed = self._observe_locked(version_ref, run_id, commit)
            if not auto_rollback:
                return observed
            from .skill_rollback import after_observation

            return after_observation(self, observed)

    def _observe_locked(self, version_ref: str, run_id: str, commit: bool) -> dict:
        snapshot = _Snapshot(self.repo)
        row = snapshot.version(version_ref)["payload"]
        state = snapshot.verify(row["skill_id"])
        version = next(v for v in state["versions"] if v["version_ref"] == version_ref)
        for previous in version["observations"]:
            if previous["run_id"] == run_id:
                return {
                    **_summary(state, version_ref),
                    "event": "observation",
                    "event_ref": previous["observation_ref"],
                    "commit": None,
                    "outcome": previous["outcome"],
                    "reason_code": previous["reason_code"],
                }
        if state["current_ref"] != version_ref:
            raise ResearchGitError("skill observation requires the current selection")
        if not state["pending_order_known"]:
            raise ResearchGitError(
                "ambiguous observation order, restore the original receipts"
            )
        if state["pending_runs"] and state["pending_runs"][0] != run_id:
            raise ResearchGitError(
                "replay the earliest pending skill observation first"
            )
        selection = state["selection_ref"]
        observed = snapshot.measure(version_ref, selection, run_id)
        return self._append(
            snapshot,
            row["skill_id"],
            row["domain"],
            "observation",
            {
                "version_ref": version_ref,
                "selection_ref": selection,
                "policy": "xscientist.skill-health.v1",
                "observation": observed,
            },
            actor_id=_MONITOR,
            commit=commit,
        )

    def auto_rollback(self, version_ref: str, *, apply: bool = False) -> dict:
        """Preview or commit recovery after verified sustained worker failures."""
        from .skill_rollback import recover

        return recover(self, version_ref, apply)

    def decide(
        self,
        event: str,
        version_ref: str,
        *,
        actor_id: str,
        reason_code: str,
        commit: bool = True,
    ) -> dict:
        if event not in REASON_CODES or reason_code not in REASON_CODES[event]:
            raise ResearchGitError("invalid skill decision or reason")
        with _repository_lock(self.repo.path):
            snapshot = _Snapshot(self.repo)
            row = snapshot.version(version_ref)["payload"]
            state = snapshot.verify(row["skill_id"])
            if event != "retire":
                if state["pending_runs"] or state["remaining_events"] <= 2:
                    raise ResearchGitError(
                        "skill selection requires observation capacity and no pending runs"
                    )
                snapshot.read(version_ref, state)
            return self._append(
                snapshot,
                row["skill_id"],
                row["domain"],
                event,
                {"version_ref": version_ref, "reason_code": reason_code},
                actor_id=actor_id,
                commit=commit,
            )

    def history(self, skill_id: str) -> dict:
        with _repository_read_lock(self.repo.path):
            snapshot = _Snapshot(self.repo)
            state = snapshot.verify(skill_id)
            events = {e["object_id"]: e for e in snapshot.groups[skill_id]}
            for version in state["versions"]:
                payload = events[version["version_ref"]]["payload"]
                if "induction" in payload:
                    version["induction"] = payload["induction"]
                for field in ("step_refs", "action_refs", "run_snapshot_hash"):
                    version[field] = payload[field]
                for evaluation in version["evaluations"]:
                    evaluation.update(
                        events[evaluation["evaluation_ref"]]["payload"]["evaluation"]
                    )
            for decision in state["decisions"]:
                decision["actor_id"] = events[decision["event_ref"]]["actor"][
                    "actor_id"
                ]
            return state

    def retrieve(
        self,
        *,
        task: str,
        domain: str,
        role: str = "inspector",
        limit: int = 3,
        budget_tokens: int = 1536,
        learn_dependencies: bool = False,
        rank_by_outcomes: bool = False,
        skill_requires: Mapping[str, Sequence[str]] | None = None,
        query_vector: Sequence[float] | None = None,
        skill_vectors: Mapping[str, Sequence[float]] | None = None,
    ) -> dict:
        """Return complete verified templates and host-only match explanations."""
        return self._retrieve_roles(
            task,
            domain,
            (role,),
            limit,
            budget_tokens,
            skill_requires=skill_requires,
            learn_dependencies=learn_dependencies,
            rank_by_outcomes=rank_by_outcomes,
            query_vector=query_vector,
            skill_vectors=skill_vectors,
        )[role]

    def _retrieve_roles(
        self,
        task: str,
        domain: str,
        roles: Sequence[str],
        limit: int,
        budget_tokens: int,
        *,
        exclude_targets: Sequence[str] = (),
        learn_dependencies: bool = False,
        rank_by_outcomes: bool = False,
        skill_requires: Mapping[str, Sequence[str]] | None = None,
        query_vector: Sequence[float] | None = None,
        skill_vectors: Mapping[str, Sequence[float]] | None = None,
    ) -> dict:
        from .skill_retrieval import _compose

        if type(rank_by_outcomes) is not bool:
            raise ResearchGitError("expected a boolean outcome ranking flag")

        if type(learn_dependencies) is not bool:
            raise ResearchGitError("expected a boolean dependency learning flag")
        if skill_requires is not None and not isinstance(skill_requires, Mapping):
            raise ResearchGitError("expected a bounded skill dependency graph")
        with _repository_read_lock(self.repo.path):
            if learn_dependencies or rank_by_outcomes:
                from .skill_learning import _learn_snapshot
                from .skill_statistics import _StudySnapshot

                snapshot = _StudySnapshot(self.repo)
            else:
                snapshot = _Snapshot(self.repo)
            candidates, pins = snapshot.available_skills(domain)
            learning = (
                _learn_snapshot(snapshot, domain, set(pins))
                if learn_dependencies
                else None
            )
            reports = None
            if rank_by_outcomes:
                from .skill_outcomes import _reports

                reports = _reports(
                    snapshot, list(pins), exclude_targets=exclude_targets
                )
            results = {}
            for role in roles:
                edges = skill_requires
                if learning and role in learning["role_requires"]:
                    edges = {
                        **learning["role_requires"][role],
                        **(skill_requires or {}),
                    }
                result = _compose(
                    candidates,
                    reports=reports,
                    task=task,
                    domain=domain,
                    role=role,
                    limit=limit,
                    budget_tokens=budget_tokens,
                    requires=edges,
                    query_vector=query_vector,
                    skill_vectors=skill_vectors,
                )
                if reports is not None:
                    result["outcome_hash"] = canonical_content_hash(
                        {key: row["signal_hash"] for key, row in reports.items()}
                    )
                if learning:
                    result["dependency_hash"] = learning["report_hash"]
                for match in result["matches"]:
                    match["selection_ref"] = pins[match["version_ref"]]
                results[role] = result
            return results

    def _previous_stops(self, refs: set[str]) -> list[str]:
        """Link each activation to its predecessor while holding the stop write lock."""
        snapshot = _Snapshot(self.repo)
        for ref in refs:
            name = snapshot.version(ref)["payload"]["skill_id"]
            state = reduce_skill_history(snapshot.groups[name])
            if state["current_ref"] == ref:
                snapshot.check_coverage(state)
        return sorted(set(snapshot._last_stop.values()))

    def _verify_pins(self, matches: list[dict], *, starting: bool = False) -> None:
        """Recheck all pins against the same locked snapshot before dispatch."""
        with _repository_read_lock(self.repo.path):
            snapshot = _Snapshot(self.repo)
            for match in matches:
                state = snapshot.verify(match["skill_id"])
                if (
                    not state["operating_available"]
                    or state["current_ref"] != match["version_ref"]
                    or state["selection_ref"] != match["selection_ref"]
                ):
                    raise ResearchGitError("skill selection changed during review")
                if (
                    starting
                    and state["remaining_events"] <= 1 + state["reserved_events"]
                ):
                    raise ResearchGitError(
                        "no observation capacity for another skill workflow"
                    )
                snapshot.read(match["version_ref"], state)

    def list_skills(self, *, domain: str | None = None) -> dict:
        with _repository_read_lock(self.repo.path):
            snapshot = _Snapshot(self.repo)
            skills = []
            for name, events in sorted(snapshot.groups.items()):
                if domain is not None and events[0]["payload"]["domain"] != domain:
                    continue
                state = snapshot.verify(name)
                latest = state["versions"][-1]
                skills.append(
                    {
                        "skill_id": name,
                        "domain": state["domain"],
                        "current_ref": state["current_ref"],
                        "operating_available": state["operating_available"],
                        "pending_runs": state["pending_runs"],
                        "remaining_events": state["remaining_events"],
                        "latest_ref": latest["version_ref"],
                        "latest_status": latest["status"],
                        "version_count": len(state["versions"]),
                    }
                )
            return {"skills": skills}

    def show(self, version_ref: str) -> dict:
        with _repository_read_lock(self.repo.path):
            snapshot = _Snapshot(self.repo)
            skill = snapshot.version(version_ref)["payload"]["skill_id"]
            return snapshot.read(version_ref, snapshot.verify(skill))

    def diff(self, left_ref: str, right_ref: str) -> dict:
        with _repository_read_lock(self.repo.path):
            snapshot = _Snapshot(self.repo)
            skill = snapshot.version(left_ref)["payload"]["skill_id"]
            state = snapshot.verify(skill)
            left = snapshot.read(left_ref, state)
            right = snapshot.read(right_ref, state)
            return {
                "skill_id": skill,
                "left_ref": left_ref,
                "right_ref": right_ref,
                "diff": "".join(
                    difflib.unified_diff(
                        left["markdown"].splitlines(True),
                        right["markdown"].splitlines(True),
                        f"{left_ref}/SKILL.md",
                        f"{right_ref}/SKILL.md",
                    )
                ),
            }

    def export(self, skill_id: str, *, version_ref: str | None = None) -> dict:
        with _repository_read_lock(self.repo.path):
            snapshot = _Snapshot(self.repo)
            state = snapshot.verify(skill_id)
            current = state["current_ref"]
            if not state["operating_available"] or (
                version_ref is not None and current != version_ref
            ):
                raise ResearchGitError("no matching selected skill version")
            return snapshot.read(current, state)
