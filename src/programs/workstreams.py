"""M5 — Workstream persistence and Architect-arm binding.

A Workstream is a durable logical binding between M4 research groups and the
Seats / Tasks / Attempts created by a successful Architect arm. It is not a
scheduler, task system, runtime, or agent.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any, Mapping

from programs.attempts import (
    TERMINAL_ATTEMPT_STATUSES,
    AttemptStore,
)
from programs.events import ProgramEventStore
from programs.json_io import atomic_write_json, read_json_object
from programs.store import ProgramError, ProgramStore

CONTRACT_VERSION = 1
WORKSTREAM_KIND = "research_workstream"
BINDING_KIND = "workstream_binding_journal"
BINDING_SCHEMA_VERSION = 1

_PROGRAM = re.compile(r"^prog-[a-z0-9]{8,32}\Z")
_WS = re.compile(r"^ws-[a-z0-9]{8,32}\Z")
_PLAN = re.compile(r"^aplan-[a-z0-9]{8,32}\Z")
_STRAT = re.compile(r"^strat-[a-z0-9]{8,32}\Z")
_HYP = re.compile(r"^hyp-[a-z0-9]{8,32}\Z")
_SEAT = re.compile(r"^seat-[a-z0-9]{8,32}\Z")
_TASK = re.compile(r"^task-[a-z0-9]{8,32}\Z")
_ATTEMPT = re.compile(r"^att-[a-z0-9]{8,32}\Z")

WORKSTREAM_STATUSES = frozenset(
    {
        "planned",
        "armed",
        "running",
        "reconcile_pending",
        "closed",
        "abandoned",
    }
)
# Attempt statuses that mean research has genuinely started (not merely queued).
_ACTIVE_ATTEMPT_STATUSES = frozenset({"starting", "running", "cancel_requested"})

BINDING_STATUSES = frozenset(
    {"prepared", "binding", "failed_retryable", "completed"}
)

_CLOSE_FROM = frozenset({"armed", "running", "reconcile_pending"})
_ABANDON_FROM = frozenset({"planned", "armed", "running", "reconcile_pending"})


def deterministic_event_id(*parts: str) -> str:
    digest = hashlib.sha256(":".join(parts).encode("utf-8")).hexdigest()[:16]
    return f"pevt-{digest}"


def deterministic_workstream_id(*, plan_id: str, group_ref: str) -> str:
    digest = hashlib.sha256(f"{plan_id}:{group_ref}".encode("utf-8")).hexdigest()[:16]
    return f"ws-{digest}"


def arm_operation_id(*, plan_id: str, executed_round: int) -> str:
    digest = hashlib.sha256(
        f"{plan_id}:r{int(executed_round)}".encode("utf-8")
    ).hexdigest()[:16]
    return f"arm-{digest}"


def _now() -> str:
    import time

    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class WorkstreamStore:
    """Program-scoped Workstream persistence and arm-binding recovery."""

    def __init__(
        self,
        programs: ProgramStore,
        *,
        architect: Any | None = None,
        attempts: AttemptStore | None = None,
        strategy_reader: Any | None = None,
    ) -> None:
        self.programs = programs
        self.root = self.programs.root / "workstreams"
        self.root.mkdir(parents=True, exist_ok=True)
        self.events = ProgramEventStore(self.programs)
        self._architect = architect
        self._attempts = attempts
        self._strategy_reader = strategy_reader

    def bind_architect(self, architect: Any) -> None:
        self._architect = architect

    def bind_attempts(self, attempts: AttemptStore) -> None:
        self._attempts = attempts

    def bind_strategy_reader(self, reader: Any) -> None:
        self._strategy_reader = reader


    def list_workstreams(
        self,
        program_id: str,
        *,
        status: str | None = None,
        plan_id: str | None = None,
        strategy_proposal_id: str | None = None,
        hypothesis_id: str | None = None,
        refresh: bool = False,
        limit: int = 100,
    ) -> dict[str, Any]:
        self._require_program(program_id)
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1 or limit > 500:
            raise ProgramError(
                "invalid_request", "limit must be an integer 1..500", fields=["limit"]
            )
        with self.programs._lock:
            rows = self._list_unlocked(program_id)
        if refresh:
            refreshed: list[dict[str, Any]] = []
            for row in rows:
                try:
                    refreshed.append(
                        self.refresh_status(program_id, row["workstream_id"])
                    )
                except ProgramError:
                    refreshed.append(row)
            rows = refreshed
        filtered = []
        for row in rows:
            if status and row.get("status") != status:
                continue
            if plan_id and row.get("plan_id") != plan_id:
                continue
            if strategy_proposal_id and row.get("strategy_proposal_id") != strategy_proposal_id:
                continue
            if hypothesis_id and hypothesis_id not in (row.get("hypothesis_ids") or []):
                continue
            filtered.append(_public_summary(row))
        filtered = filtered[:limit]
        return {
            "program_id": program_id,
            "workstreams": filtered,
            "count": len(filtered),
        }

    def get_workstream(
        self,
        program_id: str,
        workstream_id: str,
        *,
        refresh: bool = True,
    ) -> dict[str, Any]:
        self._require_program(program_id)
        if _WS.fullmatch(workstream_id) is None:
            raise ProgramError(
                "unknown_workstream",
                "workstream id is invalid",
                fields=["workstream_id"],
            )
        if refresh:
            return self.refresh_status(program_id, workstream_id)
        with self.programs._lock:
            body = self._read_workstream_unlocked(program_id, workstream_id)
            if body is None:
                raise ProgramError(
                    "unknown_workstream",
                    "workstream was not found",
                    fields=["workstream_id"],
                )
            return _public_workstream(body)

    def close_workstream(
        self,
        program_id: str,
        workstream_id: str,
        *,
        actor: str = "operator.local",
        rationale: str | None = None,
    ) -> dict[str, Any]:
        return self._transition_explicit(
            program_id,
            workstream_id,
            target="closed",
            actor=actor,
            rationale=rationale,
            allowed_from=_CLOSE_FROM,
            event_type="workstream_closed",
        )

    def abandon_workstream(
        self,
        program_id: str,
        workstream_id: str,
        *,
        actor: str = "operator.local",
        rationale: str,
    ) -> dict[str, Any]:
        if not isinstance(rationale, str) or not rationale.strip():
            raise ProgramError(
                "invalid_request",
                "abandon requires an explicit rationale",
                fields=["rationale"],
            )
        return self._transition_explicit(
            program_id,
            workstream_id,
            target="abandoned",
            actor=actor,
            rationale=rationale.strip()[:4000],
            allowed_from=_ABANDON_FROM,
            event_type="workstream_abandoned",
        )

    def refresh_status(self, program_id: str, workstream_id: str) -> dict[str, Any]:
        """Derive Workstream status from authoritative Attempt records."""
        self._require_program(program_id)
        with self.programs._lock:
            body = self._read_workstream_unlocked(program_id, workstream_id)
            if body is None:
                raise ProgramError(
                    "unknown_workstream",
                    "workstream was not found",
                    fields=["workstream_id"],
                )
            if body.get("status") in {"closed", "abandoned"}:
                body["last_reconciled_at"] = _now()
                self._write_workstream_unlocked(program_id, body)
                return _public_workstream(body)

            attempt_ids = [
                ref["id"]
                for ref in (body.get("execution_refs") or [])
                if isinstance(ref, Mapping)
                and ref.get("kind") == "attempt"
                and isinstance(ref.get("id"), str)
            ]
            statuses: list[str] = []
            missing: list[str] = []
            if attempt_ids and self._attempts is not None:
                for aid in attempt_ids:
                    try:
                        row = self._attempts._read_attempt_unlocked(aid)  # noqa: SLF001
                    except ProgramError:
                        missing.append(aid)
                        continue
                    if row.get("program_id") != program_id:
                        missing.append(aid)
                        continue
                    statuses.append(str(row.get("status") or "queued"))
            elif attempt_ids and self._attempts is None:
                # Cannot refresh without AttemptStore — leave status, mark time.
                body["last_reconciled_at"] = _now()
                body["status_reason"] = "attempt_store_unavailable"
                self._write_workstream_unlocked(program_id, body)
                out = _public_workstream(body)
                out["binding_integrity"] = "degraded_missing_attempt_store"
                return out

            previous = str(body.get("status") or "armed")
            derived = _derive_status(
                previous,
                attempt_statuses=statuses,
                missing=missing,
                has_attempt_refs=bool(attempt_ids),
            )
            now = _now()
            body["last_reconciled_at"] = now
            if missing:
                body["status_reason"] = "missing_attempt_refs:" + ",".join(missing[:8])
            elif derived != previous and derived in {"running", "reconcile_pending", "armed"}:
                body["status"] = derived
                body["status_reason"] = f"derived_from_attempts:{derived}"
                body["updated_at"] = now
                self._write_workstream_unlocked(program_id, body)
                event_type = {
                    "running": "workstream_running",
                    "reconcile_pending": "workstream_reconcile_pending",
                    "armed": "workstream_armed",
                }.get(derived)
                if event_type and derived != previous:
                    self.events.append_with_event_id_unlocked(
                        program_id,
                        event_type,
                        event_id=deterministic_event_id(
                            body["workstream_id"], event_type, derived
                        ),
                        payload={
                            "workstream_id": body["workstream_id"],
                            "plan_id": body.get("plan_id"),
                            "strategy_proposal_id": body.get("strategy_proposal_id"),
                            "from_status": previous,
                            "to_status": derived,
                            "attempt_statuses": statuses,
                            "source": "attempt_lifecycle_refresh",
                        },
                    )
            else:
                self._write_workstream_unlocked(program_id, body)

            out = _public_workstream(body)
            if missing:
                out["binding_integrity"] = "degraded_missing_attempts"
            else:
                out["binding_integrity"] = "ok"
            out["status_freshness"] = "refreshed_from_attempts"
            return out

    def bind_after_successful_arm(
        self,
        program_id: str,
        *,
        plan_id: str,
        spawned: list[Mapping[str, Any]] | None = None,
        recover: bool = False,
    ) -> dict[str, Any]:
        """Bind Workstreams after a successful Architect arm (idempotent).

        Skips operator/O1 plans without M4 ``strategy_proposal_id`` provenance.
        Never re-arms, never creates Seats/Tasks/Attempts.
        """
        self._require_program(program_id)
        if _PLAN.fullmatch(plan_id) is None:
            raise ProgramError(
                "invalid_plan_id", "plan id is invalid", fields=["plan_id"]
            )
        if self._architect is None:
            raise ProgramError(
                "workstream_recovery_required",
                "ArchitectStore is required for workstream binding",
                fields=["architect"],
            )

        plan = self._architect.get_plan(program_id, plan_id)
        meta = dict(plan.get("metadata") or {})
        origin = meta.get("origin")
        strategy_proposal_id = meta.get("strategy_proposal_id")
        # M4 remains the primary provenance path; M9 is a narrow additive origin
        # that must supply strategy_group_bindings inline (no weakened M4 checks).
        if origin == "m4_research_strategy":
            if not isinstance(strategy_proposal_id, str):
                return {
                    "skipped": True,
                    "reason": "no_m4_provenance",
                    "plan_id": plan_id,
                    "workstreams": [],
                }
            m9_mode = False
        elif origin == "m9_adaptive_replanning":
            m9_mode = True
        else:
            return {
                "skipped": True,
                "reason": "no_m4_provenance",
                "plan_id": plan_id,
                "workstreams": [],
            }

        spawned_rows = list(spawned) if spawned is not None else list(plan.get("spawned") or [])
        if not spawned_rows:
            # Try session last_execution
            session = self._architect.get_session(program_id)
            last = session.get("last_execution") if isinstance(session, dict) else None
            if isinstance(last, dict) and last.get("plan_id") == plan_id:
                spawned_rows = list(last.get("spawned") or [])
        if plan.get("status") != "executed" and not spawned_rows:
            raise ProgramError(
                "workstream_not_armed",
                "plan must be successfully armed before workstream binding",
                fields=["status"],
            )
        if not spawned_rows:
            raise ProgramError(
                "arm_recovery_required",
                "armed plan has no spawned execution units to bind",
                fields=["spawned"],
            )

        # Incomplete seat/task creation → refuse successful binding.
        for item in spawned_rows:
            if not isinstance(item.get("seat_id"), str) or not isinstance(
                item.get("task_id"), str
            ):
                raise ProgramError(
                    "workstream_binding_incomplete",
                    "spawned units missing seat_id or task_id",
                    fields=["spawned"],
                )

        if m9_mode:
            proposal = {
                "program_id": program_id,
                "architect_plan_id": plan_id,
                "strategy": "C",
                "strategy_group_bindings": list(meta.get("strategy_group_bindings") or []),
            }
        else:
            proposal = self._load_strategy_proposal(program_id, strategy_proposal_id)
            if proposal.get("program_id") != program_id:
                raise ProgramError(
                    "stale_workstream_binding",
                    "strategy proposal program mismatch",
                    fields=["strategy_proposal_id"],
                )
            if proposal.get("architect_plan_id") not in {None, plan_id}:
                if proposal.get("architect_plan_id") != plan_id:
                    raise ProgramError(
                        "workstream_binding_conflict",
                        "strategy proposal linked to a different plan",
                        fields=["architect_plan_id"],
                    )

        bindings_spec = _resolve_group_bindings(meta, proposal, spawned_rows)
        if not bindings_spec:
            if proposal.get("strategy") == "A":
                return {
                    "skipped": True,
                    "reason": "strategy_a",
                    "plan_id": plan_id,
                    "workstreams": [],
                }
            raise ProgramError(
                "workstream_binding_incomplete",
                "no strategy_group_bindings available for M4 plan",
                fields=["strategy_group_bindings"],
            )

        executed_round = int(plan.get("executed_round") or plan.get("round") or 1)
        op_id = arm_operation_id(plan_id=plan_id, executed_round=executed_round)

        with self.programs._lock:
            journal = self._read_binding_unlocked(program_id, op_id)
            if journal is not None and journal.get("status") == "completed":
                workstreams = []
                for ws_id in journal.get("workstream_ids") or []:
                    row = self._read_workstream_unlocked(program_id, ws_id)
                    if row is None:
                        raise ProgramError(
                            "corrupt_workstream",
                            "completed binding journal references missing workstream",
                            fields=["workstream_id"],
                        )
                    workstreams.append(_public_workstream(row))
                return {
                    "skipped": False,
                    "recovered": recover,
                    "binding_operation_id": op_id,
                    "status": "completed",
                    "plan_id": plan_id,
                    "strategy_proposal_id": strategy_proposal_id,
                    "workstreams": workstreams,
                }

            planned = self._plan_binding_unlocked(
                program_id=program_id,
                plan=plan,
                proposal=proposal,
                bindings_spec=bindings_spec,
                spawned_rows=spawned_rows,
                op_id=op_id,
                existing=journal,
            )
            self._write_binding_unlocked(program_id, planned)

        # Persist workstreams (may span multiple writes — journal recovers).
        return self._execute_binding(program_id, op_id, recover=recover)

    def recover_binding(self, program_id: str, plan_id: str) -> dict[str, Any]:
        """Resume binding for an already-armed M4 plan without re-arming."""
        return self.bind_after_successful_arm(
            program_id, plan_id=plan_id, spawned=None, recover=True
        )

    def link_prepared_attempt(
        self,
        program_id: str,
        workstream_id: str,
        *,
        attempt_id: str,
        task_id: str,
        seat_id: str | None = None,
    ) -> dict[str, Any]:
        """Attach a prepared Attempt ref without changing Workstream lifecycle.

        E1: preparation must not transition armed → running. Running is driven
        only by authoritative Attempt status transitions via refresh/notify.
        """
        self._require_program(program_id)
        if _WS.fullmatch(workstream_id) is None:
            raise ProgramError(
                "invalid_workstream_id",
                "workstream id is invalid",
                fields=["workstream_id"],
            )
        if _ATTEMPT.fullmatch(attempt_id) is None:
            raise ProgramError(
                "invalid_attempt_id",
                "attempt id is invalid",
                fields=["attempt_id"],
            )
        if _TASK.fullmatch(task_id) is None:
            raise ProgramError(
                "invalid_task_id", "task id is invalid", fields=["task_id"]
            )
        with self.programs._lock:
            body = self._read_workstream_unlocked(program_id, workstream_id)
            if body is None or body.get("program_id") != program_id:
                raise ProgramError(
                    "unknown_workstream",
                    "workstream was not found",
                    fields=["workstream_id"],
                )
            if body.get("status") in {"closed", "abandoned"}:
                raise ProgramError(
                    "invalid_workstream_status",
                    "cannot link Attempts to a closed or abandoned workstream",
                    fields=["status"],
                )
            if task_id not in (body.get("task_ids") or []):
                raise ProgramError(
                    "workstream_task_mismatch",
                    "task is not bound to this workstream",
                    fields=["task_id"],
                )
            if seat_id is not None and seat_id not in (body.get("seat_ids") or []):
                raise ProgramError(
                    "workstream_seat_mismatch",
                    "seat is not bound to this workstream",
                    fields=["seat_id"],
                )
            refs = list(body.get("execution_refs") or [])
            already = any(
                isinstance(ref, Mapping)
                and ref.get("kind") == "attempt"
                and ref.get("id") == attempt_id
                for ref in refs
            )
            if not already:
                refs.append({"kind": "attempt", "id": attempt_id})
                body["execution_refs"] = refs
                body["updated_at"] = _now()
                # Preserve lifecycle: linking a queued Attempt must not run.
                self._write_workstream_unlocked(program_id, body)
            return _public_workstream(body)

    def notify_attempt_status(
        self,
        program_id: str,
        attempt_id: str,
    ) -> list[dict[str, Any]]:
        """Best-effort refresh for Workstreams referencing ``attempt_id``."""
        updated: list[dict[str, Any]] = []
        with self.programs._lock:
            rows = self._list_unlocked(program_id)
            targets = [
                row["workstream_id"]
                for row in rows
                if any(
                    isinstance(ref, Mapping)
                    and ref.get("kind") == "attempt"
                    and ref.get("id") == attempt_id
                    for ref in (row.get("execution_refs") or [])
                )
            ]
        for ws_id in targets:
            try:
                updated.append(self.refresh_status(program_id, ws_id))
            except ProgramError:
                continue
        return updated


    def _plan_binding_unlocked(
        self,
        *,
        program_id: str,
        plan: Mapping[str, Any],
        proposal: Mapping[str, Any],
        bindings_spec: list[dict[str, Any]],
        spawned_rows: list[Mapping[str, Any]],
        op_id: str,
        existing: dict[str, Any] | None,
    ) -> dict[str, Any]:
        plan_id = str(plan["plan_id"])
        strategy_proposal_id = str(
            (plan.get("metadata") or {}).get("strategy_proposal_id")
        )
        portfolio_id = proposal.get("portfolio_id") or (plan.get("metadata") or {}).get(
            "portfolio_id"
        )
        portfolio_version = proposal.get("portfolio_version")
        if portfolio_version is None:
            portfolio_version = (plan.get("metadata") or {}).get("portfolio_version")

        workstream_ids: list[str] = []
        expected: list[dict[str, Any]] = []
        event_ids: dict[str, str] = {}

        for spec in bindings_spec:
            group_ref = str(spec["group_ref"])
            ws_id = deterministic_workstream_id(plan_id=plan_id, group_ref=group_ref)
            workstream_ids.append(ws_id)
            indexes = [int(i) for i in spec.get("intent_indexes") or []]
            seat_ids: list[str] = []
            task_ids: list[str] = []
            execution_refs: list[dict[str, str]] = []
            for idx in indexes:
                if idx < 0 or idx >= len(spawned_rows):
                    raise ProgramError(
                        "workstream_binding_conflict",
                        f"intent_index {idx} out of range for spawned units",
                        fields=["intent_indexes"],
                    )
                item = spawned_rows[idx]
                seat_ids.append(str(item["seat_id"]))
                task_ids.append(str(item["task_id"]))
                aid = item.get("attempt_id")
                if isinstance(aid, str) and _ATTEMPT.fullmatch(aid):
                    execution_refs.append({"kind": "attempt", "id": aid})

            # Shared seats may already appear; preserve unique order.
            seat_ids = _unique(seat_ids)
            task_ids = _unique(task_ids)
            execution_refs = _unique_refs(execution_refs)

            hyp_ids = [
                h
                for h in (spec.get("hypothesis_ids") or [])
                if isinstance(h, str) and _HYP.fullmatch(h)
            ]
            strategy_role = str(
                spec.get("strategy_role")
                or _default_strategy_role(str(proposal.get("strategy") or "C"))
            )
            event_ids[ws_id] = deterministic_event_id(ws_id, "workstream_armed", op_id)
            expected.append(
                {
                    "workstream_id": ws_id,
                    "group_ref": group_ref,
                    "hypothesis_ids": hyp_ids,
                    "strategy_role": strategy_role,
                    "seat_ids": seat_ids,
                    "task_ids": task_ids,
                    "execution_refs": execution_refs,
                    "intent_indexes": indexes,
                    "shared_intent_indexes": list(
                        spec.get("shared_intent_indexes") or []
                    ),
                    "persisted": False,
                    "event_emitted": False,
                }
            )

        if existing is not None:
            # Reuse preallocated IDs; refuse conflicts.
            if existing.get("plan_id") != plan_id:
                raise ProgramError(
                    "workstream_binding_conflict",
                    "binding journal plan_id conflict",
                    fields=["plan_id"],
                )
            if existing.get("strategy_proposal_id") != strategy_proposal_id:
                raise ProgramError(
                    "workstream_binding_conflict",
                    "binding journal strategy_proposal_id conflict",
                    fields=["strategy_proposal_id"],
                )
            prior_ids = list(existing.get("workstream_ids") or [])
            if prior_ids and prior_ids != workstream_ids:
                raise ProgramError(
                    "workstream_binding_conflict",
                    "preallocated workstream ids conflict with deterministic allocation",
                    fields=["workstream_ids"],
                )
            # Preserve per-workstream persisted flags.
            prior_expected = {
                row["workstream_id"]: row
                for row in (existing.get("expected") or [])
                if isinstance(row, Mapping) and row.get("workstream_id")
            }
            for row in expected:
                prior = prior_expected.get(row["workstream_id"])
                if prior:
                    row["persisted"] = bool(prior.get("persisted"))
                    row["event_emitted"] = bool(prior.get("event_emitted"))
                    # Conflict if core membership changed after partial persist.
                    if prior.get("persisted") and (
                        prior.get("hypothesis_ids") != row["hypothesis_ids"]
                        or prior.get("seat_ids") != row["seat_ids"]
                        or prior.get("task_ids") != row["task_ids"]
                    ):
                        raise ProgramError(
                            "workstream_binding_conflict",
                            "existing partial workstream binding conflicts with new plan",
                            fields=["workstream_id"],
                        )

        now = _now()
        return {
            "kind": BINDING_KIND,
            "schema_version": BINDING_SCHEMA_VERSION,
            "binding_operation_id": op_id,
            "arm_operation_id": op_id,
            "program_id": program_id,
            "plan_id": plan_id,
            "strategy_proposal_id": strategy_proposal_id,
            "portfolio_id": portfolio_id,
            "portfolio_version": portfolio_version,
            "executed_round": int(plan.get("executed_round") or plan.get("round") or 1),
            "workstream_ids": workstream_ids,
            "expected": expected,
            "event_ids": event_ids,
            "status": "prepared",
            "error": None,
            "created_at": (existing or {}).get("created_at") or now,
            "updated_at": now,
        }

    def _execute_binding(
        self, program_id: str, op_id: str, *, recover: bool = False
    ) -> dict[str, Any]:
        with self.programs._lock:
            journal = self._read_binding_unlocked(program_id, op_id)
            if journal is None:
                raise ProgramError(
                    "workstream_recovery_required",
                    "binding journal missing",
                    fields=["binding_operation_id"],
                )
            if journal.get("status") == "completed":
                return self._binding_result_unlocked(program_id, journal, recover=recover)

            journal["status"] = "binding"
            journal["updated_at"] = _now()
            self._write_binding_unlocked(program_id, journal)

            try:
                for row in journal.get("expected") or []:
                    ws_id = row["workstream_id"]
                    existing = self._read_workstream_unlocked(program_id, ws_id)
                    desired = self._desired_workstream(journal, row)
                    if existing is None:
                        self._write_workstream_unlocked(program_id, desired)
                        row["persisted"] = True
                    else:
                        _assert_compatible_workstream(existing, desired)
                        # Repair missing membership fields only when empty/safe.
                        repaired = dict(existing)
                        changed = False
                        for key in (
                            "seat_ids",
                            "task_ids",
                            "execution_refs",
                            "hypothesis_ids",
                        ):
                            if not repaired.get(key) and desired.get(key):
                                repaired[key] = desired[key]
                                changed = True
                        if repaired.get("plan_id") in {None, ""} and desired.get("plan_id"):
                            repaired["plan_id"] = desired["plan_id"]
                            changed = True
                        if changed:
                            repaired["updated_at"] = _now()
                            self._write_workstream_unlocked(program_id, repaired)
                        row["persisted"] = True

                    if not row.get("event_emitted"):
                        # First materialisation always emits workstream_armed with
                        # deterministic id; recovery of an already-persisted row
                        # also emits workstream_binding_recovered.
                        armed_eid = (journal.get("event_ids") or {}).get(
                            ws_id
                        ) or deterministic_event_id(ws_id, "workstream_armed", op_id)
                        self.events.append_with_event_id_unlocked(
                            program_id,
                            "workstream_armed",
                            event_id=armed_eid,
                            payload={
                                "workstream_id": ws_id,
                                "plan_id": journal.get("plan_id"),
                                "strategy_proposal_id": journal.get(
                                    "strategy_proposal_id"
                                ),
                                "hypothesis_ids": row.get("hypothesis_ids"),
                                "seat_ids": row.get("seat_ids"),
                                "task_ids": row.get("task_ids"),
                                "execution_refs": row.get("execution_refs"),
                                "group_ref": row.get("group_ref"),
                                "status": "armed",
                                "binding_operation_id": op_id,
                                "source": "architect_arm"
                                if not recover
                                else "binding_recovery",
                            },
                        )
                        if recover:
                            self.events.append_with_event_id_unlocked(
                                program_id,
                                "workstream_binding_recovered",
                                event_id=deterministic_event_id(
                                    ws_id, "workstream_binding_recovered", op_id
                                ),
                                payload={
                                    "workstream_id": ws_id,
                                    "plan_id": journal.get("plan_id"),
                                    "strategy_proposal_id": journal.get(
                                        "strategy_proposal_id"
                                    ),
                                    "binding_operation_id": op_id,
                                    "source": "binding_recovery",
                                },
                            )
                        row["event_emitted"] = True
                    journal["updated_at"] = _now()
                    self._write_binding_unlocked(program_id, journal)

                # Verify all present
                for row in journal.get("expected") or []:
                    body = self._read_workstream_unlocked(
                        program_id, row["workstream_id"]
                    )
                    if body is None:
                        raise ProgramError(
                            "workstream_binding_incomplete",
                            "workstream missing after write",
                            fields=["workstream_id"],
                        )
                    _assert_compatible_workstream(
                        body, self._desired_workstream(journal, row)
                    )

                journal["status"] = "completed"
                journal["error"] = None
                journal["updated_at"] = _now()
                self._write_binding_unlocked(program_id, journal)
                return self._binding_result_unlocked(
                    program_id, journal, recover=recover
                )
            except ProgramError as exc:
                journal["status"] = "failed_retryable"
                journal["error"] = {"code": exc.code, "message": str(exc)}
                journal["updated_at"] = _now()
                self._write_binding_unlocked(program_id, journal)
                raise

    def _desired_workstream(
        self, journal: Mapping[str, Any], row: Mapping[str, Any]
    ) -> dict[str, Any]:
        now = _now()
        return {
            "kind": WORKSTREAM_KIND,
            "schema_version": CONTRACT_VERSION,
            "workstream_id": row["workstream_id"],
            "program_id": journal["program_id"],
            "portfolio_id": journal.get("portfolio_id"),
            "portfolio_version": journal.get("portfolio_version"),
            "hypothesis_ids": list(row.get("hypothesis_ids") or []),
            "strategy_role": row.get("strategy_role") or "independent",
            "plan_id": journal.get("plan_id"),
            "seat_ids": list(row.get("seat_ids") or []),
            "task_ids": list(row.get("task_ids") or []),
            "execution_refs": list(row.get("execution_refs") or []),
            "status": "armed",
            "strategy_proposal_id": journal.get("strategy_proposal_id"),
            "strategy_group_ref": row.get("group_ref"),
            "plan_intent_refs": [
                f"intent-{i}" for i in (row.get("intent_indexes") or [])
            ],
            "binding_generation": 1,
            "arm_operation_id": journal.get("arm_operation_id"),
            "status_reason": "bound_after_successful_arm",
            "last_reconciled_at": now,
            "provenance": {
                "origin": "m5_workstream_binding",
                "strategy_proposal_id": journal.get("strategy_proposal_id"),
                "plan_id": journal.get("plan_id"),
                "binding_operation_id": journal.get("binding_operation_id"),
                "group_ref": row.get("group_ref"),
                "shared_intent_indexes": list(row.get("shared_intent_indexes") or []),
            },
            "created_at": now,
            "updated_at": now,
        }

    def _binding_result_unlocked(
        self, program_id: str, journal: Mapping[str, Any], *, recover: bool
    ) -> dict[str, Any]:
        workstreams = []
        for ws_id in journal.get("workstream_ids") or []:
            row = self._read_workstream_unlocked(program_id, ws_id)
            if row is None:
                raise ProgramError(
                    "corrupt_workstream",
                    "workstream missing from completed binding",
                    fields=["workstream_id"],
                )
            workstreams.append(_public_workstream(row))
        return {
            "skipped": False,
            "recovered": recover,
            "binding_operation_id": journal.get("binding_operation_id"),
            "status": journal.get("status"),
            "plan_id": journal.get("plan_id"),
            "strategy_proposal_id": journal.get("strategy_proposal_id"),
            "workstreams": workstreams,
        }

    def _transition_explicit(
        self,
        program_id: str,
        workstream_id: str,
        *,
        target: str,
        actor: str,
        rationale: str | None,
        allowed_from: frozenset[str],
        event_type: str,
    ) -> dict[str, Any]:
        self._require_program(program_id)
        with self.programs._lock:
            body = self._read_workstream_unlocked(program_id, workstream_id)
            if body is None:
                raise ProgramError(
                    "unknown_workstream",
                    "workstream was not found",
                    fields=["workstream_id"],
                )
            current = str(body.get("status") or "")
            if current == target:
                return _public_workstream(body)
            if current not in allowed_from:
                raise ProgramError(
                    "workstream_transition_conflict",
                    f"cannot transition workstream from {current} to {target}",
                    fields=["status"],
                )
            body["status"] = target
            body["status_reason"] = (rationale or target)[:4000]
            body["updated_at"] = _now()
            prov = dict(body.get("provenance") or {})
            prov[f"{target}_by"] = actor[:200]
            if rationale:
                prov[f"{target}_rationale"] = rationale[:4000]
            body["provenance"] = prov
            self._write_workstream_unlocked(program_id, body)
            self.events.append_with_event_id_unlocked(
                program_id,
                event_type,
                event_id=deterministic_event_id(workstream_id, event_type, target),
                payload={
                    "workstream_id": workstream_id,
                    "plan_id": body.get("plan_id"),
                    "strategy_proposal_id": body.get("strategy_proposal_id"),
                    "from_status": current,
                    "to_status": target,
                    "actor": actor,
                    "rationale": rationale,
                },
            )
            return _public_workstream(body)


    def _program_root(self, program_id: str) -> Path:
        if _PROGRAM.fullmatch(program_id) is None:
            raise ProgramError(
                "invalid_program_id", "program id is invalid", fields=["program_id"]
            )
        path = self.root / program_id
        path.mkdir(parents=True, exist_ok=True)
        (path / "workstreams").mkdir(parents=True, exist_ok=True)
        (path / "bindings").mkdir(parents=True, exist_ok=True)
        return path

    def _workstream_path(self, program_id: str, workstream_id: str) -> Path:
        return self._program_root(program_id) / "workstreams" / f"{workstream_id}.json"

    def _binding_path(self, program_id: str, op_id: str) -> Path:
        safe = re.sub(r"[^a-zA-Z0-9._-]", "_", op_id)[:128]
        return self._program_root(program_id) / "bindings" / f"{safe}.json"

    def _read_workstream_unlocked(
        self, program_id: str, workstream_id: str
    ) -> dict[str, Any] | None:
        path = self._workstream_path(program_id, workstream_id)
        if not path.is_file():
            return None
        try:
            body = read_json_object(path, corrupt_code="corrupt_workstream")
        except ProgramError:
            raise
        except (OSError, ValueError) as exc:
            raise ProgramError(
                "corrupt_workstream",
                "workstream record is corrupt",
                fields=["workstream_id"],
            ) from exc
        _validate_workstream(body, program_id=program_id, workstream_id=workstream_id)
        return body

    def _write_workstream_unlocked(
        self, program_id: str, body: Mapping[str, Any]
    ) -> None:
        workstream_id = str(body["workstream_id"])
        _validate_workstream(
            body, program_id=program_id, workstream_id=workstream_id
        )
        atomic_write_json(self._workstream_path(program_id, workstream_id), dict(body))

    def _read_binding_unlocked(
        self, program_id: str, op_id: str
    ) -> dict[str, Any] | None:
        path = self._binding_path(program_id, op_id)
        if not path.is_file():
            return None
        try:
            return read_json_object(path, corrupt_code="corrupt_workstream")
        except ProgramError:
            raise
        except (OSError, ValueError) as exc:
            raise ProgramError(
                "corrupt_workstream",
                "binding journal is corrupt",
                fields=["binding_operation_id"],
            ) from exc

    def _write_binding_unlocked(
        self, program_id: str, body: Mapping[str, Any]
    ) -> None:
        atomic_write_json(
            self._binding_path(program_id, str(body["binding_operation_id"])),
            dict(body),
        )

    def _list_unlocked(self, program_id: str) -> list[dict[str, Any]]:
        root = self._program_root(program_id) / "workstreams"
        rows: list[dict[str, Any]] = []
        for path in sorted(root.glob("ws-*.json")):
            try:
                body = read_json_object(path, corrupt_code="corrupt_workstream")
                _validate_workstream(
                    body,
                    program_id=program_id,
                    workstream_id=str(body.get("workstream_id") or path.stem),
                )
                rows.append(body)
            except ProgramError:
                continue
        return rows

    def _require_program(self, program_id: str) -> None:
        if _PROGRAM.fullmatch(program_id) is None:
            raise ProgramError(
                "invalid_program_id", "program id is invalid", fields=["program_id"]
            )
        self.programs.get_program(program_id)

    def _load_strategy_proposal(
        self, program_id: str, strategy_proposal_id: str
    ) -> dict[str, Any]:
        if _STRAT.fullmatch(strategy_proposal_id) is None:
            raise ProgramError(
                "stale_workstream_binding",
                "strategy_proposal_id is invalid",
                fields=["strategy_proposal_id"],
            )
        if self._strategy_reader is not None:
            return self._strategy_reader.get_proposal(program_id, strategy_proposal_id)
        # Fallback: read from hypotheses strategies path used by M4.
        path = (
            self.programs.root
            / "hypotheses"
            / program_id
            / "strategies"
            / "proposals"
            / f"{strategy_proposal_id}.json"
        )
        if not path.is_file():
            raise ProgramError(
                "stale_workstream_binding",
                "strategy proposal was not found",
                fields=["strategy_proposal_id"],
            )
        try:
            return read_json_object(path, corrupt_code="stale_workstream_binding")
        except ProgramError:
            raise
        except (OSError, ValueError) as exc:
            raise ProgramError(
                "stale_workstream_binding",
                "strategy proposal is corrupt",
                fields=["strategy_proposal_id"],
            ) from exc




def _derive_status(
    previous: str,
    *,
    attempt_statuses: list[str],
    missing: list[str],
    has_attempt_refs: bool,
) -> str:
    if previous in {"closed", "abandoned"}:
        return previous
    if missing:
        # Keep prior status; caller marks degraded integrity.
        return previous
    if not has_attempt_refs:
        return "armed" if previous in {"planned", "armed"} else previous
    if any(s in _ACTIVE_ATTEMPT_STATUSES for s in attempt_statuses):
        return "running"
    if attempt_statuses and all(s in TERMINAL_ATTEMPT_STATUSES for s in attempt_statuses):
        return "reconcile_pending"
    # Queued / pending remain armed.
    return "armed"


def _resolve_group_bindings(
    meta: Mapping[str, Any],
    proposal: Mapping[str, Any],
    spawned_rows: list[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    raw = meta.get("strategy_group_bindings")
    if not isinstance(raw, list) or not raw:
        raw = proposal.get("strategy_group_bindings")
    if not isinstance(raw, list) or not raw:
        # Fail closed for multi-agent without bindings — do not invent from roles.
        return []
    out: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, Mapping):
            continue
        group_ref = item.get("group_ref")
        indexes = item.get("intent_indexes")
        if not isinstance(group_ref, str) or not group_ref.strip():
            continue
        if not isinstance(indexes, list):
            continue
        clean_indexes = []
        for i in indexes:
            if isinstance(i, bool) or not isinstance(i, int):
                raise ProgramError(
                    "workstream_binding_conflict",
                    "intent_indexes must be integers",
                    fields=["intent_indexes"],
                )
            if i < 0 or i >= len(spawned_rows):
                raise ProgramError(
                    "workstream_binding_conflict",
                    "intent_indexes reference missing spawned units",
                    fields=["intent_indexes"],
                )
            clean_indexes.append(i)
        out.append(
            {
                "group_ref": group_ref.strip(),
                "hypothesis_ids": list(item.get("hypothesis_ids") or []),
                "intent_indexes": clean_indexes,
                "shared_intent_indexes": list(item.get("shared_intent_indexes") or []),
                "strategy_role": item.get("strategy_role"),
            }
        )
    return out


def _default_strategy_role(strategy: str) -> str:
    if strategy == "B":
        return "collaborative_shared"
    if strategy == "D":
        return "hybrid_node"
    return "independent"


def _assert_compatible_workstream(
    existing: Mapping[str, Any], desired: Mapping[str, Any]
) -> None:
    if existing.get("program_id") != desired.get("program_id"):
        raise ProgramError(
            "workstream_binding_conflict",
            "workstream program_id conflict",
            fields=["program_id"],
        )
    if existing.get("plan_id") not in {None, desired.get("plan_id")} and existing.get(
        "plan_id"
    ) != desired.get("plan_id"):
        raise ProgramError(
            "workstream_binding_conflict",
            "workstream plan_id conflict",
            fields=["plan_id"],
        )
    if existing.get("strategy_proposal_id") not in {
        None,
        desired.get("strategy_proposal_id"),
    } and existing.get("strategy_proposal_id") != desired.get("strategy_proposal_id"):
        raise ProgramError(
            "workstream_binding_conflict",
            "workstream strategy_proposal_id conflict",
            fields=["strategy_proposal_id"],
        )
    if existing.get("strategy_group_ref") not in {
        None,
        desired.get("strategy_group_ref"),
    } and existing.get("strategy_group_ref") != desired.get("strategy_group_ref"):
        raise ProgramError(
            "workstream_binding_conflict",
            "workstream group_ref conflict",
            fields=["strategy_group_ref"],
        )
    # Membership must match if already populated.
    for key in ("hypothesis_ids", "seat_ids", "task_ids"):
        prior = existing.get(key) or []
        want = desired.get(key) or []
        if prior and want and list(prior) != list(want):
            raise ProgramError(
                "workstream_binding_conflict",
                f"workstream {key} conflict",
                fields=[key],
            )


def _validate_workstream(
    body: Mapping[str, Any], *, program_id: str, workstream_id: str
) -> None:
    if body.get("kind") != WORKSTREAM_KIND:
        raise ProgramError(
            "corrupt_workstream", "invalid workstream kind", fields=["kind"]
        )
    if body.get("schema_version") != CONTRACT_VERSION:
        raise ProgramError(
            "corrupt_workstream",
            "unsupported workstream schema_version",
            fields=["schema_version"],
        )
    if body.get("workstream_id") != workstream_id or _WS.fullmatch(workstream_id) is None:
        raise ProgramError(
            "corrupt_workstream",
            "workstream_id mismatch",
            fields=["workstream_id"],
        )
    if body.get("program_id") != program_id:
        raise ProgramError(
            "corrupt_workstream",
            "program_id mismatch",
            fields=["program_id"],
        )
    if body.get("status") not in WORKSTREAM_STATUSES:
        raise ProgramError(
            "invalid_workstream_status",
            "workstream status is invalid",
            fields=["status"],
        )


def _unique(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _unique_refs(refs: list[dict[str, str]]) -> list[dict[str, str]]:
    seen: set[tuple[str, str]] = set()
    out: list[dict[str, str]] = []
    for ref in refs:
        key = (ref.get("kind", ""), ref.get("id", ""))
        if key not in seen:
            seen.add(key)
            out.append(ref)
    return out


def _public_workstream(body: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "kind": body.get("kind"),
        "schema_version": body.get("schema_version"),
        "workstream_id": body.get("workstream_id"),
        "program_id": body.get("program_id"),
        "portfolio_id": body.get("portfolio_id"),
        "portfolio_version": body.get("portfolio_version"),
        "hypothesis_ids": list(body.get("hypothesis_ids") or []),
        "strategy_role": body.get("strategy_role"),
        "plan_id": body.get("plan_id"),
        "seat_ids": list(body.get("seat_ids") or []),
        "task_ids": list(body.get("task_ids") or []),
        "execution_refs": list(body.get("execution_refs") or []),
        "status": body.get("status"),
        "strategy_proposal_id": body.get("strategy_proposal_id"),
        "strategy_group_ref": body.get("strategy_group_ref"),
        "plan_intent_refs": list(body.get("plan_intent_refs") or []),
        "binding_generation": body.get("binding_generation"),
        "arm_operation_id": body.get("arm_operation_id"),
        "status_reason": body.get("status_reason"),
        "last_reconciled_at": body.get("last_reconciled_at"),
        "provenance": dict(body.get("provenance") or {}),
        "created_at": body.get("created_at"),
        "updated_at": body.get("updated_at"),
        "binding_integrity": "ok",
        "status_freshness": "stored",
    }


def _public_summary(body: Mapping[str, Any]) -> dict[str, Any]:
    full = _public_workstream(body)
    return {
        "workstream_id": full["workstream_id"],
        "program_id": full["program_id"],
        "status": full["status"],
        "hypothesis_ids": full["hypothesis_ids"],
        "plan_id": full["plan_id"],
        "strategy_proposal_id": full["strategy_proposal_id"],
        "strategy_group_ref": full.get("strategy_group_ref"),
        "strategy_role": full.get("strategy_role"),
        "seat_ids": full["seat_ids"],
        "task_ids": full["task_ids"],
        "execution_refs": full["execution_refs"],
        "last_reconciled_at": full.get("last_reconciled_at"),
        "binding_integrity": full.get("binding_integrity"),
        "updated_at": full.get("updated_at"),
    }


def build_strategy_group_bindings(
    *,
    strategy: str,
    groups: list[Mapping[str, Any]],
    intents: list[Mapping[str, Any]],
    intent_group_refs: list[list[str]],
    shared_specialists: list[str],
    all_hypothesis_ids: list[str],
) -> list[dict[str, Any]]:
    """Compute durable intent-index bindings for M4 → M5 (additive metadata)."""
    if strategy == "A" or not intents:
        return []
    shared_roles = {r for r in shared_specialists if isinstance(r, str) and r}
    n = len(intents)

    if strategy == "B":
        hyp_ids: list[str] = []
        seen: set[str] = set()
        for g in groups:
            for h in g.get("hypothesis_ids") or []:
                if isinstance(h, str) and h not in seen:
                    seen.add(h)
                    hyp_ids.append(h)
        if not hyp_ids:
            hyp_ids = list(all_hypothesis_ids)
        group_ref = str(groups[0]["group_ref"]) if groups else "grp-1"
        return [
            {
                "group_ref": group_ref,
                "hypothesis_ids": hyp_ids,
                "intent_indexes": list(range(n)),
                "shared_intent_indexes": [],
                "strategy_role": "collaborative_shared",
            }
        ]

    if not groups:
        return [
            {
                "group_ref": "grp-1",
                "hypothesis_ids": list(all_hypothesis_ids),
                "intent_indexes": list(range(n)),
                "shared_intent_indexes": [
                    i for i, it in enumerate(intents) if it.get("role") in shared_roles
                ],
                "strategy_role": "hybrid_node" if strategy == "D" else "independent",
            }
        ]

    group_intents: dict[str, list[int]] = {
        str(g["group_ref"]): [] for g in groups if g.get("group_ref")
    }
    valid_refs = set(group_intents)

    for i, intent in enumerate(intents):
        role = str(intent.get("role") or "")
        refs = [r for r in (intent_group_refs[i] if i < len(intent_group_refs) else []) if r in valid_refs]
        if strategy == "D" and role in shared_roles:
            targets = list(valid_refs)
        elif refs:
            targets = refs
        else:
            matched = [
                str(g["group_ref"])
                for g in groups
                if role in (g.get("required_roles") or [])
            ]
            if matched:
                targets = matched if (strategy == "D" and len(matched) > 1) else [matched[0]]
            else:
                # Stable partition by index — never by display name.
                ordered = [str(g["group_ref"]) for g in groups]
                targets = [ordered[i % len(ordered)]]
        for t in targets:
            if i not in group_intents[t]:
                group_intents[t].append(i)

    bindings: list[dict[str, Any]] = []
    for g in groups:
        ref = str(g["group_ref"])
        indexes = sorted(group_intents.get(ref) or [])
        shared_ix = [
            i for i in indexes if str(intents[i].get("role") or "") in shared_roles
        ]
        role_name = "independent"
        if strategy == "D":
            role_name = "hybrid_node" if shared_ix else "independent"
        elif strategy == "C":
            role_name = "independent"
        bindings.append(
            {
                "group_ref": ref,
                "hypothesis_ids": list(g.get("hypothesis_ids") or []),
                "intent_indexes": indexes,
                "shared_intent_indexes": shared_ix,
                "strategy_role": role_name,
            }
        )
    return bindings


__all__ = [
    "CONTRACT_VERSION",
    "WORKSTREAM_KIND",
    "WORKSTREAM_STATUSES",
    "WorkstreamStore",
    "arm_operation_id",
    "build_strategy_group_bindings",
    "deterministic_event_id",
    "deterministic_workstream_id",
]
