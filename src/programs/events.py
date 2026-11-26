"""Append-only program event log (F3a).

Events live as JSONL under ``<workspace>/programs/events/{program_id}.jsonl``.
All writes go through the shared ``ProgramStore._lock`` so seat/task/attempt
index updates and event appends stay consistent.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from pathlib import Path
from typing import Any

from programs.store import ProgramError, ProgramStore

_PROGRAM = re.compile(r"^prog-[a-z0-9]{8,32}\Z")
_EVENT = re.compile(r"^pevt-[a-z0-9]{8,32}\Z")

PROGRAM_EVENT_TYPES = frozenset(
    {
        "seat_created",
        "seat_updated",
        "seat_deactivated",
        "seat_reactivated",
        "seat_archived",
        "task_assigned",
        "task_unassigned",
        "attempt_linked",
        "attempt_prepared",
        "concurrency_refused",
        "fleet_prepared",
        "attempt_status_changed",
        "agent_message_sent",
        "agent_message_delivered",
        # Governed Attempt execution
        "execution_grant_issued",
        "execution_grant_consumed",
        "execution_grant_revoked",
        "attempt_start_requested",
        "attempt_execution_started",
        "attempt_execution_completed",
        "attempt_execution_failed",
        "attempt_cancellation_requested",
        "attempt_cancelled",
        "execution_budget_reserved",
        "execution_budget_finalized",
        # E2.1 recovery / settlement
        "execution_recovery_started",
        "execution_recovered",
        "execution_recovery_ambiguous",
        "execution_grant_settlement_recorded",
        "execution_grant_reissue_eligible",
        "execution_grant_reissued",
        "execution_reservation_reconciled",
        "execution_operator_review_required",
        # F3b Architect (auditable control-loop events)
        "architect_enabled",
        "architect_armed",
        "architect_disarmed",
        "architect_plan_proposed",
        "architect_plan_approved",
        "architect_plan_rejected",
        "architect_plan_revised",
        "architect_task_assigned",
        "architect_task_revised",
        "architect_round_advanced",
        "architect_round_refused",
        "architect_synthesis_drafted",
        "architect_terminated",
        "architect_override",
        # F4 Claim / Evidence / Verification (allow-list; emitters gated by phase)
        "claim_proposed",
        "claim_version_created",
        "claim_updated",
        "claim_supported",
        "claim_verification_requested",
        "verification_started",
        "verification_completed",
        "verification_failed",
        "verification_independence_assessed",
        "claim_verified",
        "claim_refuted",
        "claim_contested",
        "claim_inconclusive",
        "claim_relation_added",
        "claim_relation_withdrawn",
        "evidence_created",
        "evidence_linked",
        "evidence_unlinked",
        "evidence_source_recorded",
        "evidence_accessibility_changed",
        "evidence_superseded",
        "evidence_invalidated",
        "provenance_appended",
        # M1 Hypothesis portfolio
        "hypothesis_proposed",
        "hypothesis_revised",
        "hypothesis_accepted",
        "hypothesis_deferred",
        "hypothesis_superseded",
        "hypothesis_abandoned",
        "hypothesis_relationship_recorded",
        "portfolio_created",
        "portfolio_updated",
        # M3 Reconciliation
        "reconciliation_proposed",
        "reconciliation_accepted",
        "reconciliation_rejected",
        "hypothesis_merged",
        "hypotheses_split",
        "portfolio_reconciled",
        # M4 Research strategy
        "research_strategy_proposed",
        "research_strategy_plan_linked",
        # M5 Workstreams
        "workstream_armed",
        "workstream_running",
        "workstream_reconcile_pending",
        "workstream_closed",
        "workstream_abandoned",
        "workstream_binding_recovered",
        # M6 Shared evidence
        "evidence_ingested",
        "evidence_occurrence_recorded",
        "evidence_attached",
        # M7 Experiment registry
        "experiment_proposed",
        "experiment_design_created",
        "experiment_design_revised",
        "experiment_readiness_assessed",
        "experiment_relationship_recorded",
        "experiment_execution_linked",
        "experiment_evidence_linked",
        "experiment_closed",
        # E3.1 Structured measurements
        "measurement_definition_created",
        "measurement_observation_recorded",
        "measurement_observation_validated",
        "measurement_evaluated",
        "measurement_evaluation_version_created",
        # E3.2 Runtime measurement capture
        "measurement_capture_completed",
        # C1 Chat-to-Architect
        "chat_architect_intent_resolved",
        "chat_architect_clarification_required",
        "chat_architect_proposal_requested",
        "chat_architect_proposal_created",
        "chat_architect_proposal_refinement_created",
        "chat_architect_operation_failed",
        # M8 Cross-workstream synthesis
        "synthesis_created",
        "synthesis_generated",
        "synthesis_version_created",
        "synthesis_stale",
        "synthesis_archived",
        # E3 Research evaluation
        "research_evaluation_created",
        "research_evaluation_version_created",
        "experiment_evaluated",
        "hypothesis_version_assessed",
        "replication_assessed",
        # M9 Adaptive replanning
        "replan_chain_created",
        "replan_round_proposed",
        "replan_round_accepted",
        "replan_round_rejected",
        "replan_plan_materialized",
        "replan_limit_reached",
        "replan_chain_closed",
        # O3 Bounded autonomy
        "autonomy_policy_created",
        "autonomy_policy_updated",
        "autonomy_enabled",
        "autonomy_paused",
        "autonomy_resumed",
        "autonomy_disabled",
        "autonomy_emergency_stopped",
        "autonomy_decision_recorded",
        "autonomous_replan_accepted",
        "autonomous_plan_approved",
        "autonomous_plan_armed",
        "autonomy_limit_reached",
    }
)

_PAYLOAD_MAX = 8_192


class ProgramEventStore:
    """Append/list program events under a workspace ProgramStore lock."""

    def __init__(self, programs: ProgramStore) -> None:
        self.programs = programs
        self.root = self.programs.root / "events"
        self.root.mkdir(parents=True, exist_ok=True)

    def append(
        self,
        program_id: str,
        event_type: str,
        *,
        seat_id: str | None = None,
        task_id: str | None = None,
        attempt_id: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Append one event (acquires ``programs._lock``).

        When the caller already holds the program lock, use
        ``append_unlocked`` instead to avoid deadlock.
        """
        with self.programs._lock:
            return self._append_unlocked(
                program_id,
                event_type,
                seat_id=seat_id,
                task_id=task_id,
                attempt_id=attempt_id,
                payload=payload,
            )

    def append_unlocked(
        self,
        program_id: str,
        event_type: str,
        *,
        seat_id: str | None = None,
        task_id: str | None = None,
        attempt_id: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Append while caller already holds ``programs._lock``."""
        return self._append_unlocked(
            program_id,
            event_type,
            seat_id=seat_id,
            task_id=task_id,
            attempt_id=attempt_id,
            payload=payload,
        )

    def append_with_event_id_unlocked(
        self,
        program_id: str,
        event_type: str,
        *,
        event_id: str,
        seat_id: str | None = None,
        task_id: str | None = None,
        attempt_id: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Append with a pre-assigned ``event_id`` (Gate 3 outbox). Caller holds lock."""
        return self._append_unlocked(
            program_id,
            event_type,
            seat_id=seat_id,
            task_id=task_id,
            attempt_id=attempt_id,
            payload=payload,
            event_id=event_id,
        )

    def event_ids_unlocked(self, program_id: str) -> set[str]:
        """Return known event_ids for ``program_id``. Caller holds lock."""
        return {
            str(row.get("event_id"))
            for row in self._read_all_unlocked(program_id)
            if row.get("event_id")
        }

    def list_events(
        self,
        program_id: str,
        *,
        cursor: int | None = None,
        limit: int = 100,
    ) -> dict[str, Any]:
        """Return a JSON-batch slice after ``cursor`` (exclusive sequence).

        ``cursor`` is the last seen ``sequence`` (0 / None = from start).
        """
        if _PROGRAM.fullmatch(program_id) is None:
            raise ProgramError(
                "invalid_program_id", "program id is invalid", fields=["program_id"]
            )
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1 or limit > 500:
            raise ProgramError(
                "invalid_request", "limit must be an integer 1..500", fields=["limit"]
            )
        after = 0 if cursor is None else cursor
        if isinstance(after, bool) or not isinstance(after, int) or after < 0:
            raise ProgramError(
                "invalid_request", "cursor must be a non-negative integer", fields=["cursor"]
            )

        with self.programs._lock:
            # Ownership: program must exist in this workspace.
            self.programs._read_program(program_id)
            rows = self._read_all_unlocked(program_id)

        selected = [row for row in rows if int(row.get("sequence") or 0) > after][:limit]
        next_cursor = after
        if selected:
            next_cursor = int(selected[-1]["sequence"])
        elif rows:
            next_cursor = int(rows[-1]["sequence"])
        return {
            "program_id": program_id,
            "events": selected,
            "cursor": after,
            "next_cursor": next_cursor,
            "has_more": bool(
                rows and selected and int(selected[-1]["sequence"]) < int(rows[-1]["sequence"])
            ),
        }


    def _path(self, program_id: str) -> Path:
        if _PROGRAM.fullmatch(program_id) is None:
            raise ProgramError(
                "invalid_program_id", "program id is invalid", fields=["program_id"]
            )
        return self.root / f"{program_id}.jsonl"

    def _append_unlocked(
        self,
        program_id: str,
        event_type: str,
        *,
        seat_id: str | None,
        task_id: str | None,
        attempt_id: str | None,
        payload: dict[str, Any] | None,
        event_id: str | None = None,
    ) -> dict[str, Any]:
        if event_type not in PROGRAM_EVENT_TYPES:
            raise ProgramError(
                "invalid_event_type",
                "program event_type is not recognised",
                fields=["event_type"],
            )
        self.programs._read_program(program_id)
        if event_id is not None:
            if _EVENT.fullmatch(event_id) is None:
                raise ProgramError(
                    "invalid_event_id", "event id is invalid", fields=["event_id"]
                )
            # Idempotent: duplicate deterministic event_id → return existing row.
            for row in self._read_all_unlocked(program_id):
                if row.get("event_id") == event_id:
                    return dict(row)
            eid = event_id
        else:
            eid = f"pevt-{uuid.uuid4().hex[:16]}"
        sequence = self._next_sequence_unlocked(program_id)
        body = {
            "event_id": eid,
            "sequence": sequence,
            "program_id": program_id,
            "event_type": event_type,
            "seat_id": seat_id,
            "task_id": task_id,
            "attempt_id": attempt_id,
            "payload": _normalise_payload(payload),
            "created_at": _now(),
        }
        path = self._path(program_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(body, sort_keys=True) + "\n")
        return dict(body)

    def _next_sequence_unlocked(self, program_id: str) -> int:
        rows = self._read_all_unlocked(program_id)
        if not rows:
            return 1
        return int(rows[-1].get("sequence") or 0) + 1

    def _read_all_unlocked(self, program_id: str) -> list[dict[str, Any]]:
        path = self._path(program_id)
        if not path.is_file():
            return []
        rows: list[dict[str, Any]] = []
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            return []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(data, dict):
                continue
            if data.get("program_id") != program_id:
                continue
            if not isinstance(data.get("sequence"), int):
                continue
            if _EVENT.fullmatch(str(data.get("event_id") or "")) is None:
                continue
            rows.append(data)
        rows.sort(key=lambda item: int(item.get("sequence") or 0))
        return rows


def _normalise_payload(raw: object) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ProgramError(
            "invalid_request", "event payload must be an object", fields=["payload"]
        )
    try:
        encoded = json.dumps(raw)
    except (TypeError, ValueError) as exc:
        raise ProgramError(
            "invalid_request",
            "event payload must be JSON-serialisable",
            fields=["payload"],
        ) from exc
    if len(encoded) > _PAYLOAD_MAX:
        raise ProgramError(
            "invalid_request", "event payload is too large", fields=["payload"]
        )
    return dict(raw)


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
