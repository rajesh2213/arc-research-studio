"""F3b Autonomous Research Architect — domain, plans, and bounded orchestration.

Architect is a privileged ResearchSeat (role ``architect``) with a durable
session document and plan objects. Autonomy is off until the operator enables,
approves a plan, and arms. Architect never marks claims Verified (F4).
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import uuid
from pathlib import Path
from typing import Any, Mapping

from programs.claims import CLAIM_KIND
from programs.concurrency import (
    assert_can_create_seat,
    resolve_max_seats,
)
from programs.events import ProgramEventStore
from programs.json_io import atomic_write_json, read_json_object
from programs.seats import RESERVED_SEAT_ROLES, SEAT_ROLES, SeatStore
from programs.store import ProgramError, ProgramStore

_PROGRAM = re.compile(r"^prog-[a-z0-9]{8,32}\Z")
_PLAN = re.compile(r"^aplan-[a-z0-9]{8,32}\Z")
_TASK = re.compile(r"^task-[a-z0-9]{8,32}\Z")
_SEAT = re.compile(r"^seat-[a-z0-9]{8,32}\Z")
_WS = re.compile(r"^ws-[a-z0-9]{8,32}\Z")
_IDEM = re.compile(r"^[A-Za-z0-9._:~-]{1,128}\Z")
_ATTEMPT = re.compile(r"^att-[a-z0-9]{8,32}\Z")

SESSION_KIND = "architect_session"
SESSION_SCHEMA_VERSION = 1
PLAN_KIND = "architect_plan"
PLAN_SCHEMA_VERSION = 1
SYNTHESIS_KIND = "architect_synthesis_draft"
SYNTHESIS_SCHEMA_VERSION = 1

DEFAULT_MAX_ROUNDS = 3
HARD_CEILING_MAX_ROUNDS = 16

COORDINATION_PATTERNS = frozenset(
    {
        "independent_exploration",
        "specialist_collaboration",
        "adversarial_review",
    }
)
PLAN_STATUSES = frozenset(
    {"proposed", "approved", "rejected", "superseded", "executed"}
)

_WORKER_ROLES = SEAT_ROLES  # non-architect only
_TITLE_MAX = 200
_SUMMARY_MAX = 4_000
_MANDATE_MAX = 8_000
_INSTRUCTIONS_MAX = 20_000

_SECRET_KEY_FRAGMENTS = frozenset(
    {
        "token",
        "secret",
        "password",
        "api_key",
        "apikey",
        "authorization",
        "credential",
        "private_key",
        "grant",
        "bearer",
    }
)


class ArchitectStore:
    """Durable Architect session + plans + bounded plan execution."""

    def __init__(
        self,
        workspace_root: Path | ProgramStore,
        *,
        workspace: str | None = None,
        seats: SeatStore | None = None,
        attempts: Any | None = None,
    ) -> None:
        if isinstance(workspace_root, ProgramStore):
            self.programs = workspace_root
            self.workspace_root = self.programs.workspace_root
        else:
            self.workspace_root = Path(workspace_root)
            self.programs = ProgramStore(self.workspace_root)
        self.workspace = workspace or self.workspace_root.name
        self.root = self.programs.root / "architect"
        self.root.mkdir(parents=True, exist_ok=True)
        self.plans_root = self.root / "plans"
        self.plans_root.mkdir(parents=True, exist_ok=True)
        self.synthesis_root = self.root / "synthesis"
        self.synthesis_root.mkdir(parents=True, exist_ok=True)
        self.events = ProgramEventStore(self.programs)
        self.seats = seats or SeatStore(self.programs, workspace=self.workspace)
        self._attempts = attempts
        self._workstreams: Any | None = None

    def bind_attempts(self, attempts: Any) -> None:
        self._attempts = attempts
        self.seats.bind_attempts(attempts)

    def bind_seats(self, seats: SeatStore) -> None:
        self.seats = seats

    def bind_workstreams(self, workstreams: Any) -> None:
        """Optional M5 WorkstreamStore for post-arm binding (additive)."""
        self._workstreams = workstreams
        if self._attempts is not None and hasattr(self._attempts, "bind_workstreams"):
            self._attempts.bind_workstreams(workstreams)

    def bind_attempts_bidirectional(self, attempts: Any) -> None:
        """Bind AttemptStore and register terminal-status callbacks."""
        self.bind_attempts(attempts)
        if hasattr(attempts, "bind_architect"):
            attempts.bind_architect(self)


    def enable(
        self,
        program_id: str,
        *,
        mandate: str,
        title: str = "Research Architect",
        approval_required_for_plan: bool = True,
        execution_mode: str | None = None,
    ) -> dict[str, Any]:
        """G1 — create/activate Architect seat + session. Does not arm."""
        from programs.architect_planning import normalise_execution_mode

        mandate_clean = _require_text(mandate, "mandate", max_len=_MANDATE_MAX)
        title_clean = _require_text(title, "title", max_len=_TITLE_MAX)
        mode_clean = normalise_execution_mode(execution_mode)

        with self.programs._lock:
            program = self.programs._read_program(program_id)
            if program.get("status") == "archived":
                raise ProgramError(
                    "program_archived",
                    "cannot enable Architect on an archived program",
                    fields=["program_id"],
                )
            existing = self._find_architect_seat_unlocked(program_id)
            if existing is not None and existing.get("status") not in {
                "deactivated",
                "archived",
            }:
                session = self._read_session_unlocked(program_id, missing_ok=True)
                if session and session.get("enabled"):
                    raise ProgramError(
                        "architect_already_exists",
                        "program already has an Architect seat",
                        fields=["program_id"],
                    )

            if existing is None:
                # Count for cap — Architect seat consumes a seat slot.
                existing_ids = self.programs.list_seat_ids_unlocked(program_id)
                non_archived = 0
                for sid in existing_ids:
                    try:
                        row = self.seats._read_seat_unlocked(sid)
                    except ProgramError:
                        continue
                    if row.get("program_id") != program_id:
                        continue
                    if row.get("status") != "archived":
                        non_archived += 1
                assert_can_create_seat(program, current_non_archived_count=non_archived)

                seat_id = f"seat-{uuid.uuid4().hex[:16]}"
                now = _now()
                body = {
                    "kind": "research_seat",
                    "schema_version": 1,
                    "seat_id": seat_id,
                    "program_id": program_id,
                    "workspace": self.workspace,
                    "role": "architect",
                    "title": title_clean,
                    "mandate": mandate_clean,
                    "status": "active",
                    "capabilities": ["coordinate", "synthesise"],
                    "model_policy": {"mode": "workspace_default"},
                    "assigned_task_ids": [],
                    "metadata": {"architect": True},
                    "created_at": now,
                    "updated_at": now,
                    "deactivated_at": None,
                }
                self.seats._write_seat_unlocked(seat_id, body)
                self.programs.append_seat_id_unlocked(program_id, seat_id)
                self.events.append_unlocked(
                    program_id,
                    "seat_created",
                    seat_id=seat_id,
                    payload={"role": "architect", "status": "active"},
                )
            else:
                seat_id = str(existing["seat_id"])
                existing["title"] = title_clean
                existing["mandate"] = mandate_clean
                existing["status"] = "active"
                existing["deactivated_at"] = None
                existing["updated_at"] = _now()
                self.seats._write_seat_unlocked(seat_id, existing)
                self.events.append_unlocked(
                    program_id,
                    "seat_reactivated",
                    seat_id=seat_id,
                    payload={"status": "active", "role": "architect"},
                )

            session = {
                "kind": SESSION_KIND,
                "schema_version": SESSION_SCHEMA_VERSION,
                "program_id": program_id,
                "architect_seat_id": seat_id,
                "enabled": True,
                "armed": False,
                "approval_required_for_plan": bool(approval_required_for_plan),
                "execution_mode": mode_clean,
                "active_plan_id": None,
                "round": 0,
                "termination_reason": None,
                "last_execution": None,
                "updated_at": _now(),
            }
            self._write_session_unlocked(program_id, session)
            self.events.append_unlocked(
                program_id,
                "architect_enabled",
                seat_id=seat_id,
                payload={"enabled": True, "armed": False},
            )
            return self._public_session_unlocked(program_id, session)

    def get_session(self, program_id: str) -> dict[str, Any]:
        with self.programs._lock:
            self.programs._read_program(program_id)
            session = self._read_session_unlocked(program_id, missing_ok=True)
            if session is None:
                return {
                    "kind": SESSION_KIND,
                    "schema_version": SESSION_SCHEMA_VERSION,
                    "program_id": program_id,
                    "architect_seat_id": None,
                    "enabled": False,
                    "armed": False,
                    "approval_required_for_plan": True,
                    "execution_mode": "ASK",
                    "active_plan_id": None,
                    "round": 0,
                    "termination_reason": None,
                    "max_rounds": resolve_max_rounds(
                        self.programs._read_program(program_id)
                    ),
                    "seat": None,
                    "updated_at": None,
                }
            return self._public_session_unlocked(program_id, session)

    def disarm(
        self,
        program_id: str,
        *,
        reason: str = "operator_disarm",
        override: bool = True,
    ) -> dict[str, Any]:
        """G4 — stop further Architect spawn. In-flight Attempts continue."""
        with self.programs._lock:
            session = self._require_enabled_unlocked(program_id)
            was_armed = bool(session.get("armed"))
            session["armed"] = False
            session["updated_at"] = _now()
            self._write_session_unlocked(program_id, session)
            if was_armed or override:
                self.events.append_unlocked(
                    program_id,
                    "architect_disarmed",
                    seat_id=session.get("architect_seat_id"),
                    payload={"reason": reason},
                )
                if override:
                    self.events.append_unlocked(
                        program_id,
                        "architect_override",
                        seat_id=session.get("architect_seat_id"),
                        payload={"action": "disarm", "reason": reason},
                    )
            return self._public_session_unlocked(program_id, session)

    def terminate(
        self,
        program_id: str,
        *,
        reason: str = "operator_terminate",
    ) -> dict[str, Any]:
        with self.programs._lock:
            session = self._require_enabled_unlocked(program_id)
            session["armed"] = False
            session["termination_reason"] = reason
            session["updated_at"] = _now()
            self._write_session_unlocked(program_id, session)
            self.events.append_unlocked(
                program_id,
                "architect_terminated",
                seat_id=session.get("architect_seat_id"),
                payload={"reason": reason},
            )
            self.events.append_unlocked(
                program_id,
                "architect_override",
                seat_id=session.get("architect_seat_id"),
                payload={"action": "terminate", "reason": reason},
            )
            return self._public_session_unlocked(program_id, session)

    def on_program_paused(self, program_id: str) -> dict[str, Any] | None:
        """Human override: program pause implies disarm."""
        with self.programs._lock:
            session = self._read_session_unlocked(program_id, missing_ok=True)
            if session is None or not session.get("enabled"):
                return None
            if not session.get("armed"):
                return self._public_session_unlocked(program_id, session)
            session["armed"] = False
            session["updated_at"] = _now()
            self._write_session_unlocked(program_id, session)
            self.events.append_unlocked(
                program_id,
                "architect_disarmed",
                seat_id=session.get("architect_seat_id"),
                payload={"reason": "program_paused"},
            )
            self.events.append_unlocked(
                program_id,
                "architect_override",
                seat_id=session.get("architect_seat_id"),
                payload={"action": "disarm", "reason": "program_paused"},
            )
            return self._public_session_unlocked(program_id, session)

    def on_architect_seat_deactivated(self, program_id: str) -> dict[str, Any] | None:
        with self.programs._lock:
            session = self._read_session_unlocked(program_id, missing_ok=True)
            if session is None:
                return None
            session["armed"] = False
            session["enabled"] = False
            session["termination_reason"] = session.get("termination_reason") or (
                "architect_seat_deactivated"
            )
            session["updated_at"] = _now()
            self._write_session_unlocked(program_id, session)
            self.events.append_unlocked(
                program_id,
                "architect_terminated",
                seat_id=session.get("architect_seat_id"),
                payload={"reason": "architect_seat_deactivated"},
            )
            return self._public_session_unlocked(program_id, session)


    def propose_plan(
        self,
        program_id: str,
        *,
        summary: str,
        seat_intents: list[Mapping[str, Any]],
        coordination_pattern: str | None = None,
        revision_of: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Record a proposed plan. Does not spawn seats."""
        with self.programs._lock:
            session = self._require_active_architect_unlocked(program_id)
            program = self.programs._read_program(program_id)
            pattern = coordination_pattern or str(
                program.get("coordination_mode") or "independent_exploration"
            )
            if pattern == "operator_directed":
                pattern = "independent_exploration"
            plan = _build_plan_document(
                program_id=program_id,
                summary=summary,
                seat_intents=seat_intents,
                coordination_pattern=pattern,
                revision_of=revision_of,
                round_hint=int(session.get("round") or 0) + 1,
                metadata=metadata,
                program=program,
            )
            validate_plan(plan, program=program)

            if revision_of:
                if _PLAN.fullmatch(revision_of) is None:
                    raise ProgramError(
                        "invalid_plan_id",
                        "revision_of plan id is invalid",
                        fields=["revision_of"],
                    )
                prior = self._read_plan_unlocked(program_id, revision_of)
                if prior.get("status") == "approved":
                    # Remains approved until new plan is approved (then superseded).
                    pass
                self.events.append_unlocked(
                    program_id,
                    "architect_plan_revised",
                    seat_id=session.get("architect_seat_id"),
                    payload={
                        "plan_id": plan["plan_id"],
                        "revision_of": revision_of,
                    },
                )

            self._write_plan_unlocked(program_id, plan)
            session["updated_at"] = _now()
            self._write_session_unlocked(program_id, session)
            self.events.append_unlocked(
                program_id,
                "architect_plan_proposed",
                seat_id=session.get("architect_seat_id"),
                payload={
                    "plan_id": plan["plan_id"],
                    "coordination_pattern": plan["coordination_pattern"],
                    "seat_intent_count": len(plan["seat_intents"]),
                },
            )
            return _public_plan(plan)

    def update_plan(
        self,
        program_id: str,
        plan_id: str,
        patch: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Operator edit of a proposed plan before approve."""
        with self.programs._lock:
            self._require_active_architect_unlocked(program_id)
            program = self.programs._read_program(program_id)
            plan = self._read_plan_unlocked(program_id, plan_id)
            if plan.get("status") != "proposed":
                raise ProgramError(
                    "invalid_plan_status",
                    "only proposed plans can be edited",
                    fields=["status"],
                )
            allowed = {
                "summary",
                "seat_intents",
                "coordination_pattern",
                "metadata",
            }
            unknown = set(patch) - allowed
            if unknown:
                raise ProgramError(
                    "invalid_request",
                    "unknown plan fields",
                    fields=sorted(unknown),
                )
            if "summary" in patch:
                plan["summary"] = _require_text(
                    patch["summary"], "summary", max_len=_SUMMARY_MAX
                )
            if "coordination_pattern" in patch:
                pattern = patch["coordination_pattern"]
                if pattern not in COORDINATION_PATTERNS:
                    raise ProgramError(
                        "invalid_coordination_pattern",
                        "coordination_pattern is not recognised",
                        fields=["coordination_pattern"],
                    )
                plan["coordination_pattern"] = pattern
            if "seat_intents" in patch:
                plan["seat_intents"] = _normalise_seat_intents(patch["seat_intents"])
            if "metadata" in patch:
                plan["metadata"] = _normalise_metadata(patch["metadata"])
            plan["updated_at"] = _now()
            validate_plan(plan, program=program)
            self._write_plan_unlocked(program_id, plan)
            return _public_plan(plan)

    def get_plan(self, program_id: str, plan_id: str) -> dict[str, Any]:
        with self.programs._lock:
            self.programs._read_program(program_id)
            return _public_plan(self._read_plan_unlocked(program_id, plan_id))

    def list_plans(self, program_id: str) -> list[dict[str, Any]]:
        with self.programs._lock:
            self.programs._read_program(program_id)
            rows: list[dict[str, Any]] = []
            for path in sorted(self._plans_dir(program_id).glob("aplan-*.json")):
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                if not isinstance(data, dict):
                    continue
                if data.get("program_id") != program_id:
                    continue
                rows.append(_public_plan(data))
            rows.sort(key=lambda item: str(item.get("created_at") or ""))
            return rows

    def approve_plan(
        self,
        program_id: str,
        plan_id: str,
        *,
        approved_by: str = "operator.local",
    ) -> dict[str, Any]:
        """G2 — operator approval required before spawn from this plan."""
        with self.programs._lock:
            session = self._require_active_architect_unlocked(program_id)
            program = self.programs._read_program(program_id)
            plan = self._read_plan_unlocked(program_id, plan_id)
            if plan.get("status") != "proposed":
                raise ProgramError(
                    "invalid_plan_status",
                    "only proposed plans can be approved",
                    fields=["status"],
                )
            validate_plan(plan, program=program)
            # Supersede prior approved plan when this is a revision.
            revision_of = plan.get("revision_of")
            if isinstance(revision_of, str) and revision_of:
                try:
                    prior = self._read_plan_unlocked(program_id, revision_of)
                    if prior.get("status") in {"approved", "proposed"}:
                        prior["status"] = "superseded"
                        prior["updated_at"] = _now()
                        self._write_plan_unlocked(program_id, prior)
                except ProgramError:
                    pass
            # Also supersede any other currently approved plan.
            for other in self._iter_plans_unlocked(program_id):
                if (
                    other.get("plan_id") != plan_id
                    and other.get("status") == "approved"
                ):
                    other["status"] = "superseded"
                    other["updated_at"] = _now()
                    self._write_plan_unlocked(program_id, other)

            now = _now()
            plan["status"] = "approved"
            plan["approved_at"] = now
            plan["approved_by"] = str(approved_by)[:200]
            plan["updated_at"] = now
            self._write_plan_unlocked(program_id, plan)
            session["active_plan_id"] = plan_id
            session["updated_at"] = now
            self._write_session_unlocked(program_id, session)
            self.events.append_unlocked(
                program_id,
                "architect_plan_approved",
                seat_id=session.get("architect_seat_id"),
                payload={
                    "plan_id": plan_id,
                    "approved_by": plan["approved_by"],
                },
            )
            return _public_plan(plan)

    def reject_plan(
        self,
        program_id: str,
        plan_id: str,
        *,
        reason: str | None = None,
    ) -> dict[str, Any]:
        with self.programs._lock:
            session = self._require_active_architect_unlocked(program_id)
            plan = self._read_plan_unlocked(program_id, plan_id)
            if plan.get("status") != "proposed":
                raise ProgramError(
                    "invalid_plan_status",
                    "only proposed plans can be rejected",
                    fields=["status"],
                )
            plan["status"] = "rejected"
            plan["updated_at"] = _now()
            if reason:
                meta = dict(plan.get("metadata") or {})
                meta["reject_reason"] = str(reason)[:500]
                plan["metadata"] = meta
            self._write_plan_unlocked(program_id, plan)
            if session.get("active_plan_id") == plan_id:
                session["active_plan_id"] = None
            session["armed"] = False
            session["updated_at"] = _now()
            self._write_session_unlocked(program_id, session)
            self.events.append_unlocked(
                program_id,
                "architect_plan_rejected",
                seat_id=session.get("architect_seat_id"),
                payload={"plan_id": plan_id, "reason": reason},
            )
            return _public_plan(plan)


    def arm(
        self,
        program_id: str,
        *,
        plan_id: str | None = None,
        start_attempts: bool = False,
        attempt_starter: Any | None = None,
    ) -> dict[str, Any]:
        """G3 — materialize one bounded planning round from an approved plan.

        E1: Creates worker seats/tasks and triggers M5 Workstream binding.
        Does **not** create Attempts, start Runs, issue ExecutionGrants, or
        invoke the research graph. ``start_attempts`` is rejected — prepare
        and start Attempts through the explicit Attempt APIs.
        """
        if start_attempts or attempt_starter is not None:
            raise ProgramError(
                "unsupported_arm_execution",
                "E1: arm does not create or start Attempts; "
                "use prepare_attempt then the Attempt start API",
                fields=["start_attempts"],
            )
        # Phase 1 under lock: validate + spawn durable planning records.
        with self.programs._lock:
            session = self._require_active_architect_unlocked(program_id)
            program = self.programs._read_program(program_id)
            if program.get("status") != "active":
                raise ProgramError(
                    "program_not_active",
                    "Architect can only arm when the program is active",
                    fields=["status"],
                )

            max_rounds = resolve_max_rounds(program)
            current_round = int(session.get("round") or 0)
            # Cap check before generic terminated refuse so operators see
            # max_rounds_exceeded (and architect_round_refused) honestly.
            if current_round >= max_rounds:
                self.events.append_unlocked(
                    program_id,
                    "architect_round_refused",
                    seat_id=session.get("architect_seat_id"),
                    payload={
                        "code": "max_rounds_exceeded",
                        "round": current_round,
                        "max_rounds": max_rounds,
                    },
                )
                raise ProgramError(
                    "max_rounds_exceeded",
                    f"Architect round cap reached ({current_round}/{max_rounds})",
                    fields=["round"],
                )

            if session.get("termination_reason"):
                raise ProgramError(
                    "architect_terminated",
                    "Architect session is terminated",
                    fields=["termination_reason"],
                )

            resolved_plan_id = plan_id or session.get("active_plan_id")
            if not isinstance(resolved_plan_id, str) or not resolved_plan_id:
                raise ProgramError(
                    "plan_approval_required",
                    "an approved plan is required before arming",
                    fields=["plan_id"],
                )
            plan = self._read_plan_unlocked(program_id, resolved_plan_id)
            if plan.get("status") != "approved":
                raise ProgramError(
                    "plan_approval_required",
                    "plan must be approved before arming",
                    fields=["status"],
                )
            if session.get("approval_required_for_plan") and plan.get("approved_at") is None:
                raise ProgramError(
                    "plan_approval_required",
                    "plan approval is required",
                    fields=["approved_at"],
                )

            validate_plan(plan, program=program)
            pattern = str(plan["coordination_pattern"])
            # Align program coordination_mode for isolation manifests.
            if program.get("coordination_mode") != pattern:
                program["coordination_mode"] = pattern
                program["updated_at"] = _now()
                self.programs._write_program(program_id, program)
                self.events.append_unlocked(
                    program_id,
                    "architect_override",
                    seat_id=session.get("architect_seat_id"),
                    payload={
                        "action": "coordination_mode_switch",
                        "coordination_pattern": pattern,
                    },
                )

            # Specialist: refuse peer-bleed deliverable injection.
            if pattern == "specialist_collaboration":
                _assert_specialist_isolation_safe(plan)

            next_round = current_round + 1
            spawned = self._execute_plan_unlocked(
                program_id,
                session,
                plan,
                round_number=next_round,
            )

            session["armed"] = True
            session["round"] = next_round
            session["active_plan_id"] = resolved_plan_id
            session["last_execution"] = {
                "plan_id": resolved_plan_id,
                "round": next_round,
                "spawned": spawned,
                "at": _now(),
            }
            session["updated_at"] = _now()
            plan["status"] = "executed"
            plan["executed_round"] = next_round
            plan["spawned"] = spawned
            plan["updated_at"] = _now()
            self._write_plan_unlocked(program_id, plan)
            self._write_session_unlocked(program_id, session)

            self.events.append_unlocked(
                program_id,
                "architect_armed",
                seat_id=session.get("architect_seat_id"),
                payload={
                    "plan_id": resolved_plan_id,
                    "round": next_round,
                    "max_rounds": max_rounds,
                },
            )
            self.events.append_unlocked(
                program_id,
                "architect_round_advanced",
                seat_id=session.get("architect_seat_id"),
                payload={
                    "round": next_round,
                    "plan_id": resolved_plan_id,
                    "spawned_count": len(spawned),
                },
            )

            # Auto-disarm after one plan execution cycle (bounded).
            session["armed"] = False
            session["updated_at"] = _now()
            if next_round >= max_rounds:
                session["termination_reason"] = "max_rounds_reached"
                self._write_session_unlocked(program_id, session)
                self.events.append_unlocked(
                    program_id,
                    "architect_terminated",
                    seat_id=session.get("architect_seat_id"),
                    payload={"reason": "max_rounds_reached", "round": next_round},
                )
            else:
                self._write_session_unlocked(program_id, session)
                self.events.append_unlocked(
                    program_id,
                    "architect_disarmed",
                    seat_id=session.get("architect_seat_id"),
                    payload={"reason": "round_complete_awaiting_operator"},
                )

            public_session = self._public_session_unlocked(program_id, session)
            result = {
                "session": public_session,
                "plan": _public_plan(plan),
                "spawned": list(spawned),
                "started_attempts": [],
                "attempts_created": 0,
                "execution_started": False,
                "authorization_granted": False,
                "note": (
                    "Arm materializes planning resources only. "
                    "Prepare Attempts explicitly; authorization and start remain separate."
                ),
            }
            resolved_plan_id_out = resolved_plan_id

        # Phase 2 (M5): bind Workstreams for M4/M9-linked plans. Binding uses
        # seat/task structural units; Attempt IDs are optional and usually absent.
        result["workstream_binding"] = None
        if self._workstreams is not None:
            try:
                result["workstream_binding"] = (
                    self._workstreams.bind_after_successful_arm(
                        program_id,
                        plan_id=resolved_plan_id_out,
                        spawned=result["spawned"],
                    )
                )
            except ProgramError as exc:
                result["workstream_binding"] = {
                    "skipped": False,
                    "status": "failed_retryable",
                    "error": {"code": exc.code, "message": str(exc)},
                    "plan_id": resolved_plan_id_out,
                    "workstreams": [],
                }
            except Exception as exc:  # noqa: BLE001 — arm must not fail on binding
                result["workstream_binding"] = {
                    "skipped": False,
                    "status": "failed_retryable",
                    "error": {
                        "code": "workstream_binding_incomplete",
                        "message": str(exc)[:500],
                    },
                    "plan_id": resolved_plan_id_out,
                    "workstreams": [],
                }

        # Synthesis draft (honest refs only — no Verified).
        synthesis = self.draft_synthesis(
            program_id,
            plan_id=resolved_plan_id_out,
            round_number=int(result["session"].get("round") or 0),
            spawned=result["spawned"],
        )
        result["synthesis"] = synthesis
        return result

    def prepare_attempt(
        self,
        program_id: str,
        *,
        plan_id: str,
        task_id: str,
        workstream_id: str | None = None,
        seat_id: str | None = None,
        idempotency_key: str,
        actor: str = "operator.local",
        metadata: Mapping[str, Any] | None = None,
        retry_of: str | None = None,
    ) -> dict[str, Any]:
        """E1 — create a durable non-running Attempt for an armed plan unit.

        Does not start the research graph, issue ExecutionGrants, or mark
        Workstreams running. Authorization remains a separate start-path check.
        ``retry_of`` creates a new queued Attempt that retries a terminal prior.
        """
        if self._attempts is None:
            raise ProgramError(
                "attempts_required",
                "AttemptStore is required for prepare_attempt",
                fields=["attempts"],
            )
        if _PLAN.fullmatch(plan_id) is None:
            raise ProgramError(
                "invalid_plan_id", "plan id is invalid", fields=["plan_id"]
            )
        if _TASK.fullmatch(task_id) is None:
            raise ProgramError(
                "invalid_task_id", "task id is invalid", fields=["task_id"]
            )
        if seat_id is not None and _SEAT.fullmatch(seat_id) is None:
            raise ProgramError(
                "invalid_seat_id", "seat id is invalid", fields=["seat_id"]
            )
        if workstream_id is not None and _WS.fullmatch(workstream_id) is None:
            raise ProgramError(
                "invalid_workstream_id",
                "workstream id is invalid",
                fields=["workstream_id"],
            )
        if not isinstance(idempotency_key, str) or _IDEM.fullmatch(idempotency_key) is None:
            raise ProgramError(
                "invalid_request",
                "idempotency_key is invalid",
                fields=["idempotency_key"],
            )
        fingerprint = {
            "plan_id": plan_id,
            "task_id": task_id,
            "workstream_id": workstream_id,
            "seat_id": seat_id,
        }

        # Validate + idempotent reservation under lock (create happens outside).
        with self.programs._lock:
            plan = self._read_plan_unlocked(program_id, plan_id)
            if plan.get("status") != "executed":
                raise ProgramError(
                    "plan_not_armed",
                    "only successfully armed (executed) plans can prepare Attempts",
                    fields=["status"],
                )
            spawned = list(plan.get("spawned") or [])
            unit = None
            for item in spawned:
                if item.get("task_id") == task_id:
                    unit = item
                    break
            if unit is None:
                raise ProgramError(
                    "task_not_in_plan",
                    "task is not a spawned unit of this armed plan",
                    fields=["task_id"],
                )
            unit_seat = unit.get("seat_id")
            if seat_id is not None and unit_seat != seat_id:
                raise ProgramError(
                    "seat_plan_mismatch",
                    "seat does not match the plan's spawned unit for this task",
                    fields=["seat_id"],
                )
            resolved_seat = seat_id or (
                unit_seat if isinstance(unit_seat, str) else None
            )
            plan_round = plan.get("executed_round") or unit.get("round")

            existing = self._lookup_prepare_idem_unlocked(
                program_id, idempotency_key
            )
            if existing is not None:
                if existing.get("fingerprint") != fingerprint:
                    raise ProgramError(
                        "idempotency_conflict",
                        "prepare key bound to different input",
                        fields=["idempotency_key"],
                    )
                if existing.get("status") == "pending":
                    raise ProgramError(
                        "prepare_in_progress",
                        "prepare operation already in progress for this key",
                        fields=["idempotency_key"],
                    )
                attempt_id = str(existing["attempt_id"])
            else:
                attempt_id = None
                self._index_prepare_idem_unlocked(
                    program_id,
                    idempotency_key,
                    {"status": "pending", "fingerprint": fingerprint},
                )

        if attempt_id is None and workstream_id is not None:
            try:
                if self._workstreams is None:
                    raise ProgramError(
                        "workstreams_required",
                        "WorkstreamStore is required when workstream_id is supplied",
                        fields=["workstream_id"],
                    )
                ws = self._workstreams.get_workstream(program_id, workstream_id)
                if ws.get("plan_id") != plan_id:
                    raise ProgramError(
                        "workstream_plan_mismatch",
                        "workstream is not bound to this plan",
                        fields=["workstream_id"],
                    )
                if task_id not in (ws.get("task_ids") or []):
                    raise ProgramError(
                        "workstream_task_mismatch",
                        "task is not bound to this workstream",
                        fields=["task_id"],
                    )
                if resolved_seat is not None and resolved_seat not in (
                    ws.get("seat_ids") or []
                ):
                    raise ProgramError(
                        "workstream_seat_mismatch",
                        "seat is not bound to this workstream",
                        fields=["seat_id"],
                    )
            except Exception:
                with self.programs._lock:
                    self._clear_prepare_idem_unlocked(program_id, idempotency_key)
                raise

        if attempt_id is not None:
            attempt = self._attempts.get_attempt(
                attempt_id, program_id=program_id, task_id=task_id
            )
            return {
                "attempt": attempt,
                "plan_id": plan_id,
                "task_id": task_id,
                "seat_id": resolved_seat,
                "workstream_id": workstream_id,
                "execution_started": False,
                "authorization_granted": False,
                "research_result_produced": False,
                "recovered": True,
                "note": (
                    "Attempt already prepared for this idempotency key. "
                    "Not started; not authorized by preparation."
                ),
            }

        meta = {
            "architect_plan_id": plan_id,
            "architect_round": plan_round,
            "prepared_by": str(actor)[:200],
            "preparation": "e1_explicit",
            "workstream_id": workstream_id,
        }
        if metadata:
            for key, value in metadata.items():
                if key in meta:
                    continue
                meta[str(key)[:64]] = value

        try:
            attempt = self._attempts.create_attempt(
                program_id,
                task_id,
                metadata=meta,
                retry_of=retry_of,
            )
        except Exception:
            with self.programs._lock:
                self._clear_prepare_idem_unlocked(program_id, idempotency_key)
            raise
        if attempt.get("status") != "queued":
            with self.programs._lock:
                self._clear_prepare_idem_unlocked(program_id, idempotency_key)
            raise ProgramError(
                "corrupt_attempt",
                "prepared Attempt must begin queued",
                fields=["status"],
            )

        # Persist attempt id onto plan spawned unit + session (restart-safe).
        with self.programs._lock:
            plan = self._read_plan_unlocked(program_id, plan_id)
            spawned = list(plan.get("spawned") or [])
            updated = False
            for item in spawned:
                if item.get("task_id") == task_id:
                    item["attempt_id"] = attempt["attempt_id"]
                    updated = True
                    break
            if updated:
                plan["spawned"] = spawned
                plan["updated_at"] = _now()
                self._write_plan_unlocked(program_id, plan)
            session = self._read_session_unlocked(program_id, missing_ok=True)
            if session and isinstance(session.get("last_execution"), dict):
                last = dict(session["last_execution"])
                if last.get("plan_id") == plan_id:
                    rows = list(last.get("spawned") or [])
                    for item in rows:
                        if item.get("task_id") == task_id:
                            item["attempt_id"] = attempt["attempt_id"]
                    last["spawned"] = rows
                    session["last_execution"] = last
                    session["updated_at"] = _now()
                    self._write_session_unlocked(program_id, session)
            self._index_prepare_idem_unlocked(
                program_id,
                idempotency_key,
                {
                    "status": "completed",
                    "attempt_id": attempt["attempt_id"],
                    "fingerprint": fingerprint,
                },
            )
            self.events.append_with_event_id_unlocked(
                program_id,
                "attempt_prepared",
                event_id=_deterministic_event_id(
                    attempt["attempt_id"], "attempt_prepared", idempotency_key
                ),
                payload={
                    "attempt_id": attempt["attempt_id"],
                    "plan_id": plan_id,
                    "task_id": task_id,
                    "seat_id": resolved_seat,
                    "workstream_id": workstream_id,
                    "actor": actor,
                    "retry_of": retry_of,
                },
            )

        workstream = None
        if workstream_id is not None and self._workstreams is not None:
            workstream = self._workstreams.link_prepared_attempt(
                program_id,
                workstream_id,
                attempt_id=attempt["attempt_id"],
                task_id=task_id,
                seat_id=resolved_seat,
            )

        return {
            "attempt": attempt,
            "plan_id": plan_id,
            "task_id": task_id,
            "seat_id": resolved_seat,
            "workstream_id": workstream_id,
            "workstream": workstream,
            "execution_started": False,
            "authorization_granted": False,
            "research_result_produced": False,
            "recovered": False,
            "note": (
                "Attempt prepared in queued state. "
                "Not started; not authorized by preparation."
            ),
        }

    def prepare_fleet(
        self,
        program_id: str,
        *,
        plan_id: str,
        fleet_idempotency_key: str,
        actor: str = "operator.local",
    ) -> dict[str, Any]:
        """Prepare Attempts for every spawned unit of an armed plan.

        Partial success is preserved: failures for one seat do not roll back
        other prepared Attempts. Retries reuse per-unit prepare idempotency keys
        and never duplicate Attempts.
        """
        if not isinstance(fleet_idempotency_key, str) or _IDEM.fullmatch(
            fleet_idempotency_key
        ) is None:
            raise ProgramError(
                "invalid_request",
                "fleet_idempotency_key is invalid",
                fields=["fleet_idempotency_key"],
            )
        if _PLAN.fullmatch(plan_id) is None:
            raise ProgramError(
                "invalid_plan_id", "plan id is invalid", fields=["plan_id"]
            )
        plan = self.get_plan(program_id, plan_id)
        if plan.get("status") != "executed":
            raise ProgramError(
                "plan_not_armed",
                "only successfully armed (executed) plans can prepare a fleet",
                fields=["status"],
            )
        from programs.attempts import TERMINAL_ATTEMPT_STATUSES

        spawned = list(plan.get("spawned") or [])
        prepared: list[dict[str, Any]] = []
        failed: list[dict[str, Any]] = []
        for unit in spawned:
            task_id = unit.get("task_id")
            seat_id = unit.get("seat_id")
            if not isinstance(task_id, str):
                failed.append(
                    {
                        "task_id": task_id,
                        "seat_id": seat_id,
                        "code": "invalid_task_id",
                        "message": "spawned unit missing task_id",
                    }
                )
                continue
            unit_key = f"{fleet_idempotency_key}:{task_id}"
            if len(unit_key) > 128:
                digest = hashlib.sha256(unit_key.encode("utf-8")).hexdigest()[:24]
                unit_key = f"fleet-{digest}"
            try:
                existing_aid = unit.get("attempt_id")
                retry_of: str | None = None
                if isinstance(existing_aid, str) and _ATTEMPT.fullmatch(existing_aid):
                    if self._attempts is None:
                        raise ProgramError(
                            "attempts_required",
                            "AttemptStore is required",
                            fields=["attempts"],
                        )
                    attempt = self._attempts.get_attempt(
                        existing_aid, program_id=program_id, task_id=task_id
                    )
                    status = str(attempt.get("status") or "")
                    # Successful or still-active Attempts are recovered as-is.
                    # Failed/cancelled/interrupted seats get a fresh queued retry.
                    if status == "completed" or status not in TERMINAL_ATTEMPT_STATUSES:
                        prepared.append(
                            {
                                "task_id": task_id,
                                "seat_id": seat_id,
                                "attempt": attempt,
                                "recovered": True,
                                "execution_started": False,
                                "authorization_granted": False,
                            }
                        )
                        continue
                    retry_of = existing_aid
                    unit_key = f"{fleet_idempotency_key}:retry-{existing_aid}"
                    if len(unit_key) > 128:
                        digest = hashlib.sha256(unit_key.encode("utf-8")).hexdigest()[:24]
                        unit_key = f"fleet-{digest}"
                result = self.prepare_attempt(
                    program_id,
                    plan_id=plan_id,
                    task_id=task_id,
                    seat_id=seat_id if isinstance(seat_id, str) else None,
                    idempotency_key=unit_key,
                    actor=actor,
                    retry_of=retry_of,
                )
                prepared.append(
                    {
                        "task_id": task_id,
                        "seat_id": result.get("seat_id") or seat_id,
                        "attempt": result.get("attempt"),
                        "recovered": bool(result.get("recovered")),
                        "execution_started": False,
                        "authorization_granted": False,
                    }
                )
            except ProgramError as exc:
                failed.append(
                    {
                        "task_id": task_id,
                        "seat_id": seat_id,
                        "code": exc.code,
                        "message": str(exc),
                        "fields": list(exc.fields or []),
                    }
                )
        result = {
            "plan_id": plan_id,
            "program_id": program_id,
            "spawned_count": len(spawned),
            "prepared": prepared,
            "failed": failed,
            "prepared_count": len(prepared),
            "failed_count": len(failed),
            "partial": bool(prepared) and bool(failed),
            "all_prepared": bool(spawned) and not failed and len(prepared) == len(spawned),
            "execution_started": False,
            "authorization_granted": False,
            "note": (
                "Fleet preparation creates queued Attempts only. "
                "Issue a separate Attempt grant and start each Attempt explicitly."
            ),
        }
        try:
            self.events.append(
                program_id,
                "fleet_prepared",
                payload={
                    "plan_id": plan_id,
                    "prepared_count": result["prepared_count"],
                    "failed_count": result["failed_count"],
                    "fleet_idempotency_key": fleet_idempotency_key,
                    "actor": actor,
                },
            )
        except ProgramError:
            pass
        return result

    def list_prepared_attempts(
        self, program_id: str, *, plan_id: str
    ) -> dict[str, Any]:
        """List Attempts referenced by an armed plan's spawned units."""
        if _PLAN.fullmatch(plan_id) is None:
            raise ProgramError(
                "invalid_plan_id", "plan id is invalid", fields=["plan_id"]
            )
        if self._attempts is None:
            raise ProgramError(
                "attempts_required",
                "AttemptStore is required",
                fields=["attempts"],
            )
        plan = self.get_plan(program_id, plan_id)
        rows: list[dict[str, Any]] = []
        for item in plan.get("spawned") or []:
            aid = item.get("attempt_id")
            tid = item.get("task_id")
            if not isinstance(aid, str) or not isinstance(tid, str):
                continue
            if _ATTEMPT.fullmatch(aid) is None:
                continue
            try:
                rows.append(
                    self._attempts.get_attempt(
                        aid, program_id=program_id, task_id=tid
                    )
                )
            except ProgramError:
                continue
        return {
            "program_id": program_id,
            "plan_id": plan_id,
            "attempts": rows,
            "count": len(rows),
        }

    def draft_synthesis(
        self,
        program_id: str,
        *,
        plan_id: str | None = None,
        round_number: int | None = None,
        spawned: list[Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Store a synthesis **proposal** citing Attempt/task refs. Not Verified."""
        with self.programs._lock:
            session = self._require_enabled_unlocked(program_id)
            plan_ref = plan_id or session.get("active_plan_id")
            plan = None
            if isinstance(plan_ref, str) and plan_ref:
                try:
                    plan = self._read_plan_unlocked(program_id, plan_ref)
                except ProgramError:
                    plan = None
            pattern = (
                str(plan.get("coordination_pattern"))
                if plan
                else "independent_exploration"
            )
            rows = list(spawned or [])
            if not rows and isinstance(session.get("last_execution"), dict):
                rows = list(session["last_execution"].get("spawned") or [])

            attempt_refs: list[dict[str, Any]] = []
            for item in rows:
                attempt_refs.append(
                    {
                        "seat_id": item.get("seat_id"),
                        "task_id": item.get("task_id"),
                        "attempt_id": item.get("attempt_id"),
                        "role": item.get("role"),
                        "title": item.get("title"),
                    }
                )

            uncertainty = (
                "Plan-setup draft only (written at arm). It does not report "
                "completed Attempt findings. It is not a Verified claim and does "
                "not assert independent verification (F4)."
            )
            claim_citations = self._snapshot_claim_citations_unlocked(program_id)
            if pattern == "adversarial_review":
                summary = (
                    "Plan setup (adversarial_review): seats and tasks materialized. "
                    "Execution findings require a later execution-results draft."
                )
            elif pattern == "specialist_collaboration":
                summary = (
                    "Plan setup (specialist_collaboration): seats and tasks "
                    "materialized. Execution findings require a later "
                    "execution-results draft."
                )
            else:
                summary = (
                    "Plan setup (independent_exploration): seats and tasks "
                    "materialized. Execution findings require a later "
                    "execution-results draft."
                )

            body = {
                "kind": SYNTHESIS_KIND,
                "schema_version": SYNTHESIS_SCHEMA_VERSION,
                "draft_phase": "plan_setup",
                "synthesis_id": f"asyn-{uuid.uuid4().hex[:16]}",
                "program_id": program_id,
                "plan_id": plan_ref,
                "round": round_number
                if round_number is not None
                else int(session.get("round") or 0),
                "coordination_pattern": pattern,
                "summary": summary,
                "attempt_refs": attempt_refs,
                "claim_citations": claim_citations,
                "verified": False,
                "uncertainty": uncertainty,
                "created_at": _now(),
            }
            body["verified"] = False
            path = self.synthesis_root / f"{program_id}_{body['synthesis_id']}.json"
            path.write_text(
                json.dumps(body, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            self.events.append_unlocked(
                program_id,
                "architect_synthesis_drafted",
                seat_id=session.get("architect_seat_id"),
                payload={
                    "synthesis_id": body["synthesis_id"],
                    "plan_id": plan_ref,
                    "draft_phase": "plan_setup",
                    "verified": False,
                    "ref_count": len(attempt_refs),
                    "claim_citation_count": len(claim_citations),
                },
            )
            return dict(body)

    def draft_execution_results(
        self,
        program_id: str,
        *,
        plan_id: str,
        force: bool = False,
    ) -> dict[str, Any]:
        """Coordinator draft grounded in persisted Attempt outcomes only.

        Idempotent for a given plan + terminal outcome fingerprint. Never marks
        Verified. Does not invent provider results or measurements.
        """
        from programs.attempts import TERMINAL_ATTEMPT_STATUSES

        if _PLAN.fullmatch(plan_id) is None:
            raise ProgramError(
                "invalid_plan_id", "plan id is invalid", fields=["plan_id"]
            )
        if self._attempts is None:
            raise ProgramError(
                "attempts_required",
                "AttemptStore is required for execution-results drafts",
                fields=["attempts"],
            )

        plan = self.get_plan(program_id, plan_id)
        if plan.get("status") != "executed":
            raise ProgramError(
                "plan_not_armed",
                "execution-results drafts require an armed (executed) plan",
                fields=["status"],
            )
        spawned = list(plan.get("spawned") or [])
        seat_outcomes: list[dict[str, Any]] = []
        for item in spawned:
            task_id = item.get("task_id")
            seat_id = item.get("seat_id")
            attempt_id = item.get("attempt_id")
            row: dict[str, Any] = {
                "seat_id": seat_id,
                "task_id": task_id,
                "attempt_id": attempt_id,
                "role": item.get("role"),
                "title": item.get("title"),
                "attempt_status": None,
                "provider": "Unknown",
                "model": "Unknown",
                "provider_provenance_source": None,
            }
            if isinstance(attempt_id, str) and isinstance(task_id, str):
                try:
                    attempt = self._attempts.get_attempt(
                        attempt_id, program_id=program_id, task_id=task_id
                    )
                    row["attempt_status"] = attempt.get("status")
                    meta = attempt.get("metadata") or {}
                    prov = meta.get("runtime_provider")
                    if isinstance(prov, dict):
                        row["provider"] = prov.get("provider") or "Unknown"
                        row["model"] = prov.get("model") or "Unknown"
                        row["provider_provenance_source"] = prov.get("source")
                        row["provider_kind"] = prov.get("provider_kind")
                    row["run_id"] = attempt.get("run_id")
                    row["error"] = attempt.get("error")
                    row["output_refs"] = attempt.get("output_refs") or []
                except ProgramError:
                    row["attempt_status"] = "unavailable"
            else:
                row["attempt_status"] = "not_prepared"
            seat_outcomes.append(row)

        fingerprint_src = json.dumps(seat_outcomes, sort_keys=True, default=str)
        fingerprint = hashlib.sha256(fingerprint_src.encode("utf-8")).hexdigest()
        synthesis_id = f"asyn-{hashlib.sha256(f'execution_results:{plan_id}:{fingerprint}'.encode()).hexdigest()[:16]}"

        existing_path = self.synthesis_root / f"{program_id}_{synthesis_id}.json"
        if existing_path.is_file() and not force:
            try:
                existing = json.loads(existing_path.read_text(encoding="utf-8"))
                if isinstance(existing, dict) and existing.get("verified") is False:
                    return existing
            except (OSError, json.JSONDecodeError):
                pass

        terminal = [
            r
            for r in seat_outcomes
            if r.get("attempt_status") in TERMINAL_ATTEMPT_STATUSES
        ]
        pending = [
            r
            for r in seat_outcomes
            if r.get("attempt_status")
            in {"queued", "starting", "running", "cancel_requested", "not_prepared"}
        ]
        completed = [r for r in terminal if r.get("attempt_status") == "completed"]
        failed = [
            r
            for r in terminal
            if r.get("attempt_status") in {"failed", "cancelled", "interrupted"}
        ]

        if not terminal and pending:
            fleet_outcome = "waiting_for_attempts"
            summary = (
                "Execution results pending: prepared or running Attempts have not "
                "reached terminal states yet. No research findings are claimed."
            )
        elif completed and not failed and not pending:
            fleet_outcome = "all_seats_terminal_success"
            summary = (
                f"All {len(completed)} prepared seat Attempts completed. "
                "Coordinator comparison is provisional and not F4 Verified."
            )
        elif completed and (failed or pending):
            fleet_outcome = "partial_completion"
            summary = (
                f"Partial fleet results: {len(completed)} completed, "
                f"{len(failed)} failed/cancelled, {len(pending)} pending. "
                "Successful seats are preserved; failures remain visible."
            )
        elif failed and not completed:
            fleet_outcome = "no_successful_seat_result"
            summary = (
                f"No successful seat Attempt: {len(failed)} failed/cancelled. "
                "No scientific success is claimed."
            )
        else:
            fleet_outcome = "state_mixed"
            summary = (
                "Coordinator inspected persisted Attempt outcomes. "
                "No Verified claim is asserted."
            )

        contradictions: list[str] = []
        if len(completed) >= 2:
            contradictions.append(
                "Multiple completed seats exist; agreement is not inferred. "
                "Inspect each Attempt output independently."
            )
        if failed and completed:
            contradictions.append(
                "Fleet is mixed: completed and failed seats coexist."
            )

        uncertainty = (
            "Execution-results draft grounded only in persisted Attempt rows. "
            "Provisional. verified:false. Architect is not the independent Verifier."
        )

        with self.programs._lock:
            session = self._read_session_unlocked(program_id, missing_ok=True) or {}
            claim_citations = self._snapshot_claim_citations_unlocked(program_id)
            pattern = str(plan.get("coordination_pattern") or "independent_exploration")
            body = {
                "kind": SYNTHESIS_KIND,
                "schema_version": SYNTHESIS_SCHEMA_VERSION,
                "draft_phase": "execution_results",
                "fleet_outcome": fleet_outcome,
                "outcome_fingerprint": fingerprint,
                "synthesis_id": synthesis_id,
                "program_id": program_id,
                "plan_id": plan_id,
                "round": int(plan.get("executed_round") or session.get("round") or 0),
                "coordination_pattern": pattern,
                "summary": summary,
                "seat_outcomes": seat_outcomes,
                "attempt_refs": [
                    {
                        "seat_id": r.get("seat_id"),
                        "task_id": r.get("task_id"),
                        "attempt_id": r.get("attempt_id"),
                        "role": r.get("role"),
                        "title": r.get("title"),
                        "attempt_status": r.get("attempt_status"),
                    }
                    for r in seat_outcomes
                ],
                "contradictions": contradictions,
                "claim_citations": claim_citations,
                "verified": False,
                "uncertainty": uncertainty,
                "created_at": _now(),
            }
            body["verified"] = False
            path = self.synthesis_root / f"{program_id}_{body['synthesis_id']}.json"
            path.write_text(
                json.dumps(body, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            self.events.append_unlocked(
                program_id,
                "architect_execution_results_drafted",
                seat_id=session.get("architect_seat_id"),
                payload={
                    "synthesis_id": body["synthesis_id"],
                    "plan_id": plan_id,
                    "draft_phase": "execution_results",
                    "fleet_outcome": fleet_outcome,
                    "verified": False,
                    "terminal_count": len(terminal),
                    "completed_count": len(completed),
                    "failed_count": len(failed),
                },
            )
            return dict(body)

    def notify_attempt_terminal(self, program_id: str, attempt_id: str) -> None:
        """Best-effort: refresh execution-results draft when a plan Attempt ends."""
        if _ATTEMPT.fullmatch(attempt_id) is None:
            return
        try:
            plans = self.list_plans(program_id)
        except ProgramError:
            return
        for plan in plans:
            if plan.get("status") != "executed":
                continue
            spawned = list(plan.get("spawned") or [])
            if not any(item.get("attempt_id") == attempt_id for item in spawned):
                continue
            prepared = [
                item
                for item in spawned
                if isinstance(item.get("attempt_id"), str)
            ]
            if not prepared:
                continue
            # Refresh when every prepared unit is terminal, or always refresh
            # so partial fleets get an honest draft.
            try:
                self.draft_execution_results(
                    program_id, plan_id=str(plan["plan_id"])
                )
            except ProgramError:
                return
            return

    def _snapshot_claim_citations_unlocked(self, program_id: str) -> list[dict[str, Any]]:
        """Pin claim id + head version while the program lock is already held.

        Reads ledger files directly. ``ClaimStore.list_claims`` takes the same
        lock and would deadlock. Status is a read; ``verified`` on the draft
        stays false even when a cited claim is Verified.
        """
        root = self.programs.root / "claims"
        if not root.is_dir():
            return []
        rows: list[dict[str, Any]] = []
        for path in sorted(root.glob("claim-*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(data, dict) or data.get("kind") != CLAIM_KIND:
                continue
            if data.get("program_id") != program_id:
                continue
            version_id = data.get("head_version_id")
            claim_id = data.get("claim_id")
            if not isinstance(claim_id, str) or not isinstance(version_id, str):
                continue
            if not version_id:
                continue
            rows.append(
                {
                    "claim_id": claim_id,
                    "claim_version_id": version_id,
                    "status": data.get("status"),
                    "entity_version": data.get("entity_version"),
                }
            )
        rows.sort(key=lambda item: str(item.get("claim_id") or ""))
        return rows

    def list_synthesis(self, program_id: str) -> list[dict[str, Any]]:
        with self.programs._lock:
            self.programs._read_program(program_id)
            rows: list[dict[str, Any]] = []
            for path in sorted(self.synthesis_root.glob(f"{program_id}_asyn-*.json")):
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                if isinstance(data, dict) and data.get("program_id") == program_id:
                    rows.append(data)
            return rows


    def _execute_plan_unlocked(
        self,
        program_id: str,
        session: dict[str, Any],
        plan: dict[str, Any],
        *,
        round_number: int,
    ) -> list[dict[str, Any]]:
        """Create worker seats + tasks only. Attempts are prepared separately (E1)."""
        program = self.programs._read_program(program_id)
        pattern = str(plan["coordination_pattern"])
        intents = list(plan.get("seat_intents") or [])
        spawned: list[dict[str, Any]] = []

        # Remaining capacity excludes Architect seat from worker budget honesty:
        # Architect already occupies one slot; intents must fit remaining.
        existing_ids = self.programs.list_seat_ids_unlocked(program_id)
        non_archived = 0
        for sid in existing_ids:
            try:
                row = self.seats._read_seat_unlocked(sid)
            except ProgramError:
                continue
            if row.get("program_id") == program_id and row.get("status") != "archived":
                non_archived += 1
        cap = resolve_max_seats(program)
        remaining = max(0, cap - non_archived)
        if len(intents) > remaining:
            raise ProgramError(
                "seat_cap_exceeded",
                f"plan needs {len(intents)} seats but only {remaining} remain (cap {cap})",
                fields=["seat_intents"],
            )

        for index, intent in enumerate(intents):
            role = str(intent["role"])
            if role in RESERVED_SEAT_ROLES or role == "architect":
                raise ProgramError(
                    "architect_recursion_forbidden",
                    "Architect cannot create architect seats",
                    fields=["seat_intents", "role"],
                )
            title = str(intent["title"])
            mandate = str(intent["mandate"])
            task_title = str(intent.get("task_title") or title)
            task_instructions = str(intent.get("task_instructions") or mandate)

            assert_can_create_seat(program, current_non_archived_count=non_archived)
            seat_id = f"seat-{uuid.uuid4().hex[:16]}"
            now = _now()
            seat_body = {
                "kind": "research_seat",
                "schema_version": 1,
                "seat_id": seat_id,
                "program_id": program_id,
                "workspace": self.workspace,
                "role": role,
                "title": title,
                "mandate": mandate,
                "status": "active",
                "capabilities": [],
                "model_policy": {"mode": "workspace_default"},
                "assigned_task_ids": [],
                "metadata": {
                    "architect_spawned": True,
                    "architect_plan_id": plan["plan_id"],
                    "architect_round": round_number,
                    "coordination_pattern": pattern,
                    "intent_index": index,
                },
                "created_at": now,
                "updated_at": now,
                "deactivated_at": None,
            }
            # Adversarial: tag proposer vs red_team.
            if pattern == "adversarial_review":
                seat_body["metadata"]["adversarial_side"] = (
                    "proposer" if role != "red_team" else "red_team"
                )
            self.seats._write_seat_unlocked(seat_id, seat_body)
            self.programs.append_seat_id_unlocked(program_id, seat_id)
            non_archived += 1
            self.events.append_unlocked(
                program_id,
                "seat_created",
                seat_id=seat_id,
                payload={
                    "role": role,
                    "status": "active",
                    "architect_plan_id": plan["plan_id"],
                },
            )

            task_meta: dict[str, Any] = {
                "architect_plan_id": plan["plan_id"],
                "architect_round": round_number,
                "coordination_pattern": pattern,
            }
            deliverables = intent.get("declared_deliverables")
            if isinstance(deliverables, list):
                task_meta["declared_deliverables"] = [
                    str(item)[:500] for item in deliverables if isinstance(item, str)
                ]

            task = self.programs.create_task_unlocked(
                program_id,
                title=task_title,
                description=f"Architect round {round_number}: {title}",
                instructions=task_instructions,
                status="ready",
                metadata=task_meta,
                seat_id=seat_id,
            )
            seat_body["assigned_task_ids"] = [task["task_id"]]
            seat_body["updated_at"] = _now()
            self.seats._write_seat_unlocked(seat_id, seat_body)
            self.events.append_unlocked(
                program_id,
                "task_assigned",
                seat_id=seat_id,
                task_id=task["task_id"],
                payload={"architect": True},
            )
            self.events.append_unlocked(
                program_id,
                "architect_task_assigned",
                seat_id=seat_id,
                task_id=task["task_id"],
                payload={
                    "plan_id": plan["plan_id"],
                    "round": round_number,
                    "role": role,
                },
            )

            # attempt_id stays None until explicit prepare_attempt.
            spawned.append(
                {
                    "seat_id": seat_id,
                    "task_id": task["task_id"],
                    "attempt_id": None,
                    "role": role,
                    "title": title,
                    "plan_id": plan["plan_id"],
                    "round": round_number,
                }
            )

        return spawned


    def _session_path(self, program_id: str) -> Path:
        if _PROGRAM.fullmatch(program_id) is None:
            raise ProgramError(
                "invalid_program_id", "program id is invalid", fields=["program_id"]
            )
        return self.root / f"{program_id}.json"

    def _plans_dir(self, program_id: str) -> Path:
        path = self.plans_root / program_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _plan_path(self, program_id: str, plan_id: str) -> Path:
        if _PLAN.fullmatch(plan_id) is None:
            raise ProgramError(
                "invalid_plan_id", "plan id is invalid", fields=["plan_id"]
            )
        return self._plans_dir(program_id) / f"{plan_id}.json"

    def _read_session_unlocked(
        self, program_id: str, *, missing_ok: bool = False
    ) -> dict[str, Any] | None:
        path = self._session_path(program_id)
        if not path.is_file():
            if missing_ok:
                return None
            raise ProgramError(
                "architect_not_enabled",
                "Architect is not enabled for this program",
                fields=["program_id"],
            )
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ProgramError(
                "corrupt_architect_session", "architect session could not be read"
            ) from exc
        if not isinstance(data, dict) or data.get("kind") != SESSION_KIND:
            raise ProgramError(
                "corrupt_architect_session", "architect session payload is invalid"
            )
        return data

    def _prepare_idem_path(self, program_id: str):
        path = self.root / program_id / "indexes"
        path.mkdir(parents=True, exist_ok=True)
        return path / "_prepare_idempotency.json"

    def _lookup_prepare_idem_unlocked(
        self, program_id: str, key: str
    ) -> dict[str, Any] | None:
        path = self._prepare_idem_path(program_id)
        if not path.is_file():
            return None
        data = read_json_object(path, corrupt_code="corrupt_architect")
        row = data.get(key)
        return dict(row) if isinstance(row, dict) else None

    def _index_prepare_idem_unlocked(
        self, program_id: str, key: str, body: Mapping[str, Any]
    ) -> None:
        path = self._prepare_idem_path(program_id)
        data: dict[str, Any] = {}
        if path.is_file():
            try:
                data = read_json_object(path, corrupt_code="corrupt_architect")
            except ProgramError:
                data = {}
        data[key] = dict(body)
        atomic_write_json(path, data)

    def _clear_prepare_idem_unlocked(self, program_id: str, key: str) -> None:
        path = self._prepare_idem_path(program_id)
        if not path.is_file():
            return
        try:
            data = read_json_object(path, corrupt_code="corrupt_architect")
        except ProgramError:
            return
        if key in data:
            del data[key]
            atomic_write_json(path, data)

    def _write_session_unlocked(self, program_id: str, body: dict[str, Any]) -> None:
        path = self._session_path(program_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(body, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        tmp.replace(path)

    def _read_plan_unlocked(self, program_id: str, plan_id: str) -> dict[str, Any]:
        path = self._plan_path(program_id, plan_id)
        if not path.is_file():
            raise ProgramError(
                "unknown_plan", "architect plan was not found", fields=["plan_id"]
            )
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ProgramError("corrupt_plan", "plan could not be read") from exc
        if not isinstance(data, dict) or data.get("kind") != PLAN_KIND:
            raise ProgramError("corrupt_plan", "plan payload is invalid")
        if data.get("program_id") != program_id:
            raise ProgramError("unknown_plan", "plan not in this program", fields=["plan_id"])
        return data

    def _write_plan_unlocked(self, program_id: str, body: dict[str, Any]) -> None:
        plan_id = str(body["plan_id"])
        path = self._plan_path(program_id, plan_id)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(body, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        tmp.replace(path)

    def _iter_plans_unlocked(self, program_id: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for path in self._plans_dir(program_id).glob("aplan-*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(data, dict) and data.get("program_id") == program_id:
                rows.append(data)
        return rows

    def _find_architect_seat_unlocked(
        self, program_id: str
    ) -> dict[str, Any] | None:
        for sid in self.programs.list_seat_ids_unlocked(program_id):
            try:
                row = self.seats._read_seat_unlocked(sid)
            except ProgramError:
                continue
            if row.get("program_id") != program_id:
                continue
            if row.get("role") == "architect":
                return row
        return None

    def _require_enabled_unlocked(self, program_id: str) -> dict[str, Any]:
        session = self._read_session_unlocked(program_id, missing_ok=False)
        if not session.get("enabled"):
            raise ProgramError(
                "architect_not_enabled",
                "Architect is not enabled for this program",
                fields=["program_id"],
            )
        return session

    def _require_active_architect_unlocked(self, program_id: str) -> dict[str, Any]:
        session = self._require_enabled_unlocked(program_id)
        seat_id = session.get("architect_seat_id")
        if not isinstance(seat_id, str):
            raise ProgramError(
                "architect_not_active",
                "Architect seat is missing",
                fields=["architect_seat_id"],
            )
        seat = self.seats._load_scoped_unlocked(program_id, seat_id)
        if seat.get("status") != "active":
            raise ProgramError(
                "architect_not_active",
                "Architect seat is not active",
                fields=["status"],
            )
        return session

    def _public_session_unlocked(
        self, program_id: str, session: dict[str, Any]
    ) -> dict[str, Any]:
        program = self.programs._read_program(program_id)
        seat_public = None
        seat_id = session.get("architect_seat_id")
        if isinstance(seat_id, str):
            try:
                seat = self.seats._load_scoped_unlocked(program_id, seat_id)
                seat_public = {
                    "seat_id": seat.get("seat_id"),
                    "role": seat.get("role"),
                    "title": seat.get("title"),
                    "mandate": seat.get("mandate"),
                    "status": seat.get("status"),
                }
            except ProgramError:
                seat_public = None
        return {
            "kind": SESSION_KIND,
            "schema_version": SESSION_SCHEMA_VERSION,
            "program_id": program_id,
            "architect_seat_id": session.get("architect_seat_id"),
            "enabled": bool(session.get("enabled")),
            "armed": bool(session.get("armed")),
            "approval_required_for_plan": bool(
                session.get("approval_required_for_plan", True)
            ),
            "execution_mode": (
                session.get("execution_mode")
                if session.get("execution_mode") in {
                    "ASK",
                    "AUTONOMOUS_WITHIN_LIMITS",
                    "SINGLE_AGENT_ONLY",
                }
                else "ASK"
            ),
            "active_plan_id": session.get("active_plan_id"),
            "round": int(session.get("round") or 0),
            "max_rounds": resolve_max_rounds(program),
            "termination_reason": session.get("termination_reason"),
            "last_execution": session.get("last_execution"),
            "seat": seat_public,
            "updated_at": session.get("updated_at"),
        }




def resolve_max_rounds(program: Mapping[str, Any]) -> int:
    """``null`` → default 3; hard ceiling 16. Never silently raise the cap."""
    budgets = program.get("budgets") if isinstance(program.get("budgets"), dict) else {}
    raw = budgets.get("max_rounds")
    if raw is None:
        return DEFAULT_MAX_ROUNDS
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        raise ProgramError(
            "invalid_request",
            "max_rounds is invalid",
            fields=["budgets", "max_rounds"],
        )
    return min(raw, HARD_CEILING_MAX_ROUNDS)


def validate_plan(
    plan: Mapping[str, Any],
    *,
    program: Mapping[str, Any],
) -> None:
    """Raise on invalid / unsafe plans (A2 invalid-plan tests)."""
    if plan.get("kind") != PLAN_KIND:
        raise ProgramError("invalid_plan", "plan kind is invalid", fields=["kind"])
    pattern = plan.get("coordination_pattern")
    if pattern not in COORDINATION_PATTERNS:
        raise ProgramError(
            "invalid_coordination_pattern",
            "coordination_pattern is not recognised",
            fields=["coordination_pattern"],
        )
    intents = plan.get("seat_intents")
    if not isinstance(intents, list) or not intents:
        raise ProgramError(
            "invalid_plan",
            "seat_intents must be a non-empty list",
            fields=["seat_intents"],
        )
    if len(intents) > HARD_CEILING_MAX_ROUNDS:  # reuse small ceiling for intents
        raise ProgramError(
            "invalid_plan",
            "too many seat_intents",
            fields=["seat_intents"],
        )

    # Capacity: intents must fit under remaining seats (architect may already exist).
    cap = resolve_max_seats(program)
    # Conservative: intents alone cannot exceed max_seats (architect also counts when enabled).
    if len(intents) > cap:
        raise ProgramError(
            "seat_cap_exceeded",
            f"seat_intents length {len(intents)} exceeds max_seats {cap}",
            fields=["seat_intents"],
        )

    for index, intent in enumerate(intents):
        if not isinstance(intent, Mapping):
            raise ProgramError(
                "invalid_plan",
                "seat_intent must be an object",
                fields=["seat_intents", str(index)],
            )
        role = intent.get("role")
        if not isinstance(role, str) or role not in _WORKER_ROLES:
            raise ProgramError(
                "invalid_plan",
                "seat_intent role must be a non-architect worker role",
                fields=["seat_intents", "role"],
            )
        if role in RESERVED_SEAT_ROLES:
            raise ProgramError(
                "architect_recursion_forbidden",
                "Architect cannot propose architect seats",
                fields=["seat_intents", "role"],
            )
        for field in ("title", "mandate"):
            value = intent.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ProgramError(
                    "invalid_plan",
                    f"seat_intent.{field} is required",
                    fields=["seat_intents", field],
                )
        _reject_secret_keys(intent, path=f"seat_intents[{index}]")

    if pattern == "adversarial_review":
        roles = [str(item.get("role")) for item in intents]
        if "red_team" not in roles:
            raise ProgramError(
                "invalid_plan",
                "adversarial_review requires a red_team seat_intent",
                fields=["seat_intents"],
            )
        if len(intents) < 2:
            raise ProgramError(
                "invalid_plan",
                "adversarial_review requires proposer and red_team intents",
                fields=["seat_intents"],
            )

    if pattern == "specialist_collaboration":
        _assert_specialist_isolation_safe(plan)

    summary = plan.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        raise ProgramError(
            "invalid_plan", "summary is required", fields=["summary"]
        )


def _assert_specialist_isolation_safe(plan: Mapping[str, Any]) -> None:
    """Refuse peer-bleed: only explicit declared_deliverables strings allowed."""
    intents = plan.get("seat_intents") or []
    for index, intent in enumerate(intents):
        if not isinstance(intent, Mapping):
            continue
        raw = intent.get("declared_deliverables")
        if raw is None:
            continue
        if not isinstance(raw, list):
            raise ProgramError(
                "isolation_unsafe",
                "declared_deliverables must be a list of artifact ref strings",
                fields=["seat_intents", "declared_deliverables"],
            )
        for item in raw:
            if not isinstance(item, str) or not item.strip():
                raise ProgramError(
                    "isolation_unsafe",
                    "deliverable refs must be non-empty strings",
                    fields=["seat_intents", "declared_deliverables"],
                )
            # Refuse raw peer chat/event injection markers.
            lower = item.lower()
            if any(
                token in lower
                for token in (
                    "peer_event",
                    "peer_chat",
                    "raw_events",
                    "attempt_events:",
                    "conversation:",
                )
            ):
                raise ProgramError(
                    "isolation_unsafe",
                    "specialist deliverable injection cannot include peer chat/events",
                    fields=["seat_intents", "declared_deliverables"],
                )
            if index == 0 and "inherit_all_peer" in lower:
                raise ProgramError(
                    "isolation_unsafe",
                    "cannot inherit all peer artifacts",
                    fields=["seat_intents", "declared_deliverables"],
                )


def _build_plan_document(
    *,
    program_id: str,
    summary: str,
    seat_intents: list[Mapping[str, Any]],
    coordination_pattern: str,
    revision_of: str | None,
    round_hint: int,
    metadata: dict[str, Any] | None,
    program: Mapping[str, Any],
) -> dict[str, Any]:
    plan_id = f"aplan-{uuid.uuid4().hex[:16]}"
    body = {
        "kind": PLAN_KIND,
        "schema_version": PLAN_SCHEMA_VERSION,
        "plan_id": plan_id,
        "program_id": program_id,
        "coordination_pattern": coordination_pattern,
        "status": "proposed",
        "round": max(1, int(round_hint)),
        "summary": _require_text(summary, "summary", max_len=_SUMMARY_MAX),
        "seat_intents": _normalise_seat_intents(seat_intents),
        "revision_of": revision_of,
        "created_at": _now(),
        "updated_at": _now(),
        "approved_at": None,
        "approved_by": None,
        "metadata": _normalise_metadata(metadata),
    }
    validate_plan(body, program=program)
    return body


def _normalise_seat_intents(raw: object) -> list[dict[str, Any]]:
    if not isinstance(raw, list) or not raw:
        raise ProgramError(
            "invalid_plan",
            "seat_intents must be a non-empty list",
            fields=["seat_intents"],
        )
    if len(raw) > 16:
        raise ProgramError(
            "invalid_plan", "too many seat_intents", fields=["seat_intents"]
        )
    out: list[dict[str, Any]] = []
    for index, item in enumerate(raw):
        if not isinstance(item, Mapping):
            raise ProgramError(
                "invalid_plan",
                "seat_intent must be an object",
                fields=["seat_intents", str(index)],
            )
        role = item.get("role")
        if not isinstance(role, str) or role.strip() not in _WORKER_ROLES:
            raise ProgramError(
                "invalid_plan",
                "seat_intent role must be a non-architect worker role",
                fields=["seat_intents", "role"],
            )
        role_clean = role.strip()
        if role_clean in RESERVED_SEAT_ROLES:
            raise ProgramError(
                "architect_recursion_forbidden",
                "Architect cannot propose architect seats",
                fields=["seat_intents", "role"],
            )
        entry: dict[str, Any] = {
            "role": role_clean,
            "title": _require_text(item.get("title"), "title", max_len=_TITLE_MAX),
            "mandate": _require_text(
                item.get("mandate"), "mandate", max_len=_MANDATE_MAX
            ),
            "task_title": _optional_text(
                item.get("task_title"), "task_title", max_len=_TITLE_MAX
            )
            or _require_text(item.get("title"), "title", max_len=_TITLE_MAX),
            "task_instructions": _optional_text(
                item.get("task_instructions"),
                "task_instructions",
                max_len=_INSTRUCTIONS_MAX,
            )
            or _require_text(item.get("mandate"), "mandate", max_len=_MANDATE_MAX),
        }
        if "declared_deliverables" in item and item["declared_deliverables"] is not None:
            raw_del = item["declared_deliverables"]
            if not isinstance(raw_del, list):
                raise ProgramError(
                    "invalid_plan",
                    "declared_deliverables must be a list",
                    fields=["declared_deliverables"],
                )
            entry["declared_deliverables"] = [
                str(d).strip()[:500] for d in raw_del if isinstance(d, str) and d.strip()
            ]
        _reject_secret_keys(entry, path=f"seat_intents[{index}]")
        out.append(entry)
    return out


def _deterministic_event_id(*parts: str) -> str:
    import hashlib

    digest = hashlib.sha256(":".join(parts).encode("utf-8")).hexdigest()[:16]
    return f"pevt-{digest}"


def _public_plan(body: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "kind": body.get("kind"),
        "schema_version": body.get("schema_version"),
        "plan_id": body.get("plan_id"),
        "program_id": body.get("program_id"),
        "coordination_pattern": body.get("coordination_pattern"),
        "status": body.get("status"),
        "round": body.get("round"),
        "summary": body.get("summary"),
        "seat_intents": list(body.get("seat_intents") or []),
        "revision_of": body.get("revision_of"),
        "created_at": body.get("created_at"),
        "updated_at": body.get("updated_at"),
        "approved_at": body.get("approved_at"),
        "approved_by": body.get("approved_by"),
        "executed_round": body.get("executed_round"),
        "spawned": body.get("spawned"),
        "metadata": dict(body.get("metadata") or {}),
    }


def _require_text(value: object, field: str, *, max_len: int) -> str:
    if not isinstance(value, str):
        raise ProgramError("invalid_request", f"{field} is required", fields=[field])
    clean = value.strip()
    if not clean:
        raise ProgramError("invalid_request", f"{field} is required", fields=[field])
    if len(clean) > max_len:
        raise ProgramError("invalid_request", f"{field} is too long", fields=[field])
    return clean


def _optional_text(value: object, field: str, *, max_len: int) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ProgramError("invalid_request", f"{field} must be a string", fields=[field])
    clean = value.strip()
    if not clean:
        return None
    if len(clean) > max_len:
        raise ProgramError("invalid_request", f"{field} is too long", fields=[field])
    return clean


def _normalise_metadata(raw: object) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ProgramError(
            "invalid_request", "metadata must be an object", fields=["metadata"]
        )
    _reject_secret_keys(raw, path="metadata")
    try:
        encoded = json.dumps(raw)
    except (TypeError, ValueError) as exc:
        raise ProgramError(
            "invalid_request",
            "metadata must be JSON-serialisable",
            fields=["metadata"],
        ) from exc
    if len(encoded) > 16_384:
        raise ProgramError(
            "invalid_request", "metadata is too large", fields=["metadata"]
        )
    return dict(raw)


def _reject_secret_keys(value: object, *, path: str) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            key_l = str(key).lower().replace("-", "_")
            if any(fragment in key_l for fragment in _SECRET_KEY_FRAGMENTS):
                raise ProgramError(
                    "secrets_forbidden",
                    f"secrets are forbidden ({path}.{key})",
                    fields=["metadata"],
                )
            _reject_secret_keys(child, path=f"{path}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _reject_secret_keys(child, path=f"{path}[{index}]")


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


__all__ = [
    "COORDINATION_PATTERNS",
    "DEFAULT_MAX_ROUNDS",
    "HARD_CEILING_MAX_ROUNDS",
    "PLAN_KIND",
    "PLAN_STATUSES",
    "SESSION_KIND",
    "ArchitectStore",
    "resolve_max_rounds",
    "validate_plan",
]
