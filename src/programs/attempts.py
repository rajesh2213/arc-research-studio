"""Attempt domain + persistence (F2).

Attempts are workspace-scoped execution tries for a Task. Each Attempt is a
standalone JSON file under ``programs/attempts/``; the parent Task keeps an
ordered ``attempt_ids`` index under the program lock.

This module does **not** start runs or talk to RuntimeAdapter — Agents B/C
reconcile status from RunManager and call ``transition`` / ``bind_run``.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import uuid
from pathlib import Path
from typing import Any

from programs.concurrency import (
    check_can_create_attempt_unlocked,
    seat_is_assignable,
)
from programs.events import ProgramEventStore
from programs.json_io import draft_pending_event, read_json_object
from programs.store import ProgramError, ProgramStore

_ATTEMPT = re.compile(r"^att-[a-z0-9]{8,32}\Z")
_RUN = re.compile(r"^run-[a-z0-9]{8,32}\Z")
_SEAT = re.compile(r"^seat-[a-z0-9]{8,32}\Z")

ATTEMPT_KIND = "research_attempt"
ATTEMPT_SCHEMA_VERSION = 1

ATTEMPT_STATUSES = frozenset(
    {
        "queued",
        "starting",
        "running",
        "cancel_requested",
        "completed",
        "failed",
        "cancelled",
        "interrupted",
    }
)
TERMINAL_ATTEMPT_STATUSES = frozenset(
    {"completed", "failed", "cancelled", "interrupted"}
)
NON_TERMINAL_ATTEMPT_STATUSES = frozenset(
    {"queued", "starting", "running", "cancel_requested"}
)

EXECUTION_KINDS = frozenset({"research_run", "lab_session"})
F2_SUPPORTED_EXECUTION_KINDS = frozenset({"research_run"})
PLACEMENTS = frozenset({"local"})

OUTPUT_REF_KINDS = frozenset(
    {"run_report", "run_artifact", "stored_artifact", "event_cursor"}
)

DEFAULT_MAX_ATTEMPTS_PER_TASK = 3
HARD_CEILING_MAX_ATTEMPTS = 5

# Identity (same status) allowed by transition paths; terminals have no outbound edges.
_ATTEMPT_TRANSITIONS: dict[str, frozenset[str]] = {
    "queued": frozenset({"starting", "cancelled", "failed"}),
    "starting": frozenset(
        {"running", "cancel_requested", "failed", "cancelled", "interrupted"}
    ),
    "running": frozenset(
        {"cancel_requested", "completed", "failed", "cancelled", "interrupted"}
    ),
    "cancel_requested": frozenset(
        {"cancelled", "failed", "completed", "interrupted"}
    ),
    "completed": frozenset(),
    # E2.1: settlement may restore queued only when no run was ever bound.
    "failed": frozenset({"queued"}),
    "cancelled": frozenset(),
    "interrupted": frozenset(),
}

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


class AttemptStore:
    """Attempt CRUD + lifecycle under a workspace ProgramStore lock."""

    def __init__(
        self,
        workspace_root: Path | ProgramStore,
        *,
        workspace: str | None = None,
    ) -> None:
        if isinstance(workspace_root, ProgramStore):
            self.programs = workspace_root
            self.workspace_root = self.programs.workspace_root
        else:
            self.workspace_root = Path(workspace_root)
            self.programs = ProgramStore(self.workspace_root)
        self.workspace = workspace or self.workspace_root.name
        self.root = self.programs.root / "attempts"
        self.root.mkdir(parents=True, exist_ok=True)
        self.events = ProgramEventStore(self.programs)
        self._seats: Any | None = None
        self._workstreams: Any | None = None
        self._architect: Any | None = None

    def bind_seats(self, seats: Any) -> None:
        """Optional SeatStore for seat-status checks on create."""
        self._seats = seats

    def bind_workstreams(self, workstreams: Any) -> None:
        """Optional M5 WorkstreamStore for Attempt → Workstream status sync."""
        self._workstreams = workstreams

    def bind_architect(self, architect: Any) -> None:
        """Optional ArchitectStore for post-terminal coordinator refresh."""
        self._architect = architect

    def record_provider_provenance(
        self,
        attempt_id: str,
        *,
        program_id: str | None = None,
        task_id: str | None = None,
        provider: str | None = None,
        model: str | None = None,
        provider_kind: str | None = None,
        locality: str | None = None,
        source: str = "workspace_default_route",
    ) -> dict[str, Any]:
        """Persist truthful runtime provider/model identity onto Attempt metadata."""
        patch = {
            "runtime_provider": {
                "provider": provider or "Unknown",
                "model": model or "Unknown",
                "provider_kind": provider_kind or "Unknown",
                "locality": locality or "Unknown",
                "source": source,
                "captured_at": _now(),
            }
        }
        return self.transition(
            attempt_id,
            # identity transition: keep current status
            self.get_attempt(attempt_id, program_id=program_id, task_id=task_id)["status"],
            program_id=program_id,
            task_id=task_id,
            metadata_patch=patch,
        )


    def create_attempt(
        self,
        program_id: str,
        task_id: str,
        *,
        execution_kind: str = "research_run",
        placement: str = "local",
        retry_of: str | None = None,
        metadata: dict[str, Any] | None = None,
        max_attempts: int | None = None,
    ) -> dict[str, Any]:
        if execution_kind not in EXECUTION_KINDS:
            raise ProgramError(
                "invalid_execution_kind",
                "execution_kind is not recognised",
                fields=["execution_kind"],
            )
        if execution_kind not in F2_SUPPORTED_EXECUTION_KINDS:
            raise ProgramError(
                "unsupported_execution_kind",
                "lab_session attempts are not supported in F2",
                fields=["execution_kind"],
            )
        if placement not in PLACEMENTS:
            raise ProgramError(
                "invalid_placement",
                "placement is not recognised",
                fields=["placement"],
            )
        if retry_of is not None and _ATTEMPT.fullmatch(retry_of) is None:
            raise ProgramError(
                "invalid_attempt_id",
                "retry_of attempt id is invalid",
                fields=["retry_of"],
            )
        meta = _normalise_attempt_metadata(metadata)
        cap = _resolve_attempt_cap(max_attempts)

        with self.programs._lock:
            # Validates program + task exist and are workspace-local.
            program_body = self.programs._read_program(program_id)
            task = self.programs._find_task(program_body, task_id)
            existing_ids = [
                str(item)
                for item in (task.get("attempt_ids") or [])
                if isinstance(item, str)
            ]
            if len(existing_ids) >= cap:
                raise ProgramError(
                    "attempt_cap_exceeded",
                    f"task already has {len(existing_ids)} attempts (cap {cap})",
                    fields=["task_id"],
                )

            if retry_of is not None:
                prior = self._read_attempt_unlocked(retry_of)
                if prior.get("program_id") != program_id or prior.get("task_id") != task_id:
                    raise ProgramError(
                        "retry_mismatch",
                        "retry_of does not belong to this task",
                        fields=["retry_of"],
                    )
                if prior.get("status") not in TERMINAL_ATTEMPT_STATUSES:
                    raise ProgramError(
                        "retry_not_terminal",
                        "only terminal attempts can be retried",
                        fields=["retry_of"],
                    )

            active = self._find_active_unlocked(program_id, task_id, existing_ids)
            if active is not None:
                raise ProgramError(
                    "active_attempt_exists",
                    "task already has a non-terminal attempt",
                    fields=["attempt_id"],
                )

            # F3a: copy seat_id from Task at create; immutable thereafter.
            # Pre-F3a tasks omit seat_id → None (still valid).
            seat_id = _optional_seat_id(task.get("seat_id"))
            if seat_id is not None:
                seat_status = self._seat_status_unlocked(program_id, seat_id)
                if seat_status is not None and not seat_is_assignable(seat_status):
                    raise ProgramError(
                        "seat_not_active",
                        "cannot create attempts for an inactive or archived seat",
                        fields=["seat_id"],
                    )

            # Program / seat concurrency gates (same lock as index write).
            check_can_create_attempt_unlocked(
                self, program_id, task_id, seat_id=seat_id
            )

            attempt_id = f"att-{uuid.uuid4().hex[:16]}"
            now = _now()
            body = {
                "kind": ATTEMPT_KIND,
                "schema_version": ATTEMPT_SCHEMA_VERSION,
                "attempt_id": attempt_id,
                "program_id": program_id,
                "task_id": task_id,
                "seat_id": seat_id,
                "workspace": self.workspace,
                "status": "queued",
                "execution_kind": execution_kind,
                "placement": placement,
                "runtime_execution_id": None,
                "run_id": None,
                "lab_session_id": None,
                "retry_of": retry_of,
                "attempt_number": len(existing_ids) + 1,
                "error": None,
                "output_refs": [],
                "metadata": meta,
                "created_at": now,
                "updated_at": now,
                "started_at": None,
                "finished_at": None,
            }
            self._write_attempt_unlocked(attempt_id, body)
            self.programs.append_attempt_id_unlocked(program_id, task_id, attempt_id)
            if seat_id is not None:
                self.events.append_unlocked(
                    program_id,
                    "attempt_linked",
                    seat_id=seat_id,
                    task_id=task_id,
                    attempt_id=attempt_id,
                    payload={},
                )
            return _public_attempt(body)

    def find_by_run_id(self, run_id: str) -> dict[str, Any] | None:
        """Locate the Attempt bound to ``run_id`` (workspace-local). Read-only."""
        if not isinstance(run_id, str) or _RUN.fullmatch(run_id) is None:
            return None
        with self.programs._lock:
            for path in sorted(self.root.glob("att-*.json")):
                try:
                    body = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                if not isinstance(body, dict) or body.get("kind") != ATTEMPT_KIND:
                    continue
                if body.get("workspace") != self.workspace:
                    continue
                if body.get("run_id") == run_id or body.get("runtime_execution_id") == run_id:
                    return _public_attempt(body)
        return None

    def get_attempt(
        self,
        attempt_id: str,
        *,
        program_id: str | None = None,
        task_id: str | None = None,
    ) -> dict[str, Any]:
        with self.programs._lock:
            body = self._read_attempt_unlocked(attempt_id)
            if program_id is not None and body.get("program_id") != program_id:
                raise ProgramError(
                    "unknown_attempt",
                    "attempt was not found",
                    fields=["attempt_id"],
                )
            if task_id is not None and body.get("task_id") != task_id:
                raise ProgramError(
                    "unknown_attempt",
                    "attempt was not found",
                    fields=["attempt_id"],
                )
            if body.get("workspace") != self.workspace:
                raise ProgramError(
                    "unknown_attempt",
                    "attempt was not found",
                    fields=["attempt_id"],
                )
            return _public_attempt(body)

    def list_attempts(self, program_id: str, task_id: str) -> list[dict[str, Any]]:
        with self.programs._lock:
            body = self.programs._read_program(program_id)
            task = self.programs._find_task(body, task_id)
            ids = [
                str(item)
                for item in (task.get("attempt_ids") or [])
                if isinstance(item, str)
            ]
            rows: list[dict[str, Any]] = []
            for attempt_id in ids:
                try:
                    attempt = self._read_attempt_unlocked(attempt_id)
                except ProgramError:
                    continue
                if (
                    attempt.get("program_id") != program_id
                    or attempt.get("task_id") != task_id
                    or attempt.get("workspace") != self.workspace
                ):
                    continue
                rows.append(_public_attempt(attempt))
            return rows

    def get_active_attempt(
        self, program_id: str, task_id: str
    ) -> dict[str, Any] | None:
        with self.programs._lock:
            body = self.programs._read_program(program_id)
            task = self.programs._find_task(body, task_id)
            ids = [
                str(item)
                for item in (task.get("attempt_ids") or [])
                if isinstance(item, str)
            ]
            active = self._find_active_unlocked(program_id, task_id, ids)
            return _public_attempt(active) if active is not None else None

    def list_program_attempts(self, program_id: str) -> list[dict[str, Any]]:
        """All Attempts indexed by Tasks under ``program_id`` (public rows)."""
        with self.programs._lock:
            return [
                _public_attempt(row)
                for row in self._iter_program_attempts_unlocked(program_id)
            ]

    def count_active_attempts_for_program(self, program_id: str) -> int:
        from programs.concurrency import count_nonterminal_attempts

        return count_nonterminal_attempts(self, program_id)

    def count_active_attempts_for_seat(
        self, program_id: str, seat_id: str
    ) -> int:
        from programs.concurrency import count_nonterminal_for_seat

        return count_nonterminal_for_seat(self, program_id, seat_id)

    def list_active_attempt_ids_for_tasks_unlocked(
        self, program_id: str, task_ids: list[str]
    ) -> list[str]:
        """Non-terminal attempt ids for the given tasks. Caller holds ``_lock``."""
        wanted = set(task_ids)
        out: list[str] = []
        program = self.programs._read_program(program_id)
        for task in program.get("tasks") or []:
            if not isinstance(task, dict):
                continue
            task_id = str(task.get("task_id") or "")
            if task_id not in wanted:
                continue
            ids = [
                str(item)
                for item in (task.get("attempt_ids") or [])
                if isinstance(item, str)
            ]
            active = self._find_active_unlocked(program_id, task_id, ids)
            if active is not None:
                out.append(str(active["attempt_id"]))
        return out


    def transition(
        self,
        attempt_id: str,
        new_status: str,
        *,
        program_id: str | None = None,
        task_id: str | None = None,
        error: dict[str, Any] | None = None,
        clear_error: bool = False,
        metadata_patch: dict[str, Any] | None = None,
        output_refs: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Advance Attempt status via the F2 state machine.

        Identity transitions are idempotent. Terminal statuses reject further
        changes. Only service/adapter reconciliation should call this — not
        free-form client status writes.
        """
        with self.programs._lock:
            body = self._load_scoped_unlocked(
                attempt_id, program_id=program_id, task_id=task_id
            )
            current = str(body.get("status") or "queued")
            # E2.1: failed→queued only after settlement restore (no run bound).
            if current == "failed" and new_status == "queued":
                if body.get("run_id"):
                    raise ProgramError(
                        "invalid_status_transition",
                        "cannot restore a failed Attempt that already has a run_id",
                        fields=["status"],
                    )
                meta = body.get("metadata") or {}
                patch_meta = metadata_patch or {}
                if not (
                    isinstance(patch_meta.get("e21_restored_after_settlement"), str)
                    or isinstance(meta.get("e21_restored_after_settlement"), str)
                ):
                    raise ProgramError(
                        "invalid_status_transition",
                        "failed→queued requires E2.1 settlement restore provenance",
                        fields=["status"],
                    )
            _transition_attempt(current, new_status)
            now = _now()
            if new_status != current:
                body["status"] = new_status
                if new_status == "starting" and body.get("started_at") is None:
                    body["started_at"] = now
                if new_status in TERMINAL_ATTEMPT_STATUSES:
                    body["finished_at"] = now
                if new_status == "queued" and current == "failed":
                    body["finished_at"] = None
            if error is not None:
                body["error"] = _normalise_error(error)
            elif clear_error:
                body["error"] = None
            if metadata_patch is not None:
                merged = dict(body.get("metadata") or {})
                merged.update(metadata_patch)
                body["metadata"] = _normalise_attempt_metadata(merged)
            if output_refs is not None:
                body["output_refs"] = _normalise_output_refs(output_refs)
            body["updated_at"] = now
            if new_status != current:
                self._emit_verification_lifecycle_events_unlocked(
                    body, previous_status=current, new_status=new_status
                )
                try:
                    self.events.append_unlocked(
                        str(body.get("program_id") or program_id or ""),
                        "attempt_status_changed",
                        seat_id=body.get("seat_id")
                        if isinstance(body.get("seat_id"), str)
                        else None,
                        task_id=str(body.get("task_id") or task_id or "") or None,
                        attempt_id=str(body.get("attempt_id") or attempt_id),
                        payload={
                            "from_status": current,
                            "status": new_status,
                            "attempt_id": str(body.get("attempt_id") or attempt_id),
                        },
                    )
                    if new_status == "completed":
                        self.events.append_unlocked(
                            str(body.get("program_id") or program_id or ""),
                            "attempt_execution_completed",
                            attempt_id=str(body.get("attempt_id") or attempt_id),
                            task_id=str(body.get("task_id") or task_id or "") or None,
                            seat_id=body.get("seat_id")
                            if isinstance(body.get("seat_id"), str)
                            else None,
                            payload={
                                "attempt_id": str(body.get("attempt_id") or attempt_id),
                                "status": new_status,
                                "run_id": body.get("run_id"),
                            },
                        )
                    elif new_status == "failed":
                        self.events.append_unlocked(
                            str(body.get("program_id") or program_id or ""),
                            "attempt_execution_failed",
                            attempt_id=str(body.get("attempt_id") or attempt_id),
                            task_id=str(body.get("task_id") or task_id or "") or None,
                            seat_id=body.get("seat_id")
                            if isinstance(body.get("seat_id"), str)
                            else None,
                            payload={
                                "attempt_id": str(body.get("attempt_id") or attempt_id),
                                "status": new_status,
                                "run_id": body.get("run_id"),
                            },
                        )
                    elif new_status == "cancelled":
                        self.events.append_unlocked(
                            str(body.get("program_id") or program_id or ""),
                            "attempt_cancelled",
                            attempt_id=str(body.get("attempt_id") or attempt_id),
                            task_id=str(body.get("task_id") or task_id or "") or None,
                            seat_id=body.get("seat_id")
                            if isinstance(body.get("seat_id"), str)
                            else None,
                            payload={
                                "attempt_id": str(body.get("attempt_id") or attempt_id),
                                "status": new_status,
                            },
                        )
                except Exception:  # noqa: BLE001 — never break Attempt transitions
                    pass
            self._write_attempt_unlocked(attempt_id, body)
            public = _public_attempt(body)
            changed = new_status != current
            prog_for_ws = str(body.get("program_id") or "")
            att_for_ws = str(body.get("attempt_id") or attempt_id)
        # M5: refresh Workstream status outside the lock (idempotent).
        if changed and self._workstreams is not None and prog_for_ws:
            try:
                self._workstreams.notify_attempt_status(prog_for_ws, att_for_ws)
            except Exception:  # noqa: BLE001 — never break Attempt transitions
                pass
        if (
            changed
            and new_status in TERMINAL_ATTEMPT_STATUSES
            and self._architect is not None
            and prog_for_ws
            and att_for_ws
        ):
            try:
                self._architect.notify_attempt_terminal(prog_for_ws, att_for_ws)
            except Exception:  # noqa: BLE001 — never break Attempt transitions
                pass
        return public

    def bind_run(
        self,
        attempt_id: str,
        run_id: str,
        *,
        program_id: str | None = None,
        task_id: str | None = None,
        runtime_execution_id: str | None = None,
    ) -> dict[str, Any]:
        """Attach a Research Run id while the Attempt is non-terminal.

        For ``research_run``, ``runtime_execution_id`` defaults to ``run_id``.
        Attempt id must never equal run id.
        """
        if _RUN.fullmatch(run_id) is None:
            raise ProgramError("invalid_run_id", "run id is invalid", fields=["run_id"])
        if run_id == attempt_id:
            raise ProgramError(
                "invalid_run_id",
                "run id must be distinct from attempt id",
                fields=["run_id"],
            )
        exec_id = runtime_execution_id if runtime_execution_id is not None else run_id
        if exec_id == attempt_id:
            raise ProgramError(
                "invalid_runtime_execution_id",
                "runtime_execution_id must be distinct from attempt id",
                fields=["runtime_execution_id"],
            )
        with self.programs._lock:
            body = self._load_scoped_unlocked(
                attempt_id, program_id=program_id, task_id=task_id
            )
            if body.get("status") in TERMINAL_ATTEMPT_STATUSES:
                raise ProgramError(
                    "attempt_terminal",
                    "cannot bind a run to a terminal attempt",
                    fields=["status"],
                )
            existing = body.get("run_id")
            if existing is not None and existing != run_id:
                raise ProgramError(
                    "run_already_bound",
                    "attempt already has a different run_id",
                    fields=["run_id"],
                )
            body["run_id"] = run_id
            body["runtime_execution_id"] = exec_id
            body["updated_at"] = _now()
            self._write_attempt_unlocked(attempt_id, body)
            return _public_attempt(body)

    def set_output_refs(
        self,
        attempt_id: str,
        output_refs: list[dict[str, Any]],
        *,
        program_id: str | None = None,
        task_id: str | None = None,
    ) -> dict[str, Any]:
        with self.programs._lock:
            body = self._load_scoped_unlocked(
                attempt_id, program_id=program_id, task_id=task_id
            )
            body["output_refs"] = _normalise_output_refs(output_refs)
            body["updated_at"] = _now()
            self._write_attempt_unlocked(attempt_id, body)
            return _public_attempt(body)

    def set_error(
        self,
        attempt_id: str,
        error: dict[str, Any] | None,
        *,
        program_id: str | None = None,
        task_id: str | None = None,
    ) -> dict[str, Any]:
        with self.programs._lock:
            body = self._load_scoped_unlocked(
                attempt_id, program_id=program_id, task_id=task_id
            )
            body["error"] = None if error is None else _normalise_error(error)
            body["updated_at"] = _now()
            self._write_attempt_unlocked(attempt_id, body)
            return _public_attempt(body)

    def retry(
        self,
        program_id: str,
        task_id: str,
        prior_attempt_id: str,
        *,
        metadata: dict[str, Any] | None = None,
        max_attempts: int | None = None,
    ) -> dict[str, Any]:
        """Create a new Attempt that retries a terminal prior Attempt.

        Prior row is not overwritten. History remains on ``task.attempt_ids``.
        """
        return self.create_attempt(
            program_id,
            task_id,
            retry_of=prior_attempt_id,
            metadata=metadata,
            max_attempts=max_attempts,
        )

    def reconcile_from_run(
        self,
        attempt_id: str,
        *,
        run_lifecycle: str | None = None,
        run_state: str | None = None,
        stop_reason: str | None = None,
        program_id: str | None = None,
        task_id: str | None = None,
        output_refs: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Map a RunManager observation onto Attempt status (honest terminals).

        Does not invent ``completed``. Start HTTP success is not enough — callers
        must pass the observed Run lifecycle/state.
        """
        mapped = map_run_observation_to_attempt_status(
            run_lifecycle=run_lifecycle,
            run_state=run_state,
            stop_reason=stop_reason,
        )
        if mapped is None:
            return self.get_attempt(
                attempt_id, program_id=program_id, task_id=task_id
            )

        error = None
        meta_patch: dict[str, Any] = {}
        if run_lifecycle:
            meta_patch["runtime_lifecycle"] = run_lifecycle
        if run_state:
            meta_patch["runtime_state"] = run_state

        if mapped == "failed":
            code = "rejected" if run_lifecycle == "rejected" else "failed"
            if run_lifecycle == "limited":
                code = "limited"
            error = {
                "code": code,
                "message": _failure_message(run_lifecycle, stop_reason),
            }
            if run_lifecycle:
                error["runtime_lifecycle"] = run_lifecycle
            if stop_reason:
                error["stop_reason"] = stop_reason
        elif mapped == "interrupted":
            error = {
                "code": "interrupted",
                "message": "run was interrupted before completion",
                "runtime_lifecycle": "interrupted",
            }
        elif mapped == "cancelled":
            error = {
                "code": "cancelled",
                "message": "attempt was cancelled",
                "runtime_lifecycle": run_lifecycle or "limited",
                "stop_reason": stop_reason or "cancelled",
            }

        return self.transition(
            attempt_id,
            mapped,
            program_id=program_id,
            task_id=task_id,
            error=error,
            metadata_patch=meta_patch or None,
            output_refs=output_refs,
        )


    def _attempt_path(self, attempt_id: str) -> Path:
        if _ATTEMPT.fullmatch(attempt_id) is None:
            raise ProgramError(
                "invalid_attempt_id", "attempt id is invalid", fields=["attempt_id"]
            )
        return self.root / f"{attempt_id}.json"

    def _read_attempt_unlocked(self, attempt_id: str) -> dict[str, Any]:
        path = self._attempt_path(attempt_id)
        if not path.is_file():
            raise ProgramError(
                "unknown_attempt", "attempt was not found", fields=["attempt_id"]
            )
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ProgramError("corrupt_attempt", "attempt could not be read") from exc
        if not isinstance(data, dict) or data.get("kind") != ATTEMPT_KIND:
            raise ProgramError("corrupt_attempt", "attempt payload is invalid")
        if data.get("attempt_id") != attempt_id:
            raise ProgramError("corrupt_attempt", "attempt id mismatch")
        return data

    def _write_attempt_unlocked(self, attempt_id: str, body: dict[str, Any]) -> None:
        path = self._attempt_path(attempt_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(body, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        tmp.replace(path)

    def _verification_task_context_unlocked(
        self, program_id: str, task_id: str
    ) -> dict[str, Any] | None:
        program = self.programs._read_program(program_id)
        for task in program.get("tasks") or []:
            if not isinstance(task, dict) or str(task.get("task_id") or "") != task_id:
                continue
            meta_purpose = (
                task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
            ).get("purpose")
            if meta_purpose != "verification":
                return None
            meta = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
            return {
                "task_id": task_id,
                "claim_id": meta.get("claim_id"),
                "claim_version_id": meta.get("claim_version_id"),
                "seat_id": task.get("seat_id"),
            }
        return None

    @staticmethod
    def _verification_lifecycle_event_id(kind: str, attempt_id: str) -> str:
        digest = hashlib.sha256(f"{kind}:{attempt_id}".encode()).hexdigest()[:16]
        return f"pevt-{digest}"

    def _attempt_has_verification_results_unlocked(self, attempt_id: str) -> bool:
        root = self.programs.root / "claims" / "verification_results"
        if not root.is_dir():
            return False
        for path in root.glob("vres-*.json"):
            try:
                body = read_json_object(path, corrupt_code="corrupt_claim")
            except ProgramError:
                continue
            if body.get("verification_attempt_id") == attempt_id:
                return True
        return False

    def _append_verification_event_unlocked(
        self,
        *,
        program_id: str,
        event_type: str,
        event_id: str,
        attempt_id: str,
        task_id: str,
        seat_id: str | None,
        payload: dict[str, Any],
    ) -> None:
        existing = self.events.event_ids_unlocked(program_id)
        if event_id in existing:
            return
        draft = draft_pending_event(
            event_type=event_type,
            program_id=program_id,
            seat_id=seat_id,
            task_id=task_id,
            attempt_id=attempt_id,
            event_id=event_id,
            payload=payload,
        )
        self.events.append_with_event_id_unlocked(
            program_id,
            event_type,
            event_id=event_id,
            seat_id=draft.get("seat_id"),
            task_id=draft.get("task_id"),
            attempt_id=draft.get("attempt_id"),
            payload=draft.get("payload") if isinstance(draft.get("payload"), dict) else {},
        )

    def _emit_verification_lifecycle_events_unlocked(
        self,
        body: dict[str, Any],
        *,
        previous_status: str,
        new_status: str,
    ) -> None:
        program_id = str(body.get("program_id") or "")
        task_id = str(body.get("task_id") or "")
        attempt_id = str(body.get("attempt_id") or "")
        if not program_id or not task_id or not attempt_id:
            return
        ctx = self._verification_task_context_unlocked(program_id, task_id)
        if ctx is None:
            return
        claim_id = ctx.get("claim_id")
        claim_version_id = ctx.get("claim_version_id")
        if not isinstance(claim_id, str) or not isinstance(claim_version_id, str):
            return
        seat_id = body.get("seat_id") if isinstance(body.get("seat_id"), str) else ctx.get("seat_id")

        if new_status == "running" and previous_status != "running":
            if body.get("verification_started_emitted"):
                return
            event_id = self._verification_lifecycle_event_id("start", attempt_id)
            self._append_verification_event_unlocked(
                program_id=program_id,
                event_type="verification_started",
                event_id=event_id,
                attempt_id=attempt_id,
                task_id=task_id,
                seat_id=seat_id if isinstance(seat_id, str) else None,
                payload={
                    "claim_id": claim_id,
                    "claim_version_id": claim_version_id,
                    "entity_version": int(body.get("entity_version") or 1),
                    "from_status": previous_status,
                    "to_status": new_status,
                    "correlation_id": attempt_id,
                },
            )
            body["verification_started_emitted"] = True

        if new_status in {"failed", "interrupted", "cancelled"} and previous_status not in TERMINAL_ATTEMPT_STATUSES:
            if self._attempt_has_verification_results_unlocked(attempt_id):
                return
            event_id = self._verification_lifecycle_event_id("afail", attempt_id)
            self._append_verification_event_unlocked(
                program_id=program_id,
                event_type="verification_failed",
                event_id=event_id,
                attempt_id=attempt_id,
                task_id=task_id,
                seat_id=seat_id if isinstance(seat_id, str) else None,
                payload={
                    "claim_id": claim_id,
                    "claim_version_id": claim_version_id,
                    "entity_version": int(body.get("entity_version") or 1),
                    "from_status": previous_status,
                    "to_status": new_status,
                    "reason": "attempt_terminal_without_result",
                    "correlation_id": attempt_id,
                },
            )

    def _load_scoped_unlocked(
        self,
        attempt_id: str,
        *,
        program_id: str | None,
        task_id: str | None,
    ) -> dict[str, Any]:
        body = self._read_attempt_unlocked(attempt_id)
        if program_id is not None and body.get("program_id") != program_id:
            raise ProgramError(
                "unknown_attempt", "attempt was not found", fields=["attempt_id"]
            )
        if task_id is not None and body.get("task_id") != task_id:
            raise ProgramError(
                "unknown_attempt", "attempt was not found", fields=["attempt_id"]
            )
        if body.get("workspace") != self.workspace:
            raise ProgramError(
                "unknown_attempt", "attempt was not found", fields=["attempt_id"]
            )
        return body

    def _find_active_unlocked(
        self,
        program_id: str,
        task_id: str,
        attempt_ids: list[str],
    ) -> dict[str, Any] | None:
        for attempt_id in attempt_ids:
            try:
                row = self._read_attempt_unlocked(attempt_id)
            except ProgramError:
                continue
            if row.get("program_id") != program_id or row.get("task_id") != task_id:
                continue
            if row.get("workspace") != self.workspace:
                continue
            if row.get("status") in NON_TERMINAL_ATTEMPT_STATUSES:
                return row
        return None

    def _seat_status_unlocked(
        self, program_id: str, seat_id: str
    ) -> str | None:
        """Return seat status when SeatStore is bound or seat file exists; else None."""
        if self._seats is not None:
            try:
                seat = self._seats._load_scoped_unlocked(program_id, seat_id)
                return str(seat.get("status") or "")
            except ProgramError as exc:
                if exc.code in {"unknown_seat", "invalid_seat_id"}:
                    raise ProgramError(
                        "unknown_seat", "seat was not found", fields=["seat_id"]
                    ) from exc
                raise
        # Fallback: read seat JSON directly if present (no SeatStore bound).
        path = self.programs.root / "seats" / f"{seat_id}.json"
        if not path.is_file():
            # Task may reference a seat that was purged — treat as unknown.
            raise ProgramError(
                "unknown_seat", "seat was not found", fields=["seat_id"]
            )
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            raise ProgramError(
                "unknown_seat", "seat was not found", fields=["seat_id"]
            )
        if not isinstance(data, dict) or data.get("program_id") != program_id:
            raise ProgramError(
                "unknown_seat", "seat was not found", fields=["seat_id"]
            )
        return str(data.get("status") or "")

    def _iter_program_attempts_unlocked(
        self, program_id: str
    ) -> list[dict[str, Any]]:
        """Caller must hold ``programs._lock``."""
        body = self.programs._read_program(program_id)
        rows: list[dict[str, Any]] = []
        seen: set[str] = set()
        for task in body.get("tasks") or []:
            if not isinstance(task, dict):
                continue
            for attempt_id in task.get("attempt_ids") or []:
                if not isinstance(attempt_id, str) or attempt_id in seen:
                    continue
                seen.add(attempt_id)
                try:
                    row = self._read_attempt_unlocked(attempt_id)
                except ProgramError:
                    continue
                if (
                    row.get("program_id") != program_id
                    or row.get("workspace") != self.workspace
                ):
                    continue
                rows.append(row)
        return rows

    def _attach_start_manifest_unlocked(
        self,
        attempt_id: str,
        *,
        manifest: dict[str, Any],
        seat_id: str | None = None,
        program_id: str | None = None,
        task_id: str | None = None,
    ) -> dict[str, Any]:
        """Persist input_manifest on a queued Attempt. Caller holds ``programs._lock``."""
        body = self._load_scoped_unlocked(
            attempt_id, program_id=program_id, task_id=task_id
        )
        if body.get("status") != "queued":
            raise ProgramError(
                "invalid_status_transition",
                "only queued attempts can receive a start manifest",
                fields=["status"],
            )
        meta = dict(body.get("metadata") or {})
        meta["input_manifest"] = manifest
        body["metadata"] = _normalise_attempt_metadata(meta)
        if seat_id is not None:
            if body.get("seat_id") is not None and body.get("seat_id") != seat_id:
                raise ProgramError(
                    "invalid_request",
                    "seat_id is immutable after create",
                    fields=["seat_id"],
                )
            body["seat_id"] = _optional_seat_id(seat_id)
        body["updated_at"] = _now()
        self._write_attempt_unlocked(attempt_id, body)
        return _public_attempt(body)

    def _fail_start_capacity_unlocked(
        self,
        attempt_id: str,
        *,
        program_id: str | None = None,
        task_id: str | None = None,
        message: str = "run manager at concurrency limit",
    ) -> dict[str, Any]:
        """queued → failed on capacity refuse. Caller holds ``programs._lock``."""
        body = self._load_scoped_unlocked(
            attempt_id, program_id=program_id, task_id=task_id
        )
        current = str(body.get("status") or "queued")
        _transition_attempt(current, "failed")
        now = _now()
        body["status"] = "failed"
        if body.get("started_at") is None:
            body["started_at"] = now
        body["finished_at"] = now
        body["error"] = _normalise_error(
            {"code": "capacity", "message": message[:2_000]}
        )
        body["updated_at"] = now
        self._write_attempt_unlocked(attempt_id, body)
        return _public_attempt(body)


def validate_attempt_transition(current: str, new_status: str) -> None:
    """Public helper for Agents B/C — raises ``ProgramError`` if illegal."""
    _transition_attempt(current, new_status)


def map_run_observation_to_attempt_status(
    *,
    run_lifecycle: str | None = None,
    run_state: str | None = None,
    stop_reason: str | None = None,
) -> str | None:
    """Map RunManager / Research Run observation → Attempt status.

    Returns ``None`` when there is nothing to map yet (no observation).
    Never maps limited / failed / rejected / interrupted to ``completed``.
    """
    if run_state == "prepared":
        return "starting"
    if run_state == "cancellation_requested":
        return "cancel_requested"
    if run_state == "cancelled":
        return "cancelled"

    if run_lifecycle == "running":
        return "running"
    if run_lifecycle == "paused":
        # Pause is not an Attempt status; Attempt stays running.
        return "running"
    if run_lifecycle == "completed":
        return "completed"
    if run_lifecycle == "interrupted":
        return "interrupted"
    if run_lifecycle == "failed":
        return "failed"
    if run_lifecycle == "rejected":
        return "failed"
    if run_lifecycle == "limited":
        if stop_reason == "cancelled" or run_state == "cancelled":
            return "cancelled"
        return "failed"

    if run_state in {"running", "paused"}:
        return "running"
    if run_state == "completed":
        return "completed"
    if run_state == "failed":
        return "failed"
    if run_state == "interrupted":
        return "interrupted"
    if run_state == "limited":
        if stop_reason == "cancelled":
            return "cancelled"
        return "failed"
    if run_state == "rejected":
        return "failed"

    return None


def is_terminal_attempt_status(status: str) -> bool:
    return status in TERMINAL_ATTEMPT_STATUSES


def _transition_attempt(current: str, nxt: str) -> None:
    if nxt not in ATTEMPT_STATUSES:
        raise ProgramError(
            "invalid_status", "attempt status is not recognised", fields=["status"]
        )
    if nxt == current:
        return
    if current in TERMINAL_ATTEMPT_STATUSES:
        raise ProgramError(
            "invalid_status_transition",
            f"cannot transition attempt from terminal status {current}",
            fields=["status"],
        )
    allowed = _ATTEMPT_TRANSITIONS.get(current, frozenset())
    if nxt not in allowed:
        raise ProgramError(
            "invalid_status_transition",
            f"cannot transition attempt from {current} to {nxt}",
            fields=["status"],
        )


def _public_attempt(body: dict[str, Any]) -> dict[str, Any]:
    return {
        "kind": body.get("kind"),
        "schema_version": body.get("schema_version"),
        "attempt_id": body.get("attempt_id"),
        "program_id": body.get("program_id"),
        "task_id": body.get("task_id"),
        "seat_id": body.get("seat_id"),
        "workspace": body.get("workspace"),
        "status": body.get("status"),
        "execution_kind": body.get("execution_kind"),
        "placement": body.get("placement"),
        "runtime_execution_id": body.get("runtime_execution_id"),
        "run_id": body.get("run_id"),
        "lab_session_id": body.get("lab_session_id"),
        "retry_of": body.get("retry_of"),
        "attempt_number": body.get("attempt_number"),
        "error": dict(body["error"]) if isinstance(body.get("error"), dict) else None,
        "output_refs": [
            dict(item)
            for item in (body.get("output_refs") or [])
            if isinstance(item, dict)
        ],
        "metadata": dict(body.get("metadata") or {}),
        "created_at": body.get("created_at"),
        "updated_at": body.get("updated_at"),
        "started_at": body.get("started_at"),
        "finished_at": body.get("finished_at"),
    }


def _optional_seat_id(raw: object) -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, str) or _SEAT.fullmatch(raw) is None:
        raise ProgramError("invalid_seat_id", "seat id is invalid", fields=["seat_id"])
    return raw


def _resolve_attempt_cap(max_attempts: int | None) -> int:
    if max_attempts is None:
        return DEFAULT_MAX_ATTEMPTS_PER_TASK
    if (
        isinstance(max_attempts, bool)
        or not isinstance(max_attempts, int)
        or max_attempts < 1
    ):
        raise ProgramError(
            "invalid_request",
            "max_attempts must be a positive integer",
            fields=["max_attempts"],
        )
    return min(max_attempts, HARD_CEILING_MAX_ATTEMPTS)


def _normalise_error(raw: object) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ProgramError("invalid_request", "error must be an object", fields=["error"])
    code = raw.get("code")
    message = raw.get("message")
    if not isinstance(code, str) or not code.strip():
        raise ProgramError("invalid_request", "error.code is required", fields=["error"])
    if not isinstance(message, str) or not message.strip():
        raise ProgramError(
            "invalid_request", "error.message is required", fields=["error"]
        )
    # No stack traces / secrets — keep a small allow-list.
    out: dict[str, Any] = {"code": code.strip(), "message": message.strip()[:2_000]}
    for key in ("runtime_lifecycle", "stop_reason"):
        value = raw.get(key)
        if value is None:
            continue
        if not isinstance(value, str):
            raise ProgramError(
                "invalid_request", f"error.{key} must be a string", fields=["error"]
            )
        out[key] = value.strip()[:200]
    return out


def _normalise_output_refs(raw: object) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        raise ProgramError(
            "invalid_request", "output_refs must be a list", fields=["output_refs"]
        )
    out: list[dict[str, Any]] = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ProgramError(
                "invalid_request",
                "output_refs entries must be objects",
                fields=["output_refs"],
            )
        kind = item.get("kind")
        ref = item.get("ref")
        if kind not in OUTPUT_REF_KINDS:
            raise ProgramError(
                "invalid_request",
                f"output_refs[{index}].kind is invalid",
                fields=["output_refs"],
            )
        if not isinstance(ref, str) or not ref.strip():
            raise ProgramError(
                "invalid_request",
                f"output_refs[{index}].ref is required",
                fields=["output_refs"],
            )
        entry: dict[str, Any] = {"kind": kind, "ref": ref.strip()}
        run_id = item.get("run_id")
        if run_id is not None:
            if not isinstance(run_id, str) or _RUN.fullmatch(run_id) is None:
                raise ProgramError(
                    "invalid_request",
                    f"output_refs[{index}].run_id is invalid",
                    fields=["output_refs"],
                )
            entry["run_id"] = run_id
        out.append(entry)
    return out


def _normalise_attempt_metadata(raw: object) -> dict[str, Any]:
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
                    f"secrets are forbidden on attempt records ({path}.{key})",
                    fields=["metadata"],
                )
            _reject_secret_keys(child, path=f"{path}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _reject_secret_keys(child, path=f"{path}[{index}]")


def _failure_message(run_lifecycle: str | None, stop_reason: str | None) -> str:
    if run_lifecycle == "rejected":
        return "run was rejected"
    if run_lifecycle == "limited":
        if stop_reason:
            return f"run limited ({stop_reason})"
        return "run ended in limited state"
    if stop_reason:
        return f"run failed ({stop_reason})"
    return "run failed"


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
