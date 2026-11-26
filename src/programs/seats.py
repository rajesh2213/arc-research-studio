"""ResearchSeat domain + persistence (F3a).

A seat is a durable role/mandate slot inside a Program. It is **not** an
Attempt and not a Run. Seat JSON lives under ``programs/seats/``; the parent
program keeps an ordered ``seat_ids`` index. Task assignment is mirrored on
``task.seat_id`` and ``seat.assigned_task_ids``.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from pathlib import Path
from typing import Any

from programs.concurrency import (
    HARD_CEILING_MAX_SEATS,
    assert_can_create_seat,
    seat_is_assignable,
)
from programs.events import ProgramEventStore
from programs.store import ProgramError, ProgramStore

_SEAT = re.compile(r"^seat-[a-z0-9]{8,32}\Z")

SEAT_KIND = "research_seat"
SEAT_SCHEMA_VERSION = 1

SEAT_STATUSES = frozenset({"draft", "active", "deactivated", "archived"})
SEAT_ROLES = frozenset(
    {"researcher", "theorist", "builder", "analyst", "red_team", "verifier"}
)
# Reserved for F3b — creating architect seats in F3a is refused.
RESERVED_SEAT_ROLES = frozenset({"architect"})

_SEAT_TRANSITIONS: dict[str, frozenset[str]] = {
    "draft": frozenset({"active", "archived"}),
    "active": frozenset({"deactivated", "archived"}),
    "deactivated": frozenset({"active", "archived"}),
    "archived": frozenset(),
}

_TITLE_MAX = 200
_MANDATE_MAX = 8_000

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


class SeatStore:
    """Seat CRUD + assignment under a workspace ProgramStore lock."""

    def __init__(
        self,
        workspace_root: Path | ProgramStore,
        *,
        workspace: str | None = None,
        attempts: Any | None = None,
    ) -> None:
        if isinstance(workspace_root, ProgramStore):
            self.programs = workspace_root
            self.workspace_root = self.programs.workspace_root
        else:
            self.workspace_root = Path(workspace_root)
            self.programs = ProgramStore(self.workspace_root)
        self.workspace = workspace or self.workspace_root.name
        self.root = self.programs.root / "seats"
        self.root.mkdir(parents=True, exist_ok=True)
        self.events = ProgramEventStore(self.programs)
        # Optional AttemptStore for busy / active-attempt checks (lazy import ok).
        self._attempts = attempts

    def bind_attempts(self, attempts: Any) -> None:
        """Attach an AttemptStore for busy / archive / role-change checks."""
        self._attempts = attempts


    def create_seat(
        self,
        program_id: str,
        *,
        role: str,
        title: str,
        mandate: str,
        status: str = "active",
        capabilities: list[str] | None = None,
        model_policy: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        allow_architect: bool = False,
    ) -> dict[str, Any]:
        """Create a seat.

        ``allow_architect=True`` is reserved for the F3b Architect enablement
        path. Generic operator/API seat create must leave it False so
        ``role=architect`` stays ``role_reserved``.
        """
        role_clean = _require_role(role, allow_architect=allow_architect)
        title_clean = _require_text(title, "title", max_len=_TITLE_MAX)
        mandate_clean = _require_text(mandate, "mandate", max_len=_MANDATE_MAX)
        if status not in SEAT_STATUSES:
            raise ProgramError(
                "invalid_status", "seat status is not recognised", fields=["status"]
            )
        if status in {"archived", "deactivated"}:
            raise ProgramError(
                "invalid_status",
                "new seats cannot start archived or deactivated",
                fields=["status"],
            )
        caps = _normalise_capabilities(capabilities)
        policy = _normalise_model_policy(model_policy)
        meta = _normalise_seat_metadata(metadata)

        with self.programs._lock:
            program = self.programs._read_program(program_id)
            if program.get("status") == "archived":
                raise ProgramError(
                    "program_archived",
                    "cannot create seats on an archived program",
                    fields=["program_id"],
                )
            existing_ids = self.programs.list_seat_ids_unlocked(program_id)
            non_archived = 0
            for sid in existing_ids:
                try:
                    row = self._read_seat_unlocked(sid)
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
                "kind": SEAT_KIND,
                "schema_version": SEAT_SCHEMA_VERSION,
                "seat_id": seat_id,
                "program_id": program_id,
                "workspace": self.workspace,
                "role": role_clean,
                "title": title_clean,
                "mandate": mandate_clean,
                "status": status,
                "capabilities": caps,
                "model_policy": policy,
                "assigned_task_ids": [],
                "metadata": meta,
                "created_at": now,
                "updated_at": now,
                "deactivated_at": None,
            }
            self._write_seat_unlocked(seat_id, body)
            self.programs.append_seat_id_unlocked(program_id, seat_id)
            self.events.append_unlocked(
                program_id,
                "seat_created",
                seat_id=seat_id,
                payload={"role": role_clean, "status": status},
            )
            return _public_seat(body)

    def get_seat(
        self,
        program_id: str,
        seat_id: str,
        *,
        include_busy: bool = False,
    ) -> dict[str, Any]:
        with self.programs._lock:
            body = self._load_scoped_unlocked(program_id, seat_id)
            out = _public_seat(body)
            if include_busy:
                out["busy"] = self._seat_is_busy_unlocked(program_id, body)
            return out

    def list_seats(
        self,
        program_id: str,
        *,
        include_archived: bool = False,
        include_busy: bool = False,
    ) -> list[dict[str, Any]]:
        with self.programs._lock:
            # Ownership check.
            self.programs._read_program(program_id)
            ids = self.programs.list_seat_ids_unlocked(program_id)
            rows: list[dict[str, Any]] = []
            for seat_id in ids:
                try:
                    body = self._read_seat_unlocked(seat_id)
                except ProgramError:
                    continue
                if body.get("program_id") != program_id:
                    continue
                if body.get("workspace") != self.workspace:
                    continue
                if not include_archived and body.get("status") == "archived":
                    continue
                public = _public_seat(body)
                if include_busy:
                    public["busy"] = self._seat_is_busy_unlocked(program_id, body)
                rows.append(public)
            rows.sort(key=lambda item: str(item.get("created_at") or ""))
            return rows


    def update_seat(
        self,
        program_id: str,
        seat_id: str,
        patch: dict[str, Any],
    ) -> dict[str, Any]:
        if not isinstance(patch, dict):
            raise ProgramError(
                "invalid_request", "update body must be an object", fields=["body"]
            )
        unknown = set(patch) - {
            "title",
            "mandate",
            "role",
            "capabilities",
            "model_policy",
            "metadata",
            "status",
        }
        if unknown:
            raise ProgramError(
                "invalid_request", "unknown seat fields", fields=sorted(unknown)
            )

        with self.programs._lock:
            body = self._load_scoped_unlocked(program_id, seat_id)
            program = self.programs._read_program(program_id)
            current_status = str(body.get("status") or "draft")

            if "role" in patch:
                if self._seat_is_busy_unlocked(program_id, body):
                    raise ProgramError(
                        "seat_busy",
                        "cannot change role while seat has a non-terminal attempt",
                        fields=["role"],
                    )
                # Role changes never grant architect via generic update.
                body["role"] = _require_role(patch["role"], allow_architect=False)
            if "title" in patch:
                body["title"] = _require_text(patch["title"], "title", max_len=_TITLE_MAX)
            if "mandate" in patch:
                body["mandate"] = _require_text(
                    patch["mandate"], "mandate", max_len=_MANDATE_MAX
                )
            if "capabilities" in patch:
                body["capabilities"] = _normalise_capabilities(patch["capabilities"])
            if "model_policy" in patch:
                body["model_policy"] = _normalise_model_policy(patch["model_policy"])
            if "metadata" in patch:
                body["metadata"] = _normalise_seat_metadata(patch["metadata"])

            event_type: str | None = "seat_updated"
            if "status" in patch:
                new_status = patch["status"]
                _transition_seat(current_status, new_status)
                if new_status == "archived":
                    self._assert_no_active_attempts_unlocked(program_id, body)
                if new_status == "active" and current_status == "deactivated":
                    if program.get("status") not in {"active", "paused", "draft"}:
                        raise ProgramError(
                            "program_archived",
                            "cannot reactivate seat on an archived/completed program",
                            fields=["program_id"],
                        )
                    event_type = "seat_reactivated"
                    body["deactivated_at"] = None
                elif new_status == "deactivated" and current_status != "deactivated":
                    event_type = "seat_deactivated"
                    body["deactivated_at"] = _now()
                elif new_status == "archived" and current_status != "archived":
                    event_type = "seat_archived"
                body["status"] = new_status

            body["updated_at"] = _now()
            self._write_seat_unlocked(seat_id, body)
            if event_type:
                self.events.append_unlocked(
                    program_id,
                    event_type,
                    seat_id=seat_id,
                    payload={"status": body["status"]},
                )
            return _public_seat(body)

    def deactivate_seat(
        self,
        program_id: str,
        seat_id: str,
        *,
        cancel_active_attempts: bool = False,
    ) -> dict[str, Any]:
        """Deactivate a seat. Does **not** auto-cancel Attempts by default.

        When ``cancel_active_attempts`` is True, returns ``active_attempt_ids``
        for Agent B/C to cooperatively cancel — this store does not invoke the
        runtime adapter.
        """
        with self.programs._lock:
            body = self._load_scoped_unlocked(program_id, seat_id)
            current = str(body.get("status") or "draft")
            if current == "deactivated":
                out = _public_seat(body)
                out["active_attempt_ids"] = self._active_attempt_ids_unlocked(
                    program_id, body
                )
                out["cancel_active_attempts"] = cancel_active_attempts
                return out
            _transition_seat(current, "deactivated")
            now = _now()
            body["status"] = "deactivated"
            body["deactivated_at"] = now
            body["updated_at"] = now
            active_ids = self._active_attempt_ids_unlocked(program_id, body)
            self._write_seat_unlocked(seat_id, body)
            self.events.append_unlocked(
                program_id,
                "seat_deactivated",
                seat_id=seat_id,
                payload={
                    "cancel_active_attempts": bool(cancel_active_attempts),
                    "active_attempt_count": len(active_ids),
                },
            )
            out = _public_seat(body)
            out["active_attempt_ids"] = active_ids
            out["cancel_active_attempts"] = bool(cancel_active_attempts)
            return out

    def archive_seat(self, program_id: str, seat_id: str) -> dict[str, Any]:
        return self.update_seat(program_id, seat_id, {"status": "archived"})

    def delete_seat(
        self, program_id: str, seat_id: str, *, purge: bool = False
    ) -> dict[str, Any]:
        """Archive by default. ``purge=True`` removes an archived seat file."""
        with self.programs._lock:
            body = self._load_scoped_unlocked(program_id, seat_id)
            if not purge:
                if body.get("status") != "archived":
                    self._assert_no_active_attempts_unlocked(program_id, body)
                    _transition_seat(str(body.get("status") or "draft"), "archived")
                    body["status"] = "archived"
                    body["updated_at"] = _now()
                    self._write_seat_unlocked(seat_id, body)
                    self.events.append_unlocked(
                        program_id,
                        "seat_archived",
                        seat_id=seat_id,
                        payload={},
                    )
                return _public_seat(body)
            if body.get("status") != "archived":
                raise ProgramError(
                    "not_archived",
                    "only archived seats can be purged",
                    fields=["status"],
                )
            path = self._seat_path(seat_id)
            path.unlink(missing_ok=True)
            self.programs.remove_seat_id_unlocked(program_id, seat_id)
            return {"seat_id": seat_id, "program_id": program_id, "purged": True}


    def assign_task(
        self,
        program_id: str,
        task_id: str,
        seat_id: str,
    ) -> dict[str, Any]:
        """Assign a Task to a seat (at most one seat per Task).

        Same-seat reassignment is idempotent. Moving from another seat is
        allowed only when the Task has no non-terminal Attempt.
        """
        with self.programs._lock:
            program = self.programs._read_program(program_id)
            if program.get("status") == "archived":
                raise ProgramError(
                    "program_archived",
                    "cannot assign tasks on an archived program",
                    fields=["program_id"],
                )
            seat = self._load_scoped_unlocked(program_id, seat_id)
            if not seat_is_assignable(str(seat.get("status") or "")):
                raise ProgramError(
                    "seat_not_active",
                    "cannot assign tasks to an inactive or archived seat",
                    fields=["seat_id"],
                )
            task = self.programs._find_task(program, task_id)
            current = task.get("seat_id")
            if current == seat_id:
                return {
                    "task": dict(task),
                    "seat": _public_seat(seat),
                    "unchanged": True,
                }

            if current is not None:
                # Moving seats requires no active attempt.
                if self._task_has_active_attempt_unlocked(program_id, task_id):
                    raise ProgramError(
                        "task_has_active_attempt",
                        "cannot reassign a task with a non-terminal attempt",
                        fields=["task_id"],
                    )
                # Drop from previous seat index.
                try:
                    prev = self._read_seat_unlocked(str(current))
                    if prev.get("program_id") == program_id:
                        assigned = [
                            tid
                            for tid in (prev.get("assigned_task_ids") or [])
                            if tid != task_id
                        ]
                        prev["assigned_task_ids"] = assigned
                        prev["updated_at"] = _now()
                        self._write_seat_unlocked(str(current), prev)
                except ProgramError:
                    pass

            now = _now()
            task["seat_id"] = seat_id
            task["updated_at"] = now
            program["updated_at"] = now
            self.programs._write_program(program_id, program)

            assigned = [
                str(tid)
                for tid in (seat.get("assigned_task_ids") or [])
                if isinstance(tid, str)
            ]
            if task_id not in assigned:
                assigned.append(task_id)
            seat["assigned_task_ids"] = assigned
            seat["updated_at"] = now
            self._write_seat_unlocked(seat_id, seat)
            self.events.append_unlocked(
                program_id,
                "task_assigned",
                seat_id=seat_id,
                task_id=task_id,
                payload={},
            )
            return {
                "task": dict(task),
                "seat": _public_seat(seat),
                "unchanged": False,
            }

    def unassign_task(self, program_id: str, task_id: str) -> dict[str, Any]:
        """Clear ``task.seat_id`` when the Task has no non-terminal Attempt."""
        with self.programs._lock:
            program = self.programs._read_program(program_id)
            task = self.programs._find_task(program, task_id)
            seat_id = task.get("seat_id")
            if seat_id is None:
                return {"task": dict(task), "unchanged": True}

            if self._task_has_active_attempt_unlocked(program_id, task_id):
                raise ProgramError(
                    "task_has_active_attempt",
                    "cannot unassign a task with a non-terminal attempt",
                    fields=["task_id"],
                )

            now = _now()
            task["seat_id"] = None
            task["updated_at"] = now
            program["updated_at"] = now
            self.programs._write_program(program_id, program)

            try:
                seat = self._load_scoped_unlocked(program_id, str(seat_id))
                seat["assigned_task_ids"] = [
                    tid
                    for tid in (seat.get("assigned_task_ids") or [])
                    if tid != task_id
                ]
                seat["updated_at"] = now
                self._write_seat_unlocked(str(seat_id), seat)
            except ProgramError:
                seat = None

            self.events.append_unlocked(
                program_id,
                "task_unassigned",
                seat_id=str(seat_id),
                task_id=task_id,
                payload={},
            )
            return {
                "task": dict(task),
                "seat": _public_seat(seat) if seat is not None else None,
                "unchanged": False,
            }

    def create_assigned_task(
        self,
        program_id: str,
        seat_id: str,
        *,
        title: str,
        description: str | None = None,
        instructions: str | None = None,
        status: str = "pending",
        priority: int | None = None,
        order: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Create a Task already assigned to ``seat_id`` (single locked commit)."""
        with self.programs._lock:
            program = self.programs._read_program(program_id)
            if program.get("status") == "archived":
                raise ProgramError(
                    "program_archived",
                    "cannot add tasks to an archived program",
                    fields=["program_id"],
                )
            seat = self._load_scoped_unlocked(program_id, seat_id)
            if not seat_is_assignable(str(seat.get("status") or "")):
                raise ProgramError(
                    "seat_not_active",
                    "cannot assign tasks to an inactive or archived seat",
                    fields=["seat_id"],
                )

            # Build task via ProgramStore helpers while we hold the lock.
            task = self.programs.create_task_unlocked(
                program_id,
                title=title,
                description=description,
                instructions=instructions,
                status=status,
                priority=priority,
                order=order,
                metadata=metadata,
                seat_id=seat_id,
            )
            assigned = [
                str(tid)
                for tid in (seat.get("assigned_task_ids") or [])
                if isinstance(tid, str)
            ]
            if task["task_id"] not in assigned:
                assigned.append(task["task_id"])
            seat["assigned_task_ids"] = assigned
            seat["updated_at"] = task["updated_at"]
            self._write_seat_unlocked(seat_id, seat)
            self.events.append_unlocked(
                program_id,
                "task_assigned",
                seat_id=seat_id,
                task_id=task["task_id"],
                payload={"created": True},
            )
            return {"task": task, "seat": _public_seat(seat)}


    def _seat_path(self, seat_id: str) -> Path:
        if _SEAT.fullmatch(seat_id) is None:
            raise ProgramError(
                "invalid_seat_id", "seat id is invalid", fields=["seat_id"]
            )
        return self.root / f"{seat_id}.json"

    def _read_seat_unlocked(self, seat_id: str) -> dict[str, Any]:
        path = self._seat_path(seat_id)
        if not path.is_file():
            raise ProgramError(
                "unknown_seat", "seat was not found", fields=["seat_id"]
            )
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ProgramError("corrupt_seat", "seat could not be read") from exc
        if not isinstance(data, dict) or data.get("kind") != SEAT_KIND:
            raise ProgramError("corrupt_seat", "seat payload is invalid")
        if data.get("seat_id") != seat_id:
            raise ProgramError("corrupt_seat", "seat id mismatch")
        return data

    def _write_seat_unlocked(self, seat_id: str, body: dict[str, Any]) -> None:
        path = self._seat_path(seat_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(body, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        tmp.replace(path)

    def _load_scoped_unlocked(self, program_id: str, seat_id: str) -> dict[str, Any]:
        # Program must exist in this workspace.
        self.programs._read_program(program_id)
        body = self._read_seat_unlocked(seat_id)
        if body.get("program_id") != program_id or body.get("workspace") != self.workspace:
            raise ProgramError(
                "unknown_seat", "seat was not found", fields=["seat_id"]
            )
        return body

    def _seat_is_busy_unlocked(
        self, program_id: str, seat: dict[str, Any]
    ) -> bool:
        return bool(self._active_attempt_ids_unlocked(program_id, seat))

    def _active_attempt_ids_unlocked(
        self, program_id: str, seat: dict[str, Any]
    ) -> list[str]:
        if self._attempts is None:
            return []
        task_ids = [
            str(tid)
            for tid in (seat.get("assigned_task_ids") or [])
            if isinstance(tid, str)
        ]
        return self._attempts.list_active_attempt_ids_for_tasks_unlocked(
            program_id, task_ids
        )

    def _assert_no_active_attempts_unlocked(
        self, program_id: str, seat: dict[str, Any]
    ) -> None:
        active = self._active_attempt_ids_unlocked(program_id, seat)
        if active:
            raise ProgramError(
                "seat_busy",
                "cannot archive a seat with non-terminal attempts",
                fields=["seat_id"],
            )

    def _task_has_active_attempt_unlocked(
        self, program_id: str, task_id: str
    ) -> bool:
        if self._attempts is None:
            return False
        ids = self._attempts.list_active_attempt_ids_for_tasks_unlocked(
            program_id, [task_id]
        )
        return bool(ids)


def validate_seat_transition(current: str, new_status: str) -> None:
    """Public helper for Agents B/C — raises ``ProgramError`` if illegal."""
    _transition_seat(current, new_status)


def _transition_seat(current: str, nxt: str) -> None:
    if nxt not in SEAT_STATUSES:
        raise ProgramError(
            "invalid_status", "seat status is not recognised", fields=["status"]
        )
    if nxt == current:
        return
    allowed = _SEAT_TRANSITIONS.get(current, frozenset())
    if nxt not in allowed:
        raise ProgramError(
            "invalid_status_transition",
            f"cannot transition seat from {current} to {nxt}",
            fields=["status"],
        )


def _public_seat(body: dict[str, Any]) -> dict[str, Any]:
    return {
        "kind": body.get("kind"),
        "schema_version": body.get("schema_version"),
        "seat_id": body.get("seat_id"),
        "program_id": body.get("program_id"),
        "workspace": body.get("workspace"),
        "role": body.get("role"),
        "title": body.get("title"),
        "mandate": body.get("mandate"),
        "status": body.get("status"),
        "capabilities": list(body.get("capabilities") or []),
        "model_policy": dict(body.get("model_policy") or {"mode": "workspace_default"}),
        "assigned_task_ids": [
            str(tid)
            for tid in (body.get("assigned_task_ids") or [])
            if isinstance(tid, str)
        ],
        "metadata": dict(body.get("metadata") or {}),
        "created_at": body.get("created_at"),
        "updated_at": body.get("updated_at"),
        "deactivated_at": body.get("deactivated_at"),
    }


def _require_role(value: object, *, allow_architect: bool = False) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ProgramError("invalid_request", "role is required", fields=["role"])
    role = value.strip()
    if role in RESERVED_SEAT_ROLES:
        if allow_architect and role == "architect":
            return role
        raise ProgramError(
            "role_reserved",
            "architect seats are reserved for F3b",
            fields=["role"],
        )
    if role not in SEAT_ROLES:
        raise ProgramError(
            "invalid_role", "seat role is not recognised", fields=["role"]
        )
    return role


def _require_text(value: object, field: str, *, max_len: int) -> str:
    if not isinstance(value, str):
        raise ProgramError("invalid_request", f"{field} is required", fields=[field])
    clean = value.strip()
    if not clean:
        raise ProgramError("invalid_request", f"{field} is required", fields=[field])
    if len(clean) > max_len:
        raise ProgramError("invalid_request", f"{field} is too long", fields=[field])
    return clean


def _normalise_capabilities(raw: object) -> list[str]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ProgramError(
            "invalid_request",
            "capabilities must be a list of strings",
            fields=["capabilities"],
        )
    out: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            raise ProgramError(
                "invalid_request",
                "capabilities entries must be non-empty strings",
                fields=["capabilities"],
            )
        out.append(item.strip()[:200])
    if len(out) > 64:
        raise ProgramError(
            "invalid_request", "too many capabilities", fields=["capabilities"]
        )
    return out


def _normalise_model_policy(raw: object) -> dict[str, Any]:
    if raw is None:
        return {"mode": "workspace_default"}
    if not isinstance(raw, dict):
        raise ProgramError(
            "invalid_request", "model_policy must be an object", fields=["model_policy"]
        )
    mode = raw.get("mode", "workspace_default")
    if mode != "workspace_default":
        raise ProgramError(
            "model_policy_deferred",
            "per-seat model overrides are deferred; only workspace_default is allowed",
            fields=["model_policy"],
        )
    unknown = set(raw) - {"mode"}
    if unknown:
        raise ProgramError(
            "model_policy_deferred",
            "per-seat model overrides are deferred",
            fields=["model_policy"],
        )
    return {"mode": "workspace_default"}


def _normalise_seat_metadata(raw: object) -> dict[str, Any]:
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
                    f"secrets are forbidden on seat records ({path}.{key})",
                    fields=["metadata"],
                )
            _reject_secret_keys(child, path=f"{path}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _reject_secret_keys(child, path=f"{path}[{index}]")


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# Re-export for Agents B/C convenience.
__all__ = [
    "HARD_CEILING_MAX_SEATS",
    "RESERVED_SEAT_ROLES",
    "SEAT_KIND",
    "SEAT_ROLES",
    "SEAT_SCHEMA_VERSION",
    "SEAT_STATUSES",
    "SeatStore",
    "validate_seat_transition",
]
