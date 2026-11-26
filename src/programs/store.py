"""Workspace-scoped Research Program + Task persistence (F1).

Programs and tasks live as JSON under ``<workspace>/programs/``. This mirrors
conversations and lineage: no SQLite schema bump, and existing runs /
conversations / artifacts are untouched.

Each program is one document; tasks are nested for referential integrity.
Extension points: F2 ``attempt_ids`` on tasks; F3a ``seat_id`` on tasks and
``seat_ids`` index on programs. Pre-F3a documents omit these keys and remain valid.
"""

from __future__ import annotations

import json
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any

_PROGRAM = re.compile(r"^prog-[a-z0-9]{8,32}\Z")
_TASK = re.compile(r"^task-[a-z0-9]{8,32}\Z")
_SEAT = re.compile(r"^seat-[a-z0-9]{8,32}\Z")

PROGRAM_STATUSES = frozenset(
    {"draft", "active", "paused", "completed", "archived"}
)
TASK_STATUSES = frozenset(
    {"pending", "ready", "in_progress", "blocked", "completed", "cancelled", "archived"}
)
COORDINATION_MODES = frozenset(
    {
        "operator_directed",
        "independent_exploration",
        "specialist_collaboration",
        "adversarial_review",
    }
)

# Allowed transitions; identity (same status) is always allowed by update paths.
_PROGRAM_TRANSITIONS: dict[str, frozenset[str]] = {
    "draft": frozenset({"active", "archived"}),
    "active": frozenset({"paused", "completed", "archived"}),
    "paused": frozenset({"active", "completed", "archived"}),
    "completed": frozenset({"archived"}),
    "archived": frozenset(),
}
_TASK_TRANSITIONS: dict[str, frozenset[str]] = {
    "pending": frozenset({"ready", "in_progress", "blocked", "cancelled", "archived"}),
    "ready": frozenset({"in_progress", "blocked", "cancelled", "archived"}),
    "in_progress": frozenset({"blocked", "completed", "cancelled", "archived"}),
    "blocked": frozenset({"ready", "in_progress", "cancelled", "archived"}),
    "completed": frozenset({"archived"}),
    "cancelled": frozenset({"archived"}),
    "archived": frozenset(),
}

_TITLE_MAX = 200
_OBJECTIVE_MAX = 8_000
_DESCRIPTION_MAX = 20_000
_INSTRUCTIONS_MAX = 20_000


class ProgramError(ValueError):
    def __init__(self, code: str, message: str, *, fields: list[str] | None = None) -> None:
        self.code = code
        self.fields = list(fields or [])
        super().__init__(message)


class ProgramStore:
    """One store rooted at a workspace directory."""

    def __init__(self, workspace_root: Path) -> None:
        self.workspace_root = Path(workspace_root)
        self.root = self.workspace_root / "programs"
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()


    def create_program(
        self,
        *,
        title: str,
        objective: str,
        description: str | None = None,
        coordination_mode: str = "operator_directed",
        budgets: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        status: str = "draft",
    ) -> dict[str, Any]:
        title_clean = _require_text(title, "title", max_len=_TITLE_MAX)
        objective_clean = _require_text(objective, "objective", max_len=_OBJECTIVE_MAX)
        description_clean = _optional_text(description, "description", max_len=_DESCRIPTION_MAX)
        if coordination_mode not in COORDINATION_MODES:
            raise ProgramError(
                "invalid_coordination_mode",
                "coordination_mode is not recognised",
                fields=["coordination_mode"],
            )
        if status not in PROGRAM_STATUSES:
            raise ProgramError("invalid_status", "program status is not recognised", fields=["status"])
        if status == "archived":
            raise ProgramError("invalid_status", "new programs cannot start archived", fields=["status"])
        budget_body = _normalise_budgets(budgets)
        meta = _normalise_metadata(metadata)
        program_id = f"prog-{uuid.uuid4().hex[:16]}"
        now = _now()
        body = {
            "kind": "research_program",
            "schema_version": 1,
            "program_id": program_id,
            "title": title_clean,
            "objective": objective_clean,
            "description": description_clean,
            "status": status,
            "coordination_mode": coordination_mode,
            "budgets": budget_body,
            "metadata": meta,
            "created_at": now,
            "updated_at": now,
            "tasks": [],
            "seat_ids": [],
        }
        with self._lock:
            self._write_program(program_id, body)
        return _public_program(body)

    def list_programs(self, *, include_archived: bool = False) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for path in sorted(self.root.glob("prog-*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(data, dict) or data.get("kind") != "research_program":
                continue
            if not include_archived and data.get("status") == "archived":
                continue
            rows.append(_program_summary(data))
        rows.sort(key=lambda item: str(item.get("updated_at") or ""), reverse=True)
        return rows

    def get_program(self, program_id: str, *, include_tasks: bool = True) -> dict[str, Any]:
        with self._lock:
            body = self._read_program(program_id)
        return _public_program(body, include_tasks=include_tasks)

    def update_program(self, program_id: str, patch: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(patch, dict):
            raise ProgramError("invalid_request", "update body must be an object", fields=["body"])
        unknown = set(patch) - {
            "title",
            "objective",
            "description",
            "status",
            "coordination_mode",
            "budgets",
            "metadata",
        }
        if unknown:
            raise ProgramError(
                "invalid_request",
                "unknown program fields",
                fields=sorted(unknown),
            )
        with self._lock:
            body = self._read_program(program_id)
            if "title" in patch:
                body["title"] = _require_text(patch["title"], "title", max_len=_TITLE_MAX)
            if "objective" in patch:
                body["objective"] = _require_text(patch["objective"], "objective", max_len=_OBJECTIVE_MAX)
            if "description" in patch:
                body["description"] = _optional_text(
                    patch["description"], "description", max_len=_DESCRIPTION_MAX
                )
            if "coordination_mode" in patch:
                mode = patch["coordination_mode"]
                if mode not in COORDINATION_MODES:
                    raise ProgramError(
                        "invalid_coordination_mode",
                        "coordination_mode is not recognised",
                        fields=["coordination_mode"],
                    )
                body["coordination_mode"] = mode
            if "budgets" in patch:
                body["budgets"] = _normalise_budgets(patch["budgets"])
            if "metadata" in patch:
                body["metadata"] = _normalise_metadata(patch["metadata"])
            if "status" in patch:
                _transition(body["status"], patch["status"], _PROGRAM_TRANSITIONS, "program")
                body["status"] = patch["status"]
            body["updated_at"] = _now()
            self._write_program(program_id, body)
            return _public_program(body)

    def archive_program(self, program_id: str) -> dict[str, Any]:
        return self.update_program(program_id, {"status": "archived"})

    def delete_program(self, program_id: str, *, purge: bool = False) -> dict[str, Any]:
        """Archive by default. ``purge=True`` permanently removes an archived program."""
        with self._lock:
            body = self._read_program(program_id)
            if not purge:
                if body["status"] != "archived":
                    _transition(body["status"], "archived", _PROGRAM_TRANSITIONS, "program")
                    body["status"] = "archived"
                    body["updated_at"] = _now()
                    # Archive child tasks that are not already terminal-archived.
                    for task in body.get("tasks") or []:
                        if isinstance(task, dict) and task.get("status") != "archived":
                            current = str(task.get("status") or "pending")
                            if "archived" in _TASK_TRANSITIONS.get(current, frozenset()):
                                task["status"] = "archived"
                                task["updated_at"] = body["updated_at"]
                    self._write_program(program_id, body)
                return _public_program(body)
            if body.get("status") != "archived":
                raise ProgramError(
                    "not_archived",
                    "only archived programs can be purged",
                    fields=["status"],
                )
            path = self._program_path(program_id)
            path.unlink(missing_ok=True)
            return {"program_id": program_id, "purged": True}


    def create_task(
        self,
        program_id: str,
        *,
        title: str,
        description: str | None = None,
        instructions: str | None = None,
        status: str = "pending",
        priority: int | None = None,
        order: int | None = None,
        metadata: dict[str, Any] | None = None,
        seat_id: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            return self.create_task_unlocked(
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

    def create_task_unlocked(
        self,
        program_id: str,
        *,
        title: str,
        description: str | None = None,
        instructions: str | None = None,
        status: str = "pending",
        priority: int | None = None,
        order: int | None = None,
        metadata: dict[str, Any] | None = None,
        seat_id: str | None = None,
    ) -> dict[str, Any]:
        """Create a task while the caller already holds ``self._lock``.

        ``seat_id`` is stored on the task when provided. Prefer ``SeatStore``
        assignment helpers so seat ``assigned_task_ids`` stay in sync; this
        path is used by SeatStore.create_assigned_task under one lock.
        """
        title_clean = _require_text(title, "title", max_len=_TITLE_MAX)
        description_clean = _optional_text(description, "description", max_len=_DESCRIPTION_MAX)
        instructions_clean = _optional_text(instructions, "instructions", max_len=_INSTRUCTIONS_MAX)
        if status not in TASK_STATUSES:
            raise ProgramError("invalid_status", "task status is not recognised", fields=["status"])
        if status == "archived":
            raise ProgramError("invalid_status", "new tasks cannot start archived", fields=["status"])
        priority_val = _optional_int(priority, "priority", minimum=0, maximum=1_000)
        order_val = _optional_int(order, "order", minimum=0, maximum=1_000_000)
        meta = _normalise_metadata(metadata)
        seat_val = _optional_seat_id(seat_id)
        task_id = f"task-{uuid.uuid4().hex[:16]}"
        now = _now()
        task: dict[str, Any] = {
            "task_id": task_id,
            "program_id": program_id,
            "title": title_clean,
            "description": description_clean,
            "instructions": instructions_clean,
            "status": status,
            "priority": priority_val,
            "order": order_val,
            "metadata": meta,
            "seat_id": seat_val,
            "created_at": now,
            "updated_at": now,
        }
        body = self._read_program(program_id)
        if body.get("status") == "archived":
            raise ProgramError(
                "program_archived",
                "cannot add tasks to an archived program",
                fields=["program_id"],
            )
        tasks = list(body.get("tasks") or [])
        if order_val is None:
            task["order"] = len(tasks)
        tasks.append(task)
        body["tasks"] = tasks
        body["updated_at"] = now
        self._write_program(program_id, body)
        return dict(task)

    def list_tasks(self, program_id: str, *, include_archived: bool = False) -> list[dict[str, Any]]:
        with self._lock:
            body = self._read_program(program_id)
        rows = []
        for task in body.get("tasks") or []:
            if not isinstance(task, dict):
                continue
            if not include_archived and task.get("status") == "archived":
                continue
            rows.append(dict(task))
        rows.sort(key=lambda item: (item.get("order") is None, item.get("order") or 0, item.get("created_at") or ""))
        return rows

    def get_task(self, program_id: str, task_id: str) -> dict[str, Any]:
        with self._lock:
            body = self._read_program(program_id)
            task = self._find_task(body, task_id)
        return dict(task)

    def update_task(self, program_id: str, task_id: str, patch: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(patch, dict):
            raise ProgramError("invalid_request", "update body must be an object", fields=["body"])
        unknown = set(patch) - {
            "title",
            "description",
            "instructions",
            "status",
            "priority",
            "order",
            "metadata",
            "seat_id",
        }
        if unknown:
            raise ProgramError("invalid_request", "unknown task fields", fields=sorted(unknown))
        with self._lock:
            body = self._read_program(program_id)
            task = self._find_task(body, task_id)
            if "title" in patch:
                task["title"] = _require_text(patch["title"], "title", max_len=_TITLE_MAX)
            if "description" in patch:
                task["description"] = _optional_text(
                    patch["description"], "description", max_len=_DESCRIPTION_MAX
                )
            if "instructions" in patch:
                task["instructions"] = _optional_text(
                    patch["instructions"], "instructions", max_len=_INSTRUCTIONS_MAX
                )
            if "priority" in patch:
                task["priority"] = _optional_int(patch["priority"], "priority", minimum=0, maximum=1_000)
            if "order" in patch:
                task["order"] = _optional_int(patch["order"], "order", minimum=0, maximum=1_000_000)
            if "metadata" in patch:
                task["metadata"] = _normalise_metadata(patch["metadata"])
            if "status" in patch:
                _transition(task["status"], patch["status"], _TASK_TRANSITIONS, "task")
                task["status"] = patch["status"]
            # seat_id on PATCH only clears or sets the field — SeatStore.assign/unassign
            # keep seat.assigned_task_ids consistent. Direct PATCH is for Agent C
            # thin wiring; prefer SeatStore helpers.
            if "seat_id" in patch:
                task["seat_id"] = _optional_seat_id(patch["seat_id"])
            now = _now()
            task["updated_at"] = now
            body["updated_at"] = now
            self._write_program(program_id, body)
            return dict(task)

    def archive_task(self, program_id: str, task_id: str) -> dict[str, Any]:
        return self.update_task(program_id, task_id, {"status": "archived"})

    def delete_task(self, program_id: str, task_id: str, *, purge: bool = False) -> dict[str, Any]:
        with self._lock:
            body = self._read_program(program_id)
            task = self._find_task(body, task_id)
            if not purge:
                if task["status"] != "archived":
                    _transition(task["status"], "archived", _TASK_TRANSITIONS, "task")
                    task["status"] = "archived"
                    now = _now()
                    task["updated_at"] = now
                    body["updated_at"] = now
                    self._write_program(program_id, body)
                return dict(task)
            if task.get("status") != "archived":
                raise ProgramError(
                    "not_archived",
                    "only archived tasks can be purged",
                    fields=["status"],
                )
            body["tasks"] = [
                item
                for item in (body.get("tasks") or [])
                if not (isinstance(item, dict) and item.get("task_id") == task_id)
            ]
            body["updated_at"] = _now()
            self._write_program(program_id, body)
            return {"task_id": task_id, "program_id": program_id, "purged": True}

    # --- Attempt index hooks ------------------------------------------------------

    def append_attempt_id_unlocked(
        self, program_id: str, task_id: str, attempt_id: str
    ) -> list[str]:
        """Append ``attempt_id`` to ``task.attempt_ids``.

        Caller **must** hold ``self._lock`` (AttemptStore coordinates attempt
        file writes with this index update under the same program lock).
        """
        if not isinstance(attempt_id, str) or not attempt_id.startswith("att-"):
            raise ProgramError(
                "invalid_attempt_id", "attempt id is invalid", fields=["attempt_id"]
            )
        body = self._read_program(program_id)
        task = self._find_task(body, task_id)
        ids = [
            str(item) for item in (task.get("attempt_ids") or []) if isinstance(item, str)
        ]
        if attempt_id in ids:
            raise ProgramError(
                "duplicate_attempt_id",
                "attempt id is already listed on this task",
                fields=["attempt_id"],
            )
        ids.append(attempt_id)
        task["attempt_ids"] = ids
        now = _now()
        task["updated_at"] = now
        body["updated_at"] = now
        self._write_program(program_id, body)
        return list(ids)

    def list_task_attempt_ids(self, program_id: str, task_id: str) -> list[str]:
        with self._lock:
            body = self._read_program(program_id)
            task = self._find_task(body, task_id)
            return [
                str(item)
                for item in (task.get("attempt_ids") or [])
                if isinstance(item, str)
            ]


    def append_seat_id_unlocked(self, program_id: str, seat_id: str) -> list[str]:
        """Append ``seat_id`` to ``program.seat_ids``. Caller must hold ``_lock``."""
        if _SEAT.fullmatch(seat_id) is None:
            raise ProgramError(
                "invalid_seat_id", "seat id is invalid", fields=["seat_id"]
            )
        body = self._read_program(program_id)
        ids = [
            str(item) for item in (body.get("seat_ids") or []) if isinstance(item, str)
        ]
        if seat_id in ids:
            raise ProgramError(
                "duplicate_seat_id",
                "seat id is already listed on this program",
                fields=["seat_id"],
            )
        ids.append(seat_id)
        body["seat_ids"] = ids
        body["updated_at"] = _now()
        self._write_program(program_id, body)
        return list(ids)

    def remove_seat_id_unlocked(self, program_id: str, seat_id: str) -> list[str]:
        """Remove ``seat_id`` from ``program.seat_ids``. Caller must hold ``_lock``."""
        body = self._read_program(program_id)
        ids = [
            str(item)
            for item in (body.get("seat_ids") or [])
            if isinstance(item, str) and item != seat_id
        ]
        body["seat_ids"] = ids
        body["updated_at"] = _now()
        self._write_program(program_id, body)
        return list(ids)

    def list_seat_ids_unlocked(self, program_id: str) -> list[str]:
        body = self._read_program(program_id)
        return [
            str(item) for item in (body.get("seat_ids") or []) if isinstance(item, str)
        ]

    def list_seat_ids(self, program_id: str) -> list[str]:
        with self._lock:
            return self.list_seat_ids_unlocked(program_id)


    def _program_path(self, program_id: str) -> Path:
        if _PROGRAM.fullmatch(program_id) is None:
            raise ProgramError("invalid_program_id", "program id is invalid", fields=["program_id"])
        return self.root / f"{program_id}.json"

    def _read_program(self, program_id: str) -> dict[str, Any]:
        path = self._program_path(program_id)
        if not path.is_file():
            raise ProgramError("unknown_program", "program was not found", fields=["program_id"])
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ProgramError("corrupt_program", "program could not be read") from exc
        if not isinstance(data, dict) or data.get("kind") != "research_program":
            raise ProgramError("corrupt_program", "program payload is invalid")
        if data.get("program_id") != program_id:
            raise ProgramError("corrupt_program", "program id mismatch")
        return data

    def _write_program(self, program_id: str, body: dict[str, Any]) -> None:
        path = self._program_path(program_id)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(body, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(path)

    def _find_task(self, body: dict[str, Any], task_id: str) -> dict[str, Any]:
        if _TASK.fullmatch(task_id) is None:
            raise ProgramError("invalid_task_id", "task id is invalid", fields=["task_id"])
        for task in body.get("tasks") or []:
            if isinstance(task, dict) and task.get("task_id") == task_id:
                return task
        raise ProgramError("unknown_task", "task was not found", fields=["task_id"])


def _public_program(body: dict[str, Any], *, include_tasks: bool = True) -> dict[str, Any]:
    seat_ids = [
        str(item) for item in (body.get("seat_ids") or []) if isinstance(item, str)
    ]
    out = {
        "kind": body.get("kind"),
        "schema_version": body.get("schema_version"),
        "program_id": body.get("program_id"),
        "title": body.get("title"),
        "objective": body.get("objective"),
        "description": body.get("description"),
        "status": body.get("status"),
        "coordination_mode": body.get("coordination_mode"),
        "budgets": dict(body.get("budgets") or {}),
        "metadata": dict(body.get("metadata") or {}),
        "created_at": body.get("created_at"),
        "updated_at": body.get("updated_at"),
        "task_count": len(body.get("tasks") or []),
        "seat_ids": seat_ids,
        "seat_count": len(seat_ids),
    }
    if include_tasks:
        out["tasks"] = [dict(task) for task in (body.get("tasks") or []) if isinstance(task, dict)]
    return out


def _program_summary(body: dict[str, Any]) -> dict[str, Any]:
    seat_ids = [
        str(item) for item in (body.get("seat_ids") or []) if isinstance(item, str)
    ]
    return {
        "program_id": body.get("program_id"),
        "title": body.get("title"),
        "objective": body.get("objective"),
        "status": body.get("status"),
        "coordination_mode": body.get("coordination_mode"),
        "created_at": body.get("created_at"),
        "updated_at": body.get("updated_at"),
        "task_count": len(body.get("tasks") or []),
        "seat_count": len(seat_ids),
    }


def _transition(current: str, nxt: str, table: dict[str, frozenset[str]], kind: str) -> None:
    if nxt not in (PROGRAM_STATUSES if kind == "program" else TASK_STATUSES):
        raise ProgramError("invalid_status", f"{kind} status is not recognised", fields=["status"])
    if nxt == current:
        return
    allowed = table.get(current, frozenset())
    if nxt not in allowed:
        raise ProgramError(
            "invalid_status_transition",
            f"cannot transition {kind} from {current} to {nxt}",
            fields=["status"],
        )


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


def _optional_int(
    value: object,
    field: str,
    *,
    minimum: int,
    maximum: int,
) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ProgramError("invalid_request", f"{field} must be an integer", fields=[field])
    if value < minimum or value > maximum:
        raise ProgramError("invalid_request", f"{field} is out of range", fields=[field])
    return value


def _normalise_budgets(raw: object) -> dict[str, Any]:
    """Record budget caps only — F1 does not enforce them."""
    if raw is None:
        return {
            "max_seats": None,
            "max_rounds": None,
            "max_concurrent_attempts": None,
            "spend_usd": None,
        }
    if not isinstance(raw, dict):
        raise ProgramError("invalid_request", "budgets must be an object", fields=["budgets"])
    allowed = {"max_seats", "max_rounds", "max_concurrent_attempts", "spend_usd"}
    unknown = set(raw) - allowed
    if unknown:
        raise ProgramError("invalid_request", "unknown budget fields", fields=sorted(unknown))
    out: dict[str, Any] = {
        "max_seats": None,
        "max_rounds": None,
        "max_concurrent_attempts": None,
        "spend_usd": None,
    }
    for key in ("max_seats", "max_rounds", "max_concurrent_attempts"):
        if key not in raw:
            continue
        value = raw[key]
        if value is None:
            out[key] = None
            continue
        if isinstance(value, bool) or not isinstance(value, int) or value < 0 or value > 10_000:
            raise ProgramError("invalid_request", f"{key} is invalid", fields=["budgets", key])
        out[key] = value
    if "spend_usd" in raw:
        spend = raw["spend_usd"]
        if spend is None:
            out["spend_usd"] = None
        elif isinstance(spend, bool) or not isinstance(spend, (int, float)) or spend < 0 or spend > 1_000_000:
            raise ProgramError("invalid_request", "spend_usd is invalid", fields=["budgets", "spend_usd"])
        else:
            out["spend_usd"] = float(spend)
    return out


def _normalise_metadata(raw: object) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ProgramError("invalid_request", "metadata must be an object", fields=["metadata"])
    # Shallow copy; reject non-JSON-scalar nesting beyond one object level of primitives/lists.
    try:
        encoded = json.dumps(raw)
    except (TypeError, ValueError) as exc:
        raise ProgramError("invalid_request", "metadata must be JSON-serialisable", fields=["metadata"]) from exc
    if len(encoded) > 16_384:
        raise ProgramError("invalid_request", "metadata is too large", fields=["metadata"])
    return dict(raw)


def _optional_seat_id(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ProgramError(
            "invalid_seat_id", "seat id is invalid", fields=["seat_id"]
        )
    clean = value.strip()
    if not clean:
        return None
    if _SEAT.fullmatch(clean) is None:
        raise ProgramError(
            "invalid_seat_id", "seat id is invalid", fields=["seat_id"]
        )
    return clean


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
