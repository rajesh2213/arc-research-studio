"""HTTP handlers for Research Seats + program events (F3a).

Mounted from ``api.http`` under ``/projects/{name}/programs/{program_id}/seats…``,
``…/events``, and task ``assign`` / ``unassign``. Attempt start/cancel/retry reuse
F2 ``api.attempts`` helpers and Agent B's ``prepare_attempt_start`` gates.

Seat ≠ Attempt ≠ Task ≠ Run. No fake capacity queue — concurrency refuses are 409.
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from api.application import ExecutionChoice
from api.attempts import (
    _adapter,
    _attempt_store,
    _cancel_attempt,
    _program_error as _attempt_program_error,
    _reconcile_if_bound,
    _retry_attempt,
    _start_existing,
)
from api.errors import ApiError
from programs.attempts import AttemptStore
from programs.events import ProgramEventStore
from programs.seats import SeatStore
from programs.store import ProgramError

_NAME = re.compile(r"^[a-z][a-z0-9-]{0,63}\Z")
_PROG = re.compile(r"^prog-[a-z0-9]{8,32}\Z")
_SEAT = re.compile(r"^seat-[a-z0-9]{8,32}\Z")
_TASK = re.compile(r"^task-[a-z0-9]{8,32}\Z")
_ATTEMPT = re.compile(r"^att-[a-z0-9]{8,32}\Z")

SEAT_ROUTE_CATALOG = (
    "POST /projects/{name}/programs/{program_id}/seats",
    "GET /projects/{name}/programs/{program_id}/seats",
    "GET /projects/{name}/programs/{program_id}/seats/{seat_id}",
    "PATCH /projects/{name}/programs/{program_id}/seats/{seat_id}",
    "POST /projects/{name}/programs/{program_id}/seats/{seat_id}/deactivate",
    "DELETE /projects/{name}/programs/{program_id}/seats/{seat_id}",
    "POST /projects/{name}/programs/{program_id}/seats/{seat_id}/tasks",
    "GET /projects/{name}/programs/{program_id}/seats/{seat_id}/tasks",
    "POST /projects/{name}/programs/{program_id}/seats/{seat_id}/start",
    "GET /projects/{name}/programs/{program_id}/seats/{seat_id}/attempts",
    "POST /projects/{name}/programs/{program_id}/seats/{seat_id}/attempts/{attempt_id}/cancel",
    "POST /projects/{name}/programs/{program_id}/seats/{seat_id}/attempts/{attempt_id}/retry",
    "GET /projects/{name}/programs/{program_id}/seats/{seat_id}/events",
    "POST /projects/{name}/programs/{program_id}/tasks/{task_id}/assign",
    "POST /projects/{name}/programs/{program_id}/tasks/{task_id}/unassign",
    "GET /projects/{name}/programs/{program_id}/events",
)


class SeatCreateBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: str = Field(min_length=1, max_length=64)
    title: str = Field(min_length=1, max_length=200)
    mandate: str = Field(min_length=1, max_length=8000)
    status: str = "active"
    capabilities: list[str] | None = None
    model_policy: dict[str, Any] | None = None
    metadata: dict[str, Any] | None = None


class SeatUpdateBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str | None = Field(default=None, min_length=1, max_length=200)
    mandate: str | None = Field(default=None, min_length=1, max_length=8000)
    role: str | None = Field(default=None, min_length=1, max_length=64)
    capabilities: list[str] | None = None
    model_policy: dict[str, Any] | None = None
    metadata: dict[str, Any] | None = None
    status: str | None = None


class SeatDeactivateBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cancel_active_attempts: bool = False


class SeatDeleteBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    purge: bool = False


class SeatAssignedTaskBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1, max_length=200)
    description: str | None = Field(default=None, max_length=20000)
    instructions: str | None = Field(default=None, max_length=20000)
    status: str = "pending"
    priority: int | None = Field(default=None, ge=0, le=1000)
    order: int | None = Field(default=None, ge=0, le=1_000_000)
    metadata: dict[str, Any] | None = None


class SeatAssignBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    seat_id: str = Field(min_length=1, max_length=64)


class SeatStartBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_id: str | None = None
                                                                                           
    grant_id: str | None = Field(default=None, min_length=1, max_length=64)
    problem: dict[str, Any] | None = None
    execution: ExecutionChoice | None = None
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)
    metadata: dict[str, Any] | None = None


def dispatch_seat_routes(
    method: str,
    parts: list[str],
    body: Any,
    application: Any,
    *,
    include_archived: bool = False,
    purge_query: bool = False,
    cursor: str | None = None,
    limit: str | None = None,
) -> Any | None:
    """Handle seat / program-event / assign routes. Returns ``None`` if not matched."""
    if len(parts) < 4 or parts[0] != "projects" or parts[2] != "programs":
        return None

    name = parts[1]
    program_id = parts[3]
    _validate_program_scope(name, program_id)

                                        
    if len(parts) == 5 and parts[4] == "events":
        if method != "GET":
            raise ApiError(405, "method_not_allowed", "this method is not available")
        return _list_program_events(
            application, name, program_id, cursor=cursor, limit=limit
        )

                                            
    if (
        len(parts) == 7
        and parts[4] == "tasks"
        and parts[6] in {"assign", "unassign"}
        and method == "POST"
    ):
        task_id = parts[5]
        if _TASK.fullmatch(task_id) is None:
            raise ApiError(400, "invalid_task_id", "task id is invalid", fields=["task_id"])
        seats = _seat_store(application, name)
        if parts[6] == "assign":
            return _assign_task(seats, name, program_id, task_id, body)
        return _unassign_task(seats, name, program_id, task_id)

              
    if len(parts) < 5 or parts[4] != "seats":
        return None

    seats = _seat_store(application, name)
    attempts = _attempt_store(application, name)
    seats.bind_attempts(attempts)
    attempts.bind_seats(seats)
    adapter = _adapter(application, name, attempts)

             
    if len(parts) == 5:
        if method == "GET":
            rows = seats.list_seats(
                program_id,
                include_archived=include_archived,
                include_busy=True,
            )
            enriched = [
                _enrich_seat(seats, attempts, adapter, program_id, row) for row in rows
            ]
            return {"project": name, "program_id": program_id, "seats": enriched}
        if method == "POST":
            created = _create_seat(seats, program_id, body)
            return {"project": name, "program_id": program_id, "seat": created}
        raise ApiError(405, "method_not_allowed", "this method is not available")

    seat_id = parts[5]
    if _SEAT.fullmatch(seat_id) is None:
        raise ApiError(400, "invalid_seat_id", "seat id is invalid", fields=["seat_id"])

                       
    if len(parts) == 6:
        if method == "GET":
            try:
                seat = seats.get_seat(program_id, seat_id, include_busy=True)
            except ProgramError as exc:
                raise _seat_error(exc) from exc
            return {
                "project": name,
                "program_id": program_id,
                "seat": _enrich_seat(seats, attempts, adapter, program_id, seat),
            }
        if method == "PATCH":
            updated = _update_seat(seats, program_id, seat_id, body)
            return {"project": name, "program_id": program_id, "seat": updated}
        if method == "DELETE":
            deleted = _delete_seat(
                seats, program_id, seat_id, body, purge_query=purge_query
            )
            return {"project": name, "program_id": program_id, "seat": deleted}
        raise ApiError(405, "method_not_allowed", "this method is not available")

    action = parts[6]

                                  
    if len(parts) == 7 and action == "deactivate" and method == "POST":
        return _deactivate_seat(
            application, name, seats, attempts, adapter, program_id, seat_id, body
        )

                             
    if len(parts) == 7 and action == "tasks":
        if method == "GET":
            return _list_seat_tasks(seats, name, program_id, seat_id)
        if method == "POST":
            return _create_assigned_task(seats, name, program_id, seat_id, body)
        raise ApiError(405, "method_not_allowed", "this method is not available")

                             
    if len(parts) == 7 and action == "start" and method == "POST":
        return _start_via_seat(
            application, name, seats, attempts, adapter, program_id, seat_id, body
        )

                                
    if len(parts) == 7 and action == "attempts" and method == "GET":
        return _list_seat_attempts(seats, attempts, adapter, name, program_id, seat_id)

                              
    if len(parts) == 7 and action == "events" and method == "GET":
        return _list_seat_events(
            application, name, program_id, seat_id, cursor=cursor, limit=limit
        )

                                                          
    if (
        len(parts) == 9
        and action == "attempts"
        and parts[8] in {"cancel", "retry"}
        and method == "POST"
    ):
        attempt_id = parts[7]
        if _ATTEMPT.fullmatch(attempt_id) is None:
            raise ApiError(
                400, "invalid_attempt_id", "attempt id is invalid", fields=["attempt_id"]
            )
        task_id = _require_seat_attempt(
            seats, attempts, program_id, seat_id, attempt_id
        )
        if parts[8] == "cancel":
            attempt = _cancel_attempt(attempts, adapter, program_id, task_id, attempt_id)
            return {
                "project": name,
                "program_id": program_id,
                "seat_id": seat_id,
                "task_id": task_id,
                "attempt": attempt,
            }
        attempt = _retry_attempt(
            application, name, attempts, adapter, program_id, task_id, attempt_id, body
        )
        return {
            "project": name,
            "program_id": program_id,
            "seat_id": seat_id,
            "task_id": task_id,
            "attempt": attempt,
        }

    raise ApiError(404, "unknown_route", "the route was not found")


                                                                                


def _create_seat(seats: SeatStore, program_id: str, raw: object) -> dict[str, Any]:
    body = _model(SeatCreateBody, raw)
    try:
        return seats.create_seat(
            program_id,
            role=body.role,
            title=body.title,
            mandate=body.mandate,
            status=body.status,
            capabilities=body.capabilities,
            model_policy=body.model_policy,
            metadata=body.metadata,
        )
    except ProgramError as exc:
        raise _seat_error(exc) from exc


def _update_seat(
    seats: SeatStore, program_id: str, seat_id: str, raw: object
) -> dict[str, Any]:
    body = _model(SeatUpdateBody, raw if raw is not None else {})
    patch = body.model_dump(exclude_unset=True)
    if not patch:
        raise ApiError(400, "invalid_request", "the request is invalid", fields=["body"])
    try:
        return seats.update_seat(program_id, seat_id, patch)
    except ProgramError as exc:
        raise _seat_error(exc) from exc


def _delete_seat(
    seats: SeatStore,
    program_id: str,
    seat_id: str,
    raw: object,
    *,
    purge_query: bool,
) -> dict[str, Any]:
    purge = purge_query
    if raw is not None:
        body = _model(SeatDeleteBody, raw)
        purge = purge or body.purge
    try:
        return seats.delete_seat(program_id, seat_id, purge=purge)
    except ProgramError as exc:
        raise _seat_error(exc) from exc


def _deactivate_seat(
    application: Any,
    name: str,
    seats: SeatStore,
    attempts: AttemptStore,
    adapter: Any,
    program_id: str,
    seat_id: str,
    raw: object,
) -> dict[str, Any]:
    body = _model(SeatDeactivateBody, raw if raw is not None else {})
    try:
        result = seats.deactivate_seat(
            program_id,
            seat_id,
            cancel_active_attempts=body.cancel_active_attempts,
        )
    except ProgramError as exc:
        raise _seat_error(exc) from exc

    cancelled: list[dict[str, Any]] = []
    if body.cancel_active_attempts:
        for attempt_id in list(result.get("active_attempt_ids") or []):
            try:
                attempt = attempts.get_attempt(attempt_id, program_id=program_id)
            except ProgramError:
                continue
            task_id = str(attempt.get("task_id") or "")
            if not task_id:
                continue
            try:
                cancelled.append(
                    _cancel_attempt(attempts, adapter, program_id, task_id, attempt_id)
                )
            except ApiError:
                                                                                
                continue

    seat_public = {
        k: v
        for k, v in result.items()
        if k not in {"active_attempt_ids", "cancel_active_attempts"}
    }
                                                               
    if seat_public.get("role") == "architect":
        from api.architect import notify_architect_seat_deactivated

        notify_architect_seat_deactivated(application, name, program_id, seat_public)

    return {
        "project": name,
        "program_id": program_id,
        "seat": seat_public,
        "cancel_active_attempts": bool(result.get("cancel_active_attempts")),
        "active_attempt_ids": list(result.get("active_attempt_ids") or []),
        "cancelled_attempts": cancelled,
    }


def _create_assigned_task(
    seats: SeatStore, name: str, program_id: str, seat_id: str, raw: object
) -> dict[str, Any]:
    body = _model(SeatAssignedTaskBody, raw)
    try:
        result = seats.create_assigned_task(
            program_id,
            seat_id,
            title=body.title,
            description=body.description,
            instructions=body.instructions,
            status=body.status,
            priority=body.priority,
            order=body.order,
            metadata=body.metadata,
        )
    except ProgramError as exc:
        raise _seat_error(exc) from exc
    return {
        "project": name,
        "program_id": program_id,
        "seat_id": seat_id,
        "task": result["task"],
        "seat": result["seat"],
    }


def _list_seat_tasks(
    seats: SeatStore, name: str, program_id: str, seat_id: str
) -> dict[str, Any]:
    try:
        seat = seats.get_seat(program_id, seat_id)
        all_tasks = seats.programs.list_tasks(program_id, include_archived=True)
    except ProgramError as exc:
        raise _seat_error(exc) from exc
    assigned = set(seat.get("assigned_task_ids") or [])
    tasks = [
        task
        for task in all_tasks
        if isinstance(task, dict) and task.get("task_id") in assigned
    ]
                                   
    order = {tid: index for index, tid in enumerate(seat.get("assigned_task_ids") or [])}
    tasks.sort(key=lambda item: order.get(str(item.get("task_id")), 10_000))
    return {
        "project": name,
        "program_id": program_id,
        "seat_id": seat_id,
        "tasks": tasks,
    }


def _assign_task(
    seats: SeatStore, name: str, program_id: str, task_id: str, raw: object
) -> dict[str, Any]:
    body = _model(SeatAssignBody, raw)
    if _SEAT.fullmatch(body.seat_id) is None:
        raise ApiError(400, "invalid_seat_id", "seat id is invalid", fields=["seat_id"])
    try:
        result = seats.assign_task(program_id, task_id, body.seat_id)
    except ProgramError as exc:
        raise _seat_error(exc) from exc
    return {
        "project": name,
        "program_id": program_id,
        "task": result["task"],
        "seat": result["seat"],
        "unchanged": bool(result.get("unchanged")),
    }


def _unassign_task(
    seats: SeatStore, name: str, program_id: str, task_id: str
) -> dict[str, Any]:
    try:
        result = seats.unassign_task(program_id, task_id)
    except ProgramError as exc:
        raise _seat_error(exc) from exc
    return {
        "project": name,
        "program_id": program_id,
        "task": result["task"],
        "seat": result.get("seat"),
        "unchanged": bool(result.get("unchanged")),
    }


def _start_via_seat(
    application: Any,
    name: str,
    seats: SeatStore,
    attempts: AttemptStore,
    adapter: Any,
    program_id: str,
    seat_id: str,
    raw: object,
) -> dict[str, Any]:
    """Create (if needed) + start an Attempt for a seat-assigned Task."""
    body = _model(SeatStartBody, raw if raw is not None else {})
    try:
        seat = seats.get_seat(program_id, seat_id)
    except ProgramError as exc:
        raise _seat_error(exc) from exc
    if seat.get("status") != "active":
        raise ApiError(
            409,
            "seat_not_active",
            "cannot start attempts on an inactive or archived seat",
            fields=["seat_id"],
        )

    task_id = body.task_id
    assigned = [str(tid) for tid in (seat.get("assigned_task_ids") or []) if isinstance(tid, str)]
    if task_id is None:
        if len(assigned) != 1:
            raise ApiError(
                400,
                "invalid_request",
                "task_id is required when the seat has zero or multiple assigned tasks",
                fields=["task_id"],
            )
        task_id = assigned[0]
    if _TASK.fullmatch(task_id) is None:
        raise ApiError(400, "invalid_task_id", "task id is invalid", fields=["task_id"])
    if task_id not in assigned:
        raise ApiError(
            404,
            "unknown_task",
            "task is not assigned to this seat",
            fields=["task_id"],
        )

                                                                                
                                                                        
    try:
        existing = attempts.list_attempts(program_id, task_id)
    except ProgramError as exc:
        raise _seat_error(exc) from exc
    queued = next((row for row in existing if row.get("status") == "queued"), None)
    if queued is None:
        try:
            queued = attempts.create_attempt(
                program_id,
                task_id,
                metadata=body.metadata,
            )
        except ProgramError as exc:
            raise _seat_error(exc) from exc
    attempt_id = str(queued["attempt_id"])

    if not body.grant_id:
        return {
            "project": name,
            "program_id": program_id,
            "seat_id": seat_id,
            "task_id": task_id,
            "attempt": queued,
            "prepared": True,
            "note": (
                "E2: Attempt prepared (queued). Issue an Attempt-scoped "
                "ExecutionGrant, then POST start with grant_id."
            ),
        }

    attempt = _start_existing(
        application,
        name,
        attempts,
        adapter,
        program_id,
        task_id,
        attempt_id,
        grant_id=body.grant_id,
        problem=body.problem,
        execution=body.execution,
        metadata=body.metadata,
        idempotency_key=body.idempotency_key
        or f"seat-start:{attempt_id}:{body.grant_id}",
    )
    return {
        "project": name,
        "program_id": program_id,
        "seat_id": seat_id,
        "task_id": task_id,
        "attempt": attempt,
    }


def _list_seat_attempts(
    seats: SeatStore,
    attempts: AttemptStore,
    adapter: Any,
    name: str,
    program_id: str,
    seat_id: str,
) -> dict[str, Any]:
    try:
        seat = seats.get_seat(program_id, seat_id)
    except ProgramError as exc:
        raise _seat_error(exc) from exc
    assigned = set(seat.get("assigned_task_ids") or [])
    rows: list[dict[str, Any]] = []
    for task_id in seat.get("assigned_task_ids") or []:
        if not isinstance(task_id, str) or task_id not in assigned:
            continue
        try:
            for item in attempts.list_attempts(program_id, task_id):
                if item.get("seat_id") not in {None, seat_id}:
                    continue
                rows.append(_reconcile_if_bound(adapter, item))
        except ProgramError as exc:
            raise _seat_error(exc) from exc
    rows.sort(key=lambda item: str(item.get("created_at") or ""))
    return {
        "project": name,
        "program_id": program_id,
        "seat_id": seat_id,
        "attempts": rows,
    }


def _list_program_events(
    application: Any,
    name: str,
    program_id: str,
    *,
    cursor: str | None,
    limit: str | None,
) -> dict[str, Any]:
    store = _event_store(application, name)
    after, lim = _parse_cursor_limit(cursor, limit)
    try:
        batch = store.list_events(program_id, cursor=after, limit=lim)
    except ProgramError as exc:
        raise _seat_error(exc) from exc
    return {
        "project": name,
        "program_id": program_id,
        "events": batch["events"],
        "cursor": batch["cursor"],
        "next_cursor": batch["next_cursor"],
        "has_more": batch["has_more"],
    }


def _list_seat_events(
    application: Any,
    name: str,
    program_id: str,
    seat_id: str,
    *,
    cursor: str | None,
    limit: str | None,
) -> dict[str, Any]:
                                                    
    seats = _seat_store(application, name)
    try:
        seats.get_seat(program_id, seat_id)
    except ProgramError as exc:
        raise _seat_error(exc) from exc
    store = _event_store(application, name)
    after, lim = _parse_cursor_limit(cursor, limit)
    try:
                                                                                        
        batch = store.list_events(program_id, cursor=after, limit=max(lim * 4, lim))
    except ProgramError as exc:
        raise _seat_error(exc) from exc
    selected = [
        event
        for event in batch["events"]
        if event.get("seat_id") == seat_id
    ][:lim]
    next_cursor = after
    if selected:
        next_cursor = int(selected[-1]["sequence"])
    elif batch["events"]:
        next_cursor = int(batch["next_cursor"])
    has_more = bool(
        batch["has_more"]
        or (
            batch["events"]
            and selected
            and int(selected[-1]["sequence"]) < int(batch["events"][-1]["sequence"])
        )
    )
    return {
        "project": name,
        "program_id": program_id,
        "seat_id": seat_id,
        "events": selected,
        "cursor": after,
        "next_cursor": next_cursor,
        "has_more": has_more,
    }


                                                                                


def _enrich_seat(
    seats: SeatStore,
    attempts: AttemptStore,
    adapter: Any,
    program_id: str,
    seat: dict[str, Any],
) -> dict[str, Any]:
    """Attach derived busy flag + active attempt summary (not persisted)."""
    out = dict(seat)
    seat_id = str(seat.get("seat_id") or "")
    active: list[dict[str, Any]] = []
    for task_id in seat.get("assigned_task_ids") or []:
        if not isinstance(task_id, str):
            continue
        try:
            for item in attempts.list_attempts(program_id, task_id):
                if item.get("seat_id") not in {None, seat_id}:
                    continue
                status = str(item.get("status") or "")
                if status in {"queued", "starting", "running", "cancel_requested"}:
                    active.append(_reconcile_if_bound(adapter, item))
        except ProgramError:
            continue
    out["busy"] = bool(active)
    out["active_attempts"] = [
        {
            "attempt_id": row.get("attempt_id"),
            "task_id": row.get("task_id"),
            "status": row.get("status"),
            "run_id": row.get("run_id"),
            "runtime_execution_id": row.get("runtime_execution_id"),
        }
        for row in active
    ]
    return out


def _require_seat_attempt(
    seats: SeatStore,
    attempts: AttemptStore,
    program_id: str,
    seat_id: str,
    attempt_id: str,
) -> str:
    try:
        seats.get_seat(program_id, seat_id)
        attempt = attempts.get_attempt(attempt_id, program_id=program_id)
    except ProgramError as exc:
        raise _seat_error(exc) from exc
    if attempt.get("seat_id") != seat_id:
        raise ApiError(404, "unknown_attempt", "attempt was not found", fields=["attempt_id"])
    task_id = attempt.get("task_id")
    if not isinstance(task_id, str) or not task_id:
        raise ApiError(404, "unknown_attempt", "attempt was not found", fields=["attempt_id"])
    return task_id


                                                                                


def _seat_store(application: Any, name: str) -> SeatStore:
    if _NAME.fullmatch(name) is None:
        raise ApiError(400, "invalid_request", "the request is invalid", fields=["project"])
                                                              
    return SeatStore(application.program_store(name), workspace=name)


def _event_store(application: Any, name: str) -> ProgramEventStore:
    if _NAME.fullmatch(name) is None:
        raise ApiError(400, "invalid_request", "the request is invalid", fields=["project"])
    return ProgramEventStore(application.program_store(name))


def _validate_program_scope(name: str, program_id: str) -> None:
    if _NAME.fullmatch(name) is None:
        raise ApiError(400, "invalid_request", "the request is invalid", fields=["project"])
    if _PROG.fullmatch(program_id) is None:
        raise ApiError(400, "invalid_program_id", "program id is invalid", fields=["program_id"])


def _parse_cursor_limit(
    cursor: str | None, limit: str | None
) -> tuple[int | None, int]:
    after: int | None = None
    if cursor not in {None, ""}:
        try:
            after = int(cursor)
        except (TypeError, ValueError) as exc:
            raise ApiError(
                400, "invalid_request", "cursor must be a non-negative integer", fields=["cursor"]
            ) from exc
        if after < 0:
            raise ApiError(
                400, "invalid_request", "cursor must be a non-negative integer", fields=["cursor"]
            )
    lim = 100
    if limit not in {None, ""}:
        try:
            lim = int(limit)
        except (TypeError, ValueError) as exc:
            raise ApiError(
                400, "invalid_request", "limit must be an integer 1..500", fields=["limit"]
            ) from exc
    return after, lim


def _model(kind: type[BaseModel], raw: object) -> Any:
    try:
        return kind.model_validate(raw if raw is not None else {})
    except ValidationError as exc:
        names = []
        for item in exc.errors():
            location = item.get("loc") or ()
            names.append(".".join(str(part) for part in location) or "body")
        raise ApiError(
            400, "invalid_request", "the request is invalid", fields=sorted(set(names))
        ) from exc


def _seat_error(exc: ProgramError) -> ApiError:
    code = exc.code
    if code in {
        "unknown_program",
        "unknown_task",
        "unknown_seat",
        "unknown_attempt",
    }:
        return ApiError(404, code, str(exc), fields=exc.fields or None)
    if code in {
        "active_attempt_exists",
        "attempt_cap_exceeded",
        "seat_active_attempt_exists",
        "program_concurrency_exceeded",
        "seat_cap_exceeded",
        "capacity",
        "isolation_violation",
        "invalid_status_transition",
        "seat_busy",
        "seat_not_active",
        "task_has_active_attempt",
        "program_archived",
        "not_archived",
        "retry_not_terminal",
    }:
        return ApiError(409, code, str(exc), fields=exc.fields or None)
    if code in {
        "invalid_seat_id",
        "invalid_program_id",
        "invalid_task_id",
        "invalid_attempt_id",
        "invalid_role",
        "role_reserved",
        "model_policy_deferred",
        "secrets_forbidden",
        "invalid_status",
        "invalid_event_type",
        "invalid_request",
        "corrupt_seat",
        "corrupt_program",
    }:
        return ApiError(400, code, str(exc), fields=exc.fields or None)
                                                       
    return _attempt_program_error(exc)
