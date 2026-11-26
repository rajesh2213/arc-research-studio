"""HTTP handlers for Research Program + Task (F1).

Mounted from ``api.http`` against ``/projects/{name}/programs…``. Workspace
resolution uses ``LocalApplication.open_project`` + ``application.root`` so this
module does not need concurrent edits to ``application.py``.

Integrator may later add thin ``LocalApplication`` facades; see proposed patch
in the F1 report.
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from api.errors import ApiError
from programs.store import ProgramError, ProgramStore

_NAME = re.compile(r"^[a-z][a-z0-9-]{0,63}\Z")

PROGRAM_ROUTE_CATALOG = (
    "GET /projects/{name}/programs",
    "POST /projects/{name}/programs",
    "GET /projects/{name}/programs/{program_id}",
    "PATCH /projects/{name}/programs/{program_id}",
    "DELETE /projects/{name}/programs/{program_id}",
    "GET /projects/{name}/programs/{program_id}/tasks",
    "POST /projects/{name}/programs/{program_id}/tasks",
    "GET /projects/{name}/programs/{program_id}/tasks/{task_id}",
    "PATCH /projects/{name}/programs/{program_id}/tasks/{task_id}",
    "DELETE /projects/{name}/programs/{program_id}/tasks/{task_id}",
)


class ProgramCreateBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1, max_length=200)
    objective: str = Field(min_length=1, max_length=8000)
    description: str | None = Field(default=None, max_length=20000)
    coordination_mode: str = "operator_directed"
    budgets: dict[str, Any] | None = None
    metadata: dict[str, Any] | None = None
    status: str = "draft"


class ProgramUpdateBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str | None = Field(default=None, min_length=1, max_length=200)
    objective: str | None = Field(default=None, min_length=1, max_length=8000)
    description: str | None = Field(default=None, max_length=20000)
    coordination_mode: str | None = None
    budgets: dict[str, Any] | None = None
    metadata: dict[str, Any] | None = None
    status: str | None = None


class TaskCreateBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1, max_length=200)
    description: str | None = Field(default=None, max_length=20000)
    instructions: str | None = Field(default=None, max_length=20000)
    status: str = "pending"
    priority: int | None = Field(default=None, ge=0, le=1000)
    order: int | None = Field(default=None, ge=0, le=1_000_000)
    metadata: dict[str, Any] | None = None


class TaskUpdateBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str | None = Field(default=None, min_length=1, max_length=200)
    description: str | None = Field(default=None, max_length=20000)
    instructions: str | None = Field(default=None, max_length=20000)
    status: str | None = None
    priority: int | None = Field(default=None, ge=0, le=1000)
    order: int | None = Field(default=None, ge=0, le=1_000_000)
    metadata: dict[str, Any] | None = None


class DeleteBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    purge: bool = False


def dispatch_program_routes(
    method: str,
    parts: list[str],
    body: Any,
    application: Any,
    *,
    include_archived: bool = False,
    purge_query: bool = False,
) -> Any | None:
    """Handle ``…/programs…`` project routes. Returns ``None`` if not a program path."""
    if len(parts) < 3 or parts[0] != "projects" or parts[2] != "programs":
        return None
    name = parts[1]
    store = _store_for(application, name)

                               
    if len(parts) == 3:
        if method == "GET":
            return {
                "project": name,
                "programs": store.list_programs(include_archived=include_archived),
            }
        if method == "POST":
            created = _create_program(store, body)
            return {"project": name, "program": created}
        raise ApiError(405, "method_not_allowed", "this method is not available")

    program_id = parts[3]

                                            
    if len(parts) == 4:
        if method == "GET":
            try:
                program = store.get_program(program_id)
            except ProgramError as exc:
                raise _program_error(exc) from exc
            return {"project": name, "program": program}
        if method == "PATCH":
            updated = _update_program(store, program_id, body)
            return {"project": name, "program": updated}
        if method == "DELETE":
            deleted = _delete_program(store, program_id, body, purge_query=purge_query)
            return {"project": name, "program": deleted}
        raise ApiError(405, "method_not_allowed", "this method is not available")

    if parts[4] != "tasks":
        raise ApiError(404, "unknown_route", "the route was not found")

                                                  
    if len(parts) == 5:
        if method == "GET":
            try:
                tasks = store.list_tasks(program_id, include_archived=include_archived)
            except ProgramError as exc:
                raise _program_error(exc) from exc
            return {"project": name, "program_id": program_id, "tasks": tasks}
        if method == "POST":
            created = _create_task(store, program_id, body)
            return {"project": name, "program_id": program_id, "task": created}
        raise ApiError(405, "method_not_allowed", "this method is not available")

                                                            
    if len(parts) == 6:
        task_id = parts[5]
        if method == "GET":
            try:
                task = store.get_task(program_id, task_id)
            except ProgramError as exc:
                raise _program_error(exc) from exc
            return {"project": name, "program_id": program_id, "task": task}
        if method == "PATCH":
            updated = _update_task(store, program_id, task_id, body)
            return {"project": name, "program_id": program_id, "task": updated}
        if method == "DELETE":
            deleted = _delete_task(store, program_id, task_id, body, purge_query=purge_query)
            return {"project": name, "program_id": program_id, "task": deleted}
        raise ApiError(405, "method_not_allowed", "this method is not available")

    raise ApiError(404, "unknown_route", "the route was not found")


def _store_for(application: Any, name: str) -> ProgramStore:
    if _NAME.fullmatch(name) is None:
        raise ApiError(400, "invalid_request", "the request is invalid", fields=["project"])
                                                                      
    return application.program_store(name)


def _model(kind: type[BaseModel], raw: object) -> Any:
    try:
        return kind.model_validate(raw if raw is not None else {})
    except ValidationError as exc:
        names = []
        for item in exc.errors():
            location = item.get("loc") or ()
            names.append(".".join(str(part) for part in location) or "body")
        raise ApiError(400, "invalid_request", "the request is invalid", fields=sorted(set(names))) from exc


def _create_program(store: ProgramStore, raw: object) -> dict[str, Any]:
    body = _model(ProgramCreateBody, raw)
    try:
        return store.create_program(
            title=body.title,
            objective=body.objective,
            description=body.description,
            coordination_mode=body.coordination_mode,
            budgets=body.budgets,
            metadata=body.metadata,
            status=body.status,
        )
    except ProgramError as exc:
        raise _program_error(exc) from exc


def _update_program(store: ProgramStore, program_id: str, raw: object) -> dict[str, Any]:
    body = _model(ProgramUpdateBody, raw if raw is not None else {})
    patch = body.model_dump(exclude_unset=True)
    if not patch:
        raise ApiError(400, "invalid_request", "the request is invalid", fields=["body"])
    try:
        return store.update_program(program_id, patch)
    except ProgramError as exc:
        raise _program_error(exc) from exc


def _delete_program(
    store: ProgramStore,
    program_id: str,
    raw: object,
    *,
    purge_query: bool,
) -> dict[str, Any]:
    purge = purge_query
    if raw is not None:
        body = _model(DeleteBody, raw)
        purge = purge or body.purge
    try:
        return store.delete_program(program_id, purge=purge)
    except ProgramError as exc:
        raise _program_error(exc) from exc


def _create_task(store: ProgramStore, program_id: str, raw: object) -> dict[str, Any]:
    body = _model(TaskCreateBody, raw)
    try:
        return store.create_task(
            program_id,
            title=body.title,
            description=body.description,
            instructions=body.instructions,
            status=body.status,
            priority=body.priority,
            order=body.order,
            metadata=body.metadata,
        )
    except ProgramError as exc:
        raise _program_error(exc) from exc


def _update_task(store: ProgramStore, program_id: str, task_id: str, raw: object) -> dict[str, Any]:
    body = _model(TaskUpdateBody, raw if raw is not None else {})
    patch = body.model_dump(exclude_unset=True)
    if not patch:
        raise ApiError(400, "invalid_request", "the request is invalid", fields=["body"])
    try:
        return store.update_task(program_id, task_id, patch)
    except ProgramError as exc:
        raise _program_error(exc) from exc


def _delete_task(
    store: ProgramStore,
    program_id: str,
    task_id: str,
    raw: object,
    *,
    purge_query: bool,
) -> dict[str, Any]:
    purge = purge_query
    if raw is not None:
        body = _model(DeleteBody, raw)
        purge = purge or body.purge
    try:
        return store.delete_task(program_id, task_id, purge=purge)
    except ProgramError as exc:
        raise _program_error(exc) from exc


def _program_error(exc: ProgramError) -> ApiError:
    code = exc.code
    if code in {"unknown_program", "unknown_task"}:
        return ApiError(404, code, str(exc), fields=exc.fields or None)
    if code in {"invalid_program_id", "invalid_task_id"}:
        return ApiError(400, code, str(exc), fields=exc.fields or None)
    if code in {
        "invalid_status",
        "invalid_status_transition",
        "invalid_coordination_mode",
        "invalid_request",
        "program_archived",
        "not_archived",
        "corrupt_program",
    }:
        status = 409 if code in {"invalid_status_transition", "program_archived", "not_archived"} else 400
        return ApiError(status, code, str(exc), fields=exc.fields or None)
    return ApiError(400, code, str(exc), fields=exc.fields or None)
