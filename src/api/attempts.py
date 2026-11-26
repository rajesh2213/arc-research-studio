"""HTTP handlers for Task Attempts (F2).

Mounted from ``api.http`` under
``/projects/{name}/programs/{program_id}/tasks/{task_id}/attempts…``.

Uses Agent A's ``AttemptStore`` and Agent B's ``LocalRuntimeAdapter`` against the
same workspace ``RunManager`` as Chat/direct runs. Chat → Run stays independent.
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from api.application import ExecutionChoice, ResearchProblem, RunSubmission
from api.errors import ApiError
from programs.attempts import TERMINAL_ATTEMPT_STATUSES, AttemptStore
from programs.orchestration import prepare_attempt_start
from programs.store import ProgramError
from runtime.adapter import RuntimeAdapterError, StartSpec
from runtime.local_adapter import LocalRuntimeAdapter

                                 
                                                                                          
                                                                                       
#   capacity / isolation_violation → HTTP 409 (never 200 with queued-for-capacity).
# - Do not invent a wait-queue UX; RunManager capacity refuse is fail-closed.
                                                                                   
                                                                     
                                                                         

_NAME = re.compile(r"^[a-z][a-z0-9-]{0,63}\Z")
_ATTEMPT = re.compile(r"^att-[a-z0-9]{8,32}\Z")
_PROG = re.compile(r"^prog-[a-z0-9]{8,32}\Z")
_TASK = re.compile(r"^task-[a-z0-9]{8,32}\Z")

ATTEMPT_ROUTE_CATALOG = (
    "POST /projects/{name}/programs/{program_id}/tasks/{task_id}/attempts",
    "GET /projects/{name}/programs/{program_id}/tasks/{task_id}/attempts",
    "GET /projects/{name}/programs/{program_id}/tasks/{task_id}/attempts/{attempt_id}",
    "POST /projects/{name}/programs/{program_id}/tasks/{task_id}/attempts/{attempt_id}/grants",
    "GET /projects/{name}/programs/{program_id}/tasks/{task_id}/attempts/{attempt_id}/grants",
    "GET /projects/{name}/programs/{program_id}/tasks/{task_id}/attempts/{attempt_id}/grants/{grant_id}",
    "POST /projects/{name}/programs/{program_id}/tasks/{task_id}/attempts/{attempt_id}/grants/{grant_id}/revoke",
    "POST /projects/{name}/programs/{program_id}/tasks/{task_id}/attempts/{attempt_id}/start",
    "POST /projects/{name}/programs/{program_id}/tasks/{task_id}/attempts/{attempt_id}/cancel",
    "POST /projects/{name}/programs/{program_id}/tasks/{task_id}/attempts/{attempt_id}/retry",
    "GET /projects/{name}/programs/{program_id}/tasks/{task_id}/attempts/{attempt_id}/events",
    "GET /projects/{name}/programs/{program_id}/tasks/{task_id}/attempts/{attempt_id}/outputs",
    "GET /projects/{name}/programs/{program_id}/tasks/{task_id}/attempts/{attempt_id}/execution-operations/{operation_id}",
    "POST /projects/{name}/programs/{program_id}/tasks/{task_id}/attempts/{attempt_id}/execution-operations/{operation_id}/reconcile",
    "GET /projects/{name}/programs/{program_id}/tasks/{task_id}/attempts/{attempt_id}/settlements/{settlement_id}",
    "POST /projects/{name}/programs/{program_id}/tasks/{task_id}/attempts/{attempt_id}/settlements/{settlement_id}/reissue",
)


class AttemptCreateBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    execution_kind: str = "research_run"
    start: bool = False
    problem: dict[str, Any] | None = None
    metadata: dict[str, Any] | None = None
    execution: ExecutionChoice | None = None
    grant_id: str | None = Field(default=None, max_length=64)


class AttemptStartBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    grant_id: str = Field(min_length=1, max_length=64)
    problem: dict[str, Any] | None = None
    execution: ExecutionChoice | None = None
    metadata: dict[str, Any] | None = None
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)


class AttemptRetryBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start: bool = False
    grant_id: str | None = Field(default=None, max_length=64)
    problem: dict[str, Any] | None = None
    metadata: dict[str, Any] | None = None
    execution: ExecutionChoice | None = None
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)


class AttemptGrantIssueBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    issuer: str = Field(default="operator.local", min_length=1, max_length=200)
    expires_at: str | None = Field(default=None, max_length=64)
    rationale: str | None = Field(default=None, max_length=4000)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)


class AttemptGrantRevokeBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    actor: str = Field(default="operator.local", min_length=1, max_length=200)
    rationale: str | None = Field(default=None, max_length=4000)


class AttemptReconcileBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    runtime_evidence: dict[str, Any] | None = None
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)


class AttemptReissueBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    idempotency_key: str = Field(min_length=1, max_length=128)
    rationale: str | None = Field(default=None, max_length=4000)
    restore_attempt_queued: bool = True


def dispatch_attempt_routes(
    method: str,
    parts: list[str],
    body: Any,
    application: Any,
    *,
    cursor: str | None = None,
) -> Any:
    """Handle ``…/tasks/{task_id}/attempts…``. Raises ApiError on unknown subpath."""
                                                                                                 
    if (
        len(parts) < 7
        or parts[0] != "projects"
        or parts[2] != "programs"
        or parts[4] != "tasks"
        or parts[6] != "attempts"
    ):
        raise ApiError(404, "unknown_route", "the route was not found")

    name = parts[1]
    program_id = parts[3]
    task_id = parts[5]
    _validate_ids(name, program_id, task_id)

    store = _attempt_store(application, name)
                                                                              
                                              
    from programs.seats import SeatStore

    store.bind_seats(SeatStore(store.programs, workspace=name))
    adapter = _adapter(application, name, store)

                
    if len(parts) == 7:
        if method == "GET":
            attempts = store.list_attempts(program_id, task_id)
            reconciled = [
                _reconcile_if_bound(adapter, item) for item in attempts
            ]
            return {
                "project": name,
                "program_id": program_id,
                "task_id": task_id,
                "attempts": reconciled,
            }
        if method == "POST":
            created = _create_and_maybe_start(
                application, name, store, adapter, program_id, task_id, body
            )
            return {
                "project": name,
                "program_id": program_id,
                "task_id": task_id,
                "attempt": created,
            }
        raise ApiError(405, "method_not_allowed", "this method is not available")

    attempt_id = parts[7]
    if _ATTEMPT.fullmatch(attempt_id) is None:
        raise ApiError(400, "invalid_attempt_id", "attempt id is invalid", fields=["attempt_id"])

                             
    if len(parts) == 8:
        if method == "GET":
            attempt = _get_reconciled(store, adapter, program_id, task_id, attempt_id)
            return {
                "project": name,
                "program_id": program_id,
                "task_id": task_id,
                "attempt": attempt,
            }
        raise ApiError(405, "method_not_allowed", "this method is not available")

    action = parts[8]

                                                                   
    if action == "grants":
        return _dispatch_grant_routes(
            method,
            parts,
            body,
            application,
            name,
            store,
            program_id,
            task_id,
            attempt_id,
        )

                          
    if action in {"execution-operations", "settlements"}:
        return _dispatch_recovery_routes(
            method,
            parts,
            body,
            application,
            name,
            store,
            program_id,
            task_id,
            attempt_id,
            action,
        )

    if len(parts) != 9:
        raise ApiError(404, "unknown_route", "the route was not found")

    if action == "start" and method == "POST":
        attempt = _start_attempt(
            application, name, store, adapter, program_id, task_id, attempt_id, body
        )
        return {
            "project": name,
            "program_id": program_id,
            "task_id": task_id,
            "attempt": attempt,
        }
    if action == "cancel" and method == "POST":
        attempt = _cancel_attempt(store, adapter, program_id, task_id, attempt_id)
        return {
            "project": name,
            "program_id": program_id,
            "task_id": task_id,
            "attempt": attempt,
        }
    if action == "retry" and method == "POST":
        attempt = _retry_attempt(
            application, name, store, adapter, program_id, task_id, attempt_id, body
        )
        return {
            "project": name,
            "program_id": program_id,
            "task_id": task_id,
            "attempt": attempt,
        }
    if action == "events" and method == "GET":
        return _events(store, adapter, program_id, task_id, attempt_id, cursor=cursor)
    if action == "outputs" and method == "GET":
        return _outputs(store, adapter, program_id, task_id, attempt_id)

    raise ApiError(404, "unknown_route", "the route was not found")


                                                                                


def _create_and_maybe_start(
    application: Any,
    name: str,
    store: AttemptStore,
    adapter: LocalRuntimeAdapter,
    program_id: str,
    task_id: str,
    raw: object,
) -> dict[str, Any]:
    body = _model(AttemptCreateBody, raw if raw is not None else {})
    if body.start:
                                                                              
                                                                                  
        raise ApiError(
            403,
            "execution_grant_required",
            "E2: create+start is disabled; create Attempt, issue grant, then start",
            fields=["start"],
        )
    try:
        attempt = store.create_attempt(
            program_id,
            task_id,
            execution_kind=body.execution_kind,
            metadata=body.metadata,
        )
    except ProgramError as exc:
        raise _program_error(exc) from exc
    return attempt


def _start_attempt(
    application: Any,
    name: str,
    store: AttemptStore,
    adapter: LocalRuntimeAdapter,
    program_id: str,
    task_id: str,
    attempt_id: str,
    raw: object,
) -> dict[str, Any]:
    body = _model(AttemptStartBody, raw if raw is not None else {})
    key = body.idempotency_key or f"start:{attempt_id}:{body.grant_id}"
    return _start_existing(
        application,
        name,
        store,
        adapter,
        program_id,
        task_id,
        attempt_id,
        grant_id=body.grant_id,
        problem=body.problem,
        execution=body.execution,
        metadata=body.metadata,
        idempotency_key=key,
    )


def _start_existing(
    application: Any,
    name: str,
    store: AttemptStore,
    adapter: LocalRuntimeAdapter,
    program_id: str,
    task_id: str,
    attempt_id: str,
    *,
    grant_id: str | None,
    problem: dict[str, Any] | None,
    execution: ExecutionChoice | None,
    metadata: dict[str, Any] | None = None,
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    if not grant_id:
        raise ApiError(
            403,
            "execution_grant_required",
            "E2: Attempt start requires a valid Attempt-scoped ExecutionGrant",
            fields=["grant_id"],
        )
    try:
        attempt = store.get_attempt(attempt_id, program_id=program_id, task_id=task_id)
    except ProgramError as exc:
        raise _program_error(exc) from exc

    if attempt.get("status") != "queued":
        raise ApiError(
            409,
            "invalid_status_transition",
            "only queued attempts can be started",
            fields=["status"],
        )
    if attempt.get("execution_kind") != "research_run":
        raise ApiError(
            501,
            "unsupported_execution_kind",
            "lab_session attempts are not supported in F2",
            fields=["execution_kind"],
        )

    stack = _execution_stack(application, name, store)
    execution_svc = stack["execution"]
    recovery = stack["recovery"]
    try:
        auth = execution_svc.authorize_start(
            program_id,
            task_id,
            attempt_id,
            grant_id=grant_id,
            idempotency_key=idempotency_key or f"start:{attempt_id}:{grant_id}",
            actor="operator.local",
        )
    except ProgramError as exc:
        raise _program_error(exc) from exc
    if not auth.get("allowed"):
        raise ApiError(
            403,
            "execution_not_authorized",
            "Attempt start was not authorized",
            fields=["grant_id"],
        )
    operation = auth["operation"]
    operation_id = str(operation["operation_id"])

    task = _load_task(store, program_id, task_id)
    problem_body = _build_problem(task, problem)

    if metadata:
        try:
            store.transition(
                attempt_id,
                "queued",
                program_id=program_id,
                task_id=task_id,
                metadata_patch=metadata,
            )
        except ProgramError as exc:
            raise _program_error(exc) from exc

    try:
        recovery.mark_submitting(program_id, operation_id)
    except ProgramError:
        pass

    try:
        attempt = prepare_attempt_start(
            store,
            program_id,
            task_id,
            attempt_id,
            problem=problem_body,
            problem_source=(
                "operator_problem_override"
                if problem is not None
                else "task_instructions"
            ),
            manager=adapter.manager,
        )
    except ProgramError as exc:
        try:
            recovery.settle_failed_before_runtime(
                program_id,
                operation_id,
                reason=f"prepare_failed:{exc.code}",
                restore_attempt_queued=True,
            )
        except ProgramError:
            pass
        raise _program_error(exc) from exc

    run_id = adapter.allocate_run_id()

    try:
        handle = adapter.place(attempt)
    except RuntimeAdapterError as exc:
        try:
            recovery.settle_failed_before_runtime(
                program_id,
                operation_id,
                reason=f"place_failed:{exc.code}",
                restore_attempt_queued=True,
            )
        except ProgramError:
            pass
        raise _adapter_error(exc) from exc

    journal, explicit = _authorization(application, name, problem_body, execution, run_id)
    spec = StartSpec(
        execution_kind="research_run",
        problem=problem_body,
        run_id=run_id,
        execution=execution.model_dump(mode="json") if execution is not None else None,
        authorization_journal=journal,
        explicit_authorization=explicit,
    )

    try:
        recovery.mark_submitted(program_id, operation_id, run_id=run_id)
    except ProgramError:
        pass

    try:
        adapter.start(handle, spec)
    except RuntimeAdapterError as exc:
                                                                                              
        try:
            if getattr(exc, "code", None) in {"capacity", "placement_required", "shutting_down"}:
                recovery.settle_failed_before_runtime(
                    program_id,
                    operation_id,
                    reason=f"start_rejected:{exc.code}",
                    restore_attempt_queued=True,
                )
            else:
                recovery.reconcile_operation(
                    program_id,
                    operation_id,
                    runtime_evidence={"adapter_error": str(exc), "code": exc.code},
                    actor="operator.local",
                    idempotency_key=f"start-fail:{operation_id}",
                )
        except ProgramError:
            pass
        raise _adapter_error(exc) from exc

    try:
        execution_svc.mark_started(program_id, operation_id, run_id=run_id)
    except ProgramError:
        pass

    _record_workspace_route_provenance(application, name, store, program_id, task_id, attempt_id)
    stack["architect"].bind_attempts_bidirectional(store)

    _maybe_mark_task_in_progress(store, program_id, task_id)
    return _get_reconciled(store, adapter, program_id, task_id, attempt_id)


def _record_workspace_route_provenance(
    application: Any,
    name: str,
    store: AttemptStore,
    program_id: str,
    task_id: str,
    attempt_id: str,
) -> None:
    """Capture truthful workspace-default route identity used for this start."""
    try:
                                                                                   
        workspace = application._workspace(name)
        config = workspace.config
        route = config.routing.get("researcher") or config.routing.get("default")
        if route is None:
            raise RuntimeError("no_route")
        route_source = "researcher" if "researcher" in config.routing else "default"
        provider_name = str(getattr(route, "provider", "") or "")
        model_name = str(getattr(route, "model", "") or "")
        provider_cfg = config.providers.get(provider_name)
        kind = getattr(provider_cfg, "kind", None) if provider_cfg is not None else None
        locality = getattr(provider_cfg, "locality", None) if provider_cfg is not None else None
        store.record_provider_provenance(
            attempt_id,
            program_id=program_id,
            task_id=task_id,
            provider=provider_name or None,
            model=model_name or None,
            provider_kind=str(kind) if kind else None,
            locality=str(locality) if locality else None,
            source=f"workspace_default_route:{route_source}",
        )
    except Exception:  # noqa: BLE001 — provenance must not block start
        try:
            store.record_provider_provenance(
                attempt_id,
                program_id=program_id,
                task_id=task_id,
                provider=None,
                model=None,
                provider_kind=None,
                locality=None,
                source="unavailable",
            )
        except Exception:  # noqa: BLE001
            pass


def _execution_stack(application: Any, name: str, store: AttemptStore) -> dict[str, Any]:
    from programs.architect import ArchitectStore
    from programs.attempt_execution import AttemptExecutionService
    from programs.attempt_execution_recovery import AttemptExecutionRecoveryService
    from programs.attempt_grants import AttemptGrantStore
    from programs.seats import SeatStore

    seats = SeatStore(store.programs, workspace=name)
    architect = ArchitectStore(
        store.programs, workspace=name, seats=seats, attempts=store
    )
    grants = AttemptGrantStore(
        store.programs, attempts=store, architect=architect
    )
    execution = AttemptExecutionService(
        store.programs, attempts=store, grants=grants
    )
    recovery = AttemptExecutionRecoveryService(
        store.programs, attempts=store, grants=grants, execution=execution
    )
    return {
        "seats": seats,
        "architect": architect,
        "grants": grants,
        "execution": execution,
        "recovery": recovery,
    }


def _dispatch_recovery_routes(
    method: str,
    parts: list[str],
    body: Any,
    application: Any,
    name: str,
    store: AttemptStore,
    program_id: str,
    task_id: str,
    attempt_id: str,
    action: str,
) -> Any:
    stack = _execution_stack(application, name, store)
    recovery = stack["recovery"]
    execution = stack["execution"]
    try:
        store.get_attempt(attempt_id, program_id=program_id, task_id=task_id)
    except ProgramError as exc:
        raise _program_error(exc) from exc

                                                       
    if action == "execution-operations":
        if len(parts) < 10:
            raise ApiError(404, "unknown_route", "the route was not found")
        operation_id = parts[9]
        if len(parts) == 10 and method == "GET":
            try:
                op = execution.get_operation(program_id, operation_id)
            except ProgramError as exc:
                raise _program_error(exc) from exc
            if op.get("attempt_id") != attempt_id:
                raise ApiError(
                    404,
                    "unknown_start_operation",
                    "start operation was not found",
                    fields=["operation_id"],
                )
            settlement = recovery.get_settlement_for_operation(program_id, operation_id)
            classified = recovery.classify_operation(program_id, operation_id)
            return {
                "project": name,
                "program_id": program_id,
                "attempt_id": attempt_id,
                "operation": op,
                "classification": classified,
                "settlement": settlement,
            }
        if len(parts) == 11 and parts[10] == "reconcile" and method == "POST":
            payload = _model(AttemptReconcileBody, body if body is not None else {})
            try:
                op = execution.get_operation(program_id, operation_id)
                if op.get("attempt_id") != attempt_id:
                    raise ProgramError(
                        "unknown_start_operation",
                        "start operation was not found",
                        fields=["operation_id"],
                    )
                return recovery.reconcile_operation(
                    program_id,
                    operation_id,
                    runtime_evidence=payload.runtime_evidence,
                    actor="operator.local",
                    idempotency_key=payload.idempotency_key
                    or f"reconcile:{operation_id}",
                )
            except ProgramError as exc:
                raise _program_error(exc) from exc
        raise ApiError(405, "method_not_allowed", "this method is not available")

                                             
    if action == "settlements":
        if len(parts) < 10:
            raise ApiError(404, "unknown_route", "the route was not found")
        settlement_id = parts[9]
        if len(parts) == 10 and method == "GET":
            try:
                settlement = recovery.get_settlement(program_id, settlement_id)
            except ProgramError as exc:
                raise _program_error(exc) from exc
            if settlement.get("attempt_id") != attempt_id:
                raise ApiError(
                    404,
                    "unknown_grant_settlement",
                    "grant settlement was not found",
                    fields=["settlement_id"],
                )
            return settlement
        if len(parts) == 11 and parts[10] == "reissue" and method == "POST":
            payload = _model(AttemptReissueBody, body if body is not None else {})
            try:
                settlement = recovery.get_settlement(program_id, settlement_id)
                if settlement.get("attempt_id") != attempt_id:
                    raise ProgramError(
                        "unknown_grant_settlement",
                        "grant settlement was not found",
                        fields=["settlement_id"],
                    )
                return recovery.reissue_grant(
                    program_id,
                    settlement_id=settlement_id,
                    idempotency_key=payload.idempotency_key,
                    rationale=payload.rationale,
                    actor="operator.local",
                )
            except ProgramError as exc:
                raise _program_error(exc) from exc
        raise ApiError(405, "method_not_allowed", "this method is not available")

    raise ApiError(404, "unknown_route", "the route was not found")


def _dispatch_grant_routes(
    method: str,
    parts: list[str],
    body: Any,
    application: Any,
    name: str,
    store: AttemptStore,
    program_id: str,
    task_id: str,
    attempt_id: str,
) -> Any:
    from programs.architect import ArchitectStore
    from programs.attempt_grants import AttemptGrantStore
    from programs.seats import SeatStore

    seats = SeatStore(store.programs, workspace=name)
    architect = ArchitectStore(
        store.programs, workspace=name, seats=seats, attempts=store
    )
    grants = AttemptGrantStore(
        store.programs, attempts=store, architect=architect
    )
                                            
    try:
        store.get_attempt(attempt_id, program_id=program_id, task_id=task_id)
    except ProgramError as exc:
        raise _program_error(exc) from exc

    if len(parts) == 9:
        if method == "GET":
            try:
                return grants.list_for_attempt(program_id, attempt_id)
            except ProgramError as exc:
                raise _program_error(exc) from exc
        if method == "POST":
            payload = _model(AttemptGrantIssueBody, body if body is not None else {})
            try:
                                                                               
                                                                
                return grants.issue(
                    program_id,
                    attempt_id,
                    issuer="operator.local",
                    expires_at=payload.expires_at,
                    rationale=payload.rationale,
                    idempotency_key=payload.idempotency_key,
                )
            except ProgramError as exc:
                raise _program_error(exc) from exc
        raise ApiError(405, "method_not_allowed", "this method is not available")

    if len(parts) == 10:
        grant_id = parts[9]
        if method == "GET":
            try:
                grant = grants.get_grant(program_id, grant_id)
            except ProgramError as exc:
                raise _program_error(exc) from exc
            if grant.get("attempt_id") != attempt_id:
                raise ApiError(
                    404,
                    "unknown_execution_grant",
                    "execution grant was not found",
                    fields=["grant_id"],
                )
            return grant
        raise ApiError(405, "method_not_allowed", "this method is not available")

    if len(parts) == 11 and parts[10] == "revoke" and method == "POST":
        grant_id = parts[9]
        payload = _model(AttemptGrantRevokeBody, body if body is not None else {})
        try:
            grant = grants.get_grant(program_id, grant_id)
            if grant.get("attempt_id") != attempt_id:
                raise ProgramError(
                    "unknown_execution_grant",
                    "execution grant was not found",
                    fields=["grant_id"],
                )
            return grants.revoke(
                program_id,
                grant_id,
                actor="operator.local",
                rationale=payload.rationale,
            )
        except ProgramError as exc:
            raise _program_error(exc) from exc

    raise ApiError(404, "unknown_route", "the route was not found")


def _cancel_attempt(
    store: AttemptStore,
    adapter: LocalRuntimeAdapter,
    program_id: str,
    task_id: str,
    attempt_id: str,
) -> dict[str, Any]:
    try:
        attempt = store.get_attempt(attempt_id, program_id=program_id, task_id=task_id)
    except ProgramError as exc:
        raise _program_error(exc) from exc

    status = str(attempt.get("status") or "")
    if status in TERMINAL_ATTEMPT_STATUSES:
        return attempt

    run_id = attempt.get("run_id")
    if not isinstance(run_id, str) or not run_id:
                                                               
        if status == "queued":
            try:
                return store.transition(
                    attempt_id,
                    "cancelled",
                    program_id=program_id,
                    task_id=task_id,
                    error={
                        "code": "cancelled",
                        "message": "attempt was cancelled before start",
                    },
                )
            except ProgramError as exc:
                raise _program_error(exc) from exc
        raise ApiError(
            409,
            "invalid_status_transition",
            "attempt has no linked run to cancel",
            fields=["run_id"],
        )

    try:
        adapter.register_existing(
            execution_id=run_id,
            attempt_id=attempt_id,
            program_id=program_id,
            task_id=task_id,
            run_id=run_id,
        )
        adapter.signal(run_id, "cancel")
    except RuntimeAdapterError as exc:
        raise _adapter_error(exc) from exc

    return _get_reconciled(store, adapter, program_id, task_id, attempt_id)


def _retry_attempt(
    application: Any,
    name: str,
    store: AttemptStore,
    adapter: LocalRuntimeAdapter,
    program_id: str,
    task_id: str,
    prior_attempt_id: str,
    raw: object,
) -> dict[str, Any]:
    body = _model(AttemptRetryBody, raw if raw is not None else {})
    try:
        prior = store.get_attempt(
            prior_attempt_id, program_id=program_id, task_id=task_id
        )
    except ProgramError as exc:
        raise _program_error(exc) from exc
                                                                           
    prior = _reconcile_if_bound(adapter, prior)
    if prior.get("status") not in TERMINAL_ATTEMPT_STATUSES:
        raise ApiError(
            409,
            "retry_not_terminal",
            "only terminal attempts can be retried",
            fields=["attempt_id"],
        )
    try:
        created = store.retry(
            program_id,
            task_id,
            prior_attempt_id,
            metadata=body.metadata,
        )
    except ProgramError as exc:
        raise _program_error(exc) from exc
    if not body.start:
        return created
    if not body.grant_id:
        raise ApiError(
            403,
            "execution_grant_required",
            "E2: retry+start requires grant_id for the new Attempt",
            fields=["grant_id"],
        )
    return _start_existing(
        application,
        name,
        store,
        adapter,
        program_id,
        task_id,
        created["attempt_id"],
        grant_id=body.grant_id,
        problem=body.problem,
        execution=body.execution,
        idempotency_key=body.idempotency_key
        or f"retry-start:{created['attempt_id']}:{body.grant_id}",
    )


def _events(
    store: AttemptStore,
    adapter: LocalRuntimeAdapter,
    program_id: str,
    task_id: str,
    attempt_id: str,
    *,
    cursor: str | None,
) -> dict[str, Any]:
    attempt = _get_reconciled(store, adapter, program_id, task_id, attempt_id)
    run_id = attempt.get("run_id")
    if not isinstance(run_id, str) or not run_id:
        return {
            "project": store.workspace,
            "program_id": program_id,
            "task_id": task_id,
            "attempt_id": attempt_id,
            "run_id": None,
            "events": [],
            "next_cursor": None,
            "exhausted": True,
        }
    try:
        adapter.register_existing(
            execution_id=run_id,
            attempt_id=attempt_id,
            program_id=program_id,
            task_id=task_id,
            run_id=run_id,
        )
        batch = adapter.fetch_events(run_id, cursor)
    except RuntimeAdapterError as exc:
        raise _adapter_error(exc) from exc
    return {
        "project": store.workspace,
        "program_id": program_id,
        "task_id": task_id,
        "attempt_id": attempt_id,
        "run_id": run_id,
        "events": batch.events,
        "next_cursor": batch.next_cursor,
        "exhausted": batch.exhausted,
    }


def _outputs(
    store: AttemptStore,
    adapter: LocalRuntimeAdapter,
    program_id: str,
    task_id: str,
    attempt_id: str,
) -> dict[str, Any]:
    attempt = _get_reconciled(store, adapter, program_id, task_id, attempt_id)
    run_id = attempt.get("run_id")
    refs: list[dict[str, Any]] = list(attempt.get("output_refs") or [])
    if isinstance(run_id, str) and run_id:
        try:
            adapter.register_existing(
                execution_id=run_id,
                attempt_id=attempt_id,
                program_id=program_id,
                task_id=task_id,
                run_id=run_id,
            )
            refs = [ref.as_dict() for ref in adapter.fetch_outputs(run_id)]
            attempt = store.get_attempt(
                attempt_id, program_id=program_id, task_id=task_id
            )
        except RuntimeAdapterError as exc:
            raise _adapter_error(exc) from exc
    return {
        "project": store.workspace,
        "program_id": program_id,
        "task_id": task_id,
        "attempt_id": attempt_id,
        "run_id": run_id,
        "attempt": attempt,
        "output_refs": refs,
    }


                                                                                


def _attempt_store(application: Any, name: str) -> AttemptStore:
    if _NAME.fullmatch(name) is None:
        raise ApiError(400, "invalid_request", "the request is invalid", fields=["project"])
                                                           
    return AttemptStore(application.program_store(name), workspace=name)


def _adapter(application: Any, name: str, store: AttemptStore) -> LocalRuntimeAdapter:
    """Return the workspace-scoped adapter (cached) so start bindings survive.

    Caching is required for RunManager terminal callbacks and demo/API poll
    reconcile to share the same in-memory execution bindings.
    """
    cache = getattr(application, "_runtime_adapters", None)
    if cache is None:
        application._runtime_adapters = {}
        cache = application._runtime_adapters
    existing = cache.get(name)
    if existing is not None:
        existing.attempts = store
        return existing
    manager = application._manager(name)
    adapter = LocalRuntimeAdapter(manager, workspace=name, attempt_store=store)
    cache[name] = adapter
    return adapter


def finalize_terminal_for_workspace(
    application: Any, name: str, run_id: str
) -> dict[str, Any]:
    """Canonical terminal finalize for one run in a workspace (idempotent)."""
    from api.errors import ApiError
    from programs.attempt_terminal import finalize_run_terminal

    # Shutdown may race terminal callbacks; the run is already persisted terminal.
    if hasattr(application, "_accepting") and not application._accepting:
        return {"run_id": run_id, "skipped": "shutting_down"}
    try:
        store = _attempt_store(application, name)
        adapter = _adapter(application, name, store)
        stack = _execution_stack(application, name, store)
        store.bind_architect(stack["architect"])
        return finalize_run_terminal(
            adapter=adapter,
            attempts=store,
            run_id=run_id,
            execution=stack["execution"],
            recovery=stack["recovery"],
            actor="runtime.terminal",
        )
    except ApiError as exc:
        if getattr(exc, "code", None) == "shutting_down":
            return {"run_id": run_id, "skipped": "shutting_down"}
        raise


def _validate_ids(name: str, program_id: str, task_id: str) -> None:
    if _NAME.fullmatch(name) is None:
        raise ApiError(400, "invalid_request", "the request is invalid", fields=["project"])
    if _PROG.fullmatch(program_id) is None:
        raise ApiError(400, "invalid_program_id", "program id is invalid", fields=["program_id"])
    if _TASK.fullmatch(task_id) is None:
        raise ApiError(400, "invalid_task_id", "task id is invalid", fields=["task_id"])


def _load_task(store: AttemptStore, program_id: str, task_id: str) -> dict[str, Any]:
    try:
        return store.programs.get_task(program_id, task_id)
    except ProgramError as exc:
        raise _program_error(exc) from exc


def _build_problem(task: dict[str, Any], override: dict[str, Any] | None) -> dict[str, Any]:
    if override is not None:
        try:
            return ResearchProblem.model_validate(override).model_dump(mode="json")
        except ValidationError as exc:
            names = []
            for item in exc.errors():
                location = item.get("loc") or ()
                names.append(".".join(str(part) for part in location) or "problem")
            raise ApiError(
                400,
                "invalid_request",
                "the request is invalid",
                fields=sorted(set(names)),
            ) from exc

    title = str(task.get("title") or "").strip()
    description = str(task.get("description") or "").strip()
    instructions = str(task.get("instructions") or "").strip()
    question = instructions or description or title
    if not question:
        raise ApiError(
            400,
            "invalid_request",
            "task has no title/description/instructions to form a problem",
            fields=["problem"],
        )
    payload: dict[str, Any] = {"question": question}
    if title and question != title:
        payload["objective"] = title
    if description and description != question:
        payload["scope"] = description
    try:
        return ResearchProblem.model_validate(payload).model_dump(mode="json")
    except ValidationError as exc:
        raise ApiError(400, "invalid_request", "the request is invalid", fields=["problem"]) from exc


def _authorization(
    application: Any,
    name: str,
    problem: dict[str, Any],
    execution: ExecutionChoice | None,
    run_id: str,
) -> tuple[Any, Any]:
    """Reuse LocalApplication.start_run grant path — never invent grants."""
    submission = RunSubmission(
        problem=ResearchProblem.model_validate(problem),
        run_id=run_id,
        execution=execution,
    )
    return application._execution(name, submission, run_id)


def _maybe_mark_task_in_progress(store: AttemptStore, program_id: str, task_id: str) -> None:
    """F2 may set Task in_progress while an Attempt is active (default; no auto-complete)."""
    try:
        task = store.programs.get_task(program_id, task_id)
        status = str(task.get("status") or "")
        if status in {"pending", "ready"}:
            store.programs.update_task(program_id, task_id, {"status": "in_progress"})
    except ProgramError:
        pass


def _get_reconciled(
    store: AttemptStore,
    adapter: LocalRuntimeAdapter,
    program_id: str,
    task_id: str,
    attempt_id: str,
) -> dict[str, Any]:
    try:
        attempt = store.get_attempt(attempt_id, program_id=program_id, task_id=task_id)
    except ProgramError as exc:
        raise _program_error(exc) from exc
    return _reconcile_if_bound(adapter, attempt)


def _reconcile_if_bound(
    adapter: LocalRuntimeAdapter, attempt: dict[str, Any]
) -> dict[str, Any]:
    run_id = attempt.get("run_id")
    if not isinstance(run_id, str) or not run_id:
        return attempt
    if attempt.get("status") in TERMINAL_ATTEMPT_STATUSES:
        return attempt
    try:
        adapter.register_existing(
            execution_id=run_id,
            attempt_id=str(attempt["attempt_id"]),
            program_id=str(attempt["program_id"]),
            task_id=str(attempt["task_id"]),
            run_id=run_id,
        )
        reconciled = adapter.reconcile_attempt(run_id)
        return reconciled if reconciled is not None else attempt
    except RuntimeAdapterError:
        return attempt
    except ProgramError:
        return attempt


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


def _program_error(exc: ProgramError) -> ApiError:
    code = exc.code
    if code in {
        "unknown_program",
        "unknown_task",
        "unknown_attempt",
    }:
        return ApiError(404, code, str(exc), fields=exc.fields or None)
    if code == "unsupported_execution_kind":
        return ApiError(501, code, str(exc), fields=exc.fields or None)
    if code in {
        "active_attempt_exists",
        "attempt_cap_exceeded",
        "seat_active_attempt_exists",
        "program_concurrency_exceeded",
        "seat_cap_exceeded",
        "capacity",
        "isolation_violation",
        "grant_already_consumed",
        "grant_exhausted",
        "grant_revoked",
        "grant_expired",
        "grant_scope_mismatch",
        "invalid_grant_status",
        "invalid_attempt_status",
        "plan_not_armed",
        "idempotency_conflict",
        "prepare_in_progress",
        "start_operation_terminal",
        "reissue_not_eligible",
        "reissue_already_completed",
        "reissue_blocked_active_or_unknown",
        "reissue_race_lost",
    }:
        return ApiError(409, code, str(exc), fields=exc.fields or None)
    if code in {
        "unknown_execution_grant",
        "unknown_start_operation",
        "unknown_grant_settlement",
    }:
        return ApiError(404, code, str(exc), fields=exc.fields or None)
    if code in {
        "execution_grant_required",
        "unsupported_execution_type",
    }:
        return ApiError(403, code, str(exc), fields=exc.fields or None)
    if code in {
        "invalid_status_transition",
        "retry_not_terminal",
        "attempt_terminal",
        "run_already_bound",
        "retry_mismatch",
        "program_archived",
    }:
        return ApiError(409, code, str(exc), fields=exc.fields or None)
    if code in {
        "invalid_attempt_id",
        "invalid_program_id",
        "invalid_task_id",
        "invalid_run_id",
        "invalid_seat_id",
        "invalid_execution_kind",
        "invalid_placement",
        "invalid_runtime_execution_id",
    }:
        return ApiError(400, code, str(exc), fields=exc.fields or None)
    return ApiError(400, code, str(exc), fields=exc.fields or None)


def _adapter_error(exc: RuntimeAdapterError) -> ApiError:
    code = exc.code
    if code in {"unknown_execution", "unknown_attempt"}:
        return ApiError(404, code, str(exc), fields=exc.fields or None)
    if code == "unsupported_execution_kind":
        return ApiError(501, code, str(exc), fields=exc.fields or None)
    if code in {
        "capacity",
        "already_running",
        "shutting_down",
        "not_recoverable",
        "not_pausable",
        "placement_required",
        "workspace_mismatch",
        "isolation_violation",
    }:
        status = 503 if code == "shutting_down" else 409
        return ApiError(status, code, str(exc), fields=exc.fields or None)
    if code in {"unsupported_heartbeat", "unsupported_signal"}:
        return ApiError(501, code, str(exc), fields=exc.fields or None)
    return ApiError(400, code, str(exc), fields=exc.fields or None)

