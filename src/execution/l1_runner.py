"""Authorized L1 ``in_process_registered`` experiment runner . Product defaults remain blocked. This runner executes only when:
- ``execution_class`` is ``in_process_registered`` (or alias ``l1``),
- ``experiment_budget > 0`` and ``execution_authorized`` are true on the request,
- the L1 gate (flags + recorded D57-02) is open when checked,
- a live authorization journal / explicit decision is supplied for computation. Non-L1 classes (generated_code, container, secure_execution, supervised_worker,
L2–L4) are refused here regardless of budget flags."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from contracts.experiment_runner import ExperimentExecutionRequest, ExperimentExecutionResult
from execution.gate import L1GateResult, deny_non_l1_class, evaluate_l1_gate
from science.independent_validation import canonical_fingerprint
from science.registry import COMPUTATION_OPERATIONS, ComputationUnauthorized, run_registered_computation

L1_EXECUTION_RECORD_KIND = "l1_execution_record"
L1_EXECUTION_RECORD_VERSION = 1
DEFAULT_TIMEOUT_SECONDS = 30.0


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _dump(result: Any) -> dict[str, Any]:
    if result is None:
        return {}
    dump = getattr(result, "model_dump", None)
    if callable(dump):
        return dump(mode="json")
    if isinstance(result, dict):
        return dict(result)
    return {"repr": repr(result)}


def build_execution_record(
    *,
    request: ExperimentExecutionRequest,
    status: str,
    executed: bool,
    operation: str | None,
    computation: dict[str, Any] | None,
    authorization_reason: str | None,
    gate: L1GateResult | None,
    blockers: list[dict[str, Any]],
    budget_consumed: int,
    started_at: str,
    finished_at: str,
    cancelled: bool = False,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "kind": L1_EXECUTION_RECORD_KIND,
        "schema_version": L1_EXECUTION_RECORD_VERSION,
        "execution_level": "L1",
        "execution_class": "in_process_registered",
        "status": status,
        "executed": executed,
        "cancelled": cancelled,
        "run_id": request.run_id,
        "operation": operation,
        "experiment_budget": request.experiment_budget,
        "budget_consumed": budget_consumed,
        "execution_authorized": request.execution_authorized,
        "authorization_reason": authorization_reason,
        "gate": None if gate is None else gate.record(),
        "blockers": blockers,
        "started_at": started_at,
        "finished_at": finished_at,
        "specification_fingerprint": canonical_fingerprint(request.specification),
        "computation_result_id": None if not computation else computation.get("result_id"),
        "computation_status": None if not computation else computation.get("status"),
        "provenance": {
            "runner": "execution.l1_runner.AuthorizedL1ExperimentRunner",
            "policy": "D57-02",
            "resource_limits": {
                "timeout_seconds": DEFAULT_TIMEOUT_SECONDS,
                "execution_class": "in_process_registered",
                "generated_code": False,
                "container": False,
                "secure_execution": False,
                "supervised_worker": False,
            },
        },
    }
    body["execution_record_fingerprint"] = canonical_fingerprint(
        {key: value for key, value in body.items() if key != "execution_record_fingerprint"}
    )
    return body


@dataclass
class AuthorizedL1ExperimentRunner:
    """L1-only ExperimentRunner. Fail-closed unless gate + auth + budget allow."""

    authorizer: Any = None
    journal: Any = None
    explicit: Any = None
    question: Any = None
    gate: L1GateResult | None = None
    cancel: threading.Event | None = None
    require_gate: bool = True
    _budget_remaining: int | None = field(default=None, init=False, repr=False)

    def execute(self, request: ExperimentExecutionRequest) -> ExperimentExecutionResult:
        started = _now()
        blockers: list[dict[str, Any]] = []

        class_denial = deny_non_l1_class(request.execution_class)
        if class_denial is not None:
            blockers.append(class_denial)
            return self._blocked(request, started, blockers, message=class_denial["message"])

        if (request.execution_level or "L1").upper() not in {"L1", ""}:
            blockers.append(
                {
                    "code": "execution_level_denied",
                    "message": f"execution_level={request.execution_level!r} is not L1",
                }
            )
            return self._blocked(request, started, blockers, message="Only L1 is authorized in prior gated work.")

        if request.experiment_budget <= 0:
            blockers.append(
                {
                    "code": "blocked_budget",
                    "detail": {"budget": request.experiment_budget},
                    "policy": "D54-03",
                }
            )
        if not request.execution_authorized:
            blockers.append(
                {
                    "code": "blocked_authorization",
                    "detail": "execution_authorized=false",
                    "policy": "Policy A / execution authorization",
                }
            )

        gate = self.gate
        if self.require_gate:
            if gate is None:
                gate = evaluate_l1_gate(None, None)
            if not gate.allowed:
                blockers.extend(gate.blockers)
                return self._blocked(
                    request,
                    started,
                    blockers,
                    message="L1 gate is closed (flags and/or D57-02).",
                    gate=gate,
                )

        if blockers:
            return self._blocked(request, started, blockers, message="L1 preconditions failed.", gate=gate)

        if self.cancel is not None and self.cancel.is_set():
            record = build_execution_record(
                request=request,
                status="cancelled",
                executed=False,
                operation=None,
                computation=None,
                authorization_reason="cancelled",
                gate=gate,
                blockers=[{"code": "cancelled", "message": "cancelled before dispatch"}],
                budget_consumed=0,
                started_at=started,
                finished_at=_now(),
                cancelled=True,
            )
            return ExperimentExecutionResult(
                status="cancelled",
                executed=False,
                blocked=True,
                blockers=[{"code": "cancelled", "message": "cancelled before dispatch"}],
                execution_record=record,
                message="L1 experiment cancelled before dispatch.",
            )

        spec = request.specification if isinstance(request.specification, dict) else {}
        operation = str(spec.get("operation") or spec.get("registered_operation") or "").strip()
        payload = spec.get("computation_request")
        if not isinstance(payload, dict):
            payload = spec.get("request") if isinstance(spec.get("request"), dict) else None
        if not operation or operation not in COMPUTATION_OPERATIONS:
            blockers.append(
                {
                    "code": "missing_registered_operation",
                    "message": "specification must name a registered operation",
                    "detail": {"operation": operation or None},
                }
            )
            return self._blocked(request, started, blockers, message="No registered operation to run.", gate=gate)
        if not isinstance(payload, dict):
            blockers.append(
                {
                    "code": "missing_computation_request",
                    "message": "specification.computation_request (dict) is required",
                }
            )
            return self._blocked(request, started, blockers, message="Missing computation request.", gate=gate)

        remaining = self._budget_remaining if self._budget_remaining is not None else int(request.experiment_budget)
        if remaining <= 0:
            blockers.append({"code": "budget_exhausted", "message": "experiment budget already consumed"})
            return self._blocked(request, started, blockers, message="Experiment budget exhausted.", gate=gate)

        explicit = self.explicit
        if isinstance(explicit, dict) and "computation" in explicit:
            explicit = explicit["computation"]

        try:
            result = run_registered_computation(
                operation,
                payload,
                authorizer=self.authorizer,
                journal=self.journal,
                explicit=explicit,
                question=self.question if self.question is not None else spec.get("question"),
                run_id=request.run_id,
                requester="l1_experiment_runner",
            )
        except ComputationUnauthorized as exc:
            blockers.append(
                {
                    "code": "authorization_refused",
                    "detail": getattr(exc, "reason", None) or str(exc),
                    "policy": "live authorization journal",
                }
            )
            record = build_execution_record(
                request=request,
                status="blocked",
                executed=False,
                operation=operation,
                computation=None,
                authorization_reason=getattr(exc, "reason", None),
                gate=gate,
                blockers=blockers,
                budget_consumed=0,
                started_at=started,
                finished_at=_now(),
            )
            return ExperimentExecutionResult(
                status="blocked",
                executed=False,
                blocked=True,
                blockers=blockers,
                execution_record=record,
                message="Live authorization refused registered computation.",
            )

        computation = _dump(result)
        executed = bool(computation.get("executed", True)) and str(computation.get("status") or "") not in {
            "unsupported",
            "unauthorized",
        }
        budget_consumed = 1 if executed else 0
        if executed:
            self._budget_remaining = remaining - 1

        if self.cancel is not None and self.cancel.is_set() and not executed:
            status = "cancelled"
        elif executed:
            status = "completed"
        else:
            status = str(computation.get("status") or "failed")

        record = build_execution_record(
            request=request,
            status=status,
            executed=executed,
            operation=operation,
            computation=computation,
            authorization_reason=None if executed else "computation_not_executed",
            gate=gate,
            blockers=[],
            budget_consumed=budget_consumed,
            started_at=started,
            finished_at=_now(),
            cancelled=status == "cancelled",
        )
        # Attach compact computation snapshot for audit / IV (not a discovery claim).
        record["computation"] = {
            "operation": operation,
            "status": computation.get("status"),
            "result_id": computation.get("result_id"),
            "executed": computation.get("executed", executed),
            "checks": computation.get("checks"),
            "errors": computation.get("errors"),
            "metrics": computation.get("metrics"),
            "fingerprint": canonical_fingerprint(
                {
                    "operation": operation,
                    "result_id": computation.get("result_id"),
                    "status": computation.get("status"),
                }
            ),
        }
        return ExperimentExecutionResult(
            status=status,
            executed=executed,
            blocked=not executed,
            blockers=[],
            execution_record=record,
            message="L1 registered computation completed." if executed else "L1 computation did not execute.",
        )

    def _blocked(
        self,
        request: ExperimentExecutionRequest,
        started: str,
        blockers: list[dict[str, Any]],
        *,
        message: str,
        gate: L1GateResult | None = None,
    ) -> ExperimentExecutionResult:
        record = build_execution_record(
            request=request,
            status="blocked",
            executed=False,
            operation=None,
            computation=None,
            authorization_reason="blocked",
            gate=gate if gate is not None else self.gate,
            blockers=blockers,
            budget_consumed=0,
            started_at=started,
            finished_at=_now(),
        )
        return ExperimentExecutionResult(
            status="blocked",
            executed=False,
            blocked=True,
            blockers=blockers,
            execution_record=record,
            message=message,
        )


def run_l1_experiment(
    *,
    specification: dict[str, Any],
    experiment_budget: int,
    execution_authorized: bool,
    authorizer: Any = None,
    journal: Any = None,
    explicit: Any = None,
    question: Any = None,
    run_id: str | None = None,
    gate: L1GateResult | None = None,
    require_gate: bool = True,
    cancel: threading.Event | None = None,
) -> ExperimentExecutionResult:
    """Convenience entry: build request and run the authorized L1 runner."""
    runner = AuthorizedL1ExperimentRunner(
        authorizer=authorizer,
        journal=journal,
        explicit=explicit,
        question=question,
        gate=gate,
        cancel=cancel,
        require_gate=require_gate,
    )
    request = ExperimentExecutionRequest(
        specification=specification,
        execution_class="in_process_registered",
        execution_level="L1",
        experiment_budget=experiment_budget,
        execution_authorized=execution_authorized,
        run_id=run_id,
    )
    return runner.execute(request)
