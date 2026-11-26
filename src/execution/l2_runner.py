"""Authorized L2 local scientific experiment runner ( / D81-02). Executes registered in-process scientific ops when the L2 gate is open.
No generated code, containers, or secure execution."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from contracts.experiment_runner import ExperimentExecutionRequest, ExperimentExecutionResult
from execution.l2_gate import L2GateResult, deny_non_l2_class, evaluate_l2_gate
from science.independent_validation import canonical_fingerprint
from science.registry import COMPUTATION_OPERATIONS, ComputationUnauthorized, run_registered_computation

L2_EXECUTION_RECORD_KIND = "l2_execution_record"
L2_EXECUTION_RECORD_VERSION = 1
DEFAULT_TIMEOUT_SECONDS = 120.0
MAX_SAMPLE_COUNT = 10_000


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


def _resource_admission(spec: dict[str, Any]) -> dict[str, str] | None:
    payload = spec.get("computation_request")
    if not isinstance(payload, dict):
        payload = spec.get("request") if isinstance(spec.get("request"), dict) else {}
    sample_count = payload.get("sample_count") if isinstance(payload, dict) else None
    if sample_count is not None:
        try:
            count = int(sample_count)
        except (TypeError, ValueError):
            return {"code": "invalid_sample_count", "message": "sample_count must be an integer"}
        if count > MAX_SAMPLE_COUNT:
            return {
                "code": "sample_count_cap",
                "message": f"sample_count {count} exceeds L2 cap {MAX_SAMPLE_COUNT}",
            }
    return None


def build_l2_execution_record(
    *,
    request: ExperimentExecutionRequest,
    status: str,
    executed: bool,
    operation: str | None,
    computation: dict[str, Any] | None,
    authorization_reason: str | None,
    gate: L2GateResult | None,
    blockers: list[dict[str, Any]],
    budget_consumed: int,
    started_at: str,
    finished_at: str,
    cancelled: bool = False,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "kind": L2_EXECUTION_RECORD_KIND,
        "schema_version": L2_EXECUTION_RECORD_VERSION,
        "execution_level": "L2",
        "execution_class": "l2_local",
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
            "runner": "execution.l2_runner.AuthorizedL2ExperimentRunner",
            "policy": "D81-02",
            "resource_limits": {
                "timeout_seconds": DEFAULT_TIMEOUT_SECONDS,
                "max_sample_count": MAX_SAMPLE_COUNT,
                "execution_class": "l2_local",
                "generated_code": False,
                "container": False,
                "secure_execution": False,
                "supervised_worker": False,
            },
        },
        "discovery_claim": False,
    }
    body["execution_record_fingerprint"] = canonical_fingerprint(
        {key: value for key, value in body.items() if key != "execution_record_fingerprint"}
    )
    return body


@dataclass
class AuthorizedL2ExperimentRunner:
    """L2 local scientific runner. Fail-closed unless gate + auth + budget allow."""

    authorizer: Any = None
    journal: Any = None
    explicit: Any = None
    question: Any = None
    gate: L2GateResult | None = None
    cancel: threading.Event | None = None
    require_gate: bool = True
    _budget_remaining: int | None = field(default=None, init=False, repr=False)

    def execute(self, request: ExperimentExecutionRequest) -> ExperimentExecutionResult:
        started = _now()
        blockers: list[dict[str, Any]] = []

        class_denial = deny_non_l2_class(request.execution_class)
        if class_denial is not None:
            blockers.append(class_denial)
            return self._blocked(request, started, blockers, message=class_denial["message"])

        level = (request.execution_level or "L2").upper()
        if level not in {"L2", ""}:
            blockers.append(
                {
                    "code": "execution_level_denied",
                    "message": f"execution_level={request.execution_level!r} is not L2",
                }
            )
            return self._blocked(request, started, blockers, message="Only L2 is authorized in this runner.")

        if request.experiment_budget <= 0:
            blockers.append({"code": "blocked_budget", "detail": {"budget": request.experiment_budget}})
        if not request.execution_authorized:
            blockers.append({"code": "blocked_authorization", "detail": "execution_authorized=false"})

        gate = self.gate
        if self.require_gate:
            if gate is None:
                gate = evaluate_l2_gate(None, None)
            if not gate.allowed:
                blockers.extend(gate.blockers)
                return self._blocked(
                    request,
                    started,
                    blockers,
                    message="L2 gate is closed (flags and/or D81-02).",
                    gate=gate,
                )

        if blockers:
            return self._blocked(request, started, blockers, message="L2 preconditions failed.", gate=gate)

        spec = request.specification if isinstance(request.specification, dict) else {}
        admission = _resource_admission(spec)
        if admission is not None:
            blockers.append(admission)
            return self._blocked(request, started, blockers, message=admission["message"], gate=gate)

        operation = str(spec.get("operation") or spec.get("registered_operation") or "").strip()
        payload = spec.get("computation_request")
        if not isinstance(payload, dict):
            payload = spec.get("request") if isinstance(spec.get("request"), dict) else None
        if not operation or operation not in COMPUTATION_OPERATIONS:
            blockers.append(
                {
                    "code": "missing_registered_operation",
                    "message": "specification must name a registered operation",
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
                requester="l2_experiment_runner",
            )
        except ComputationUnauthorized as exc:
            blockers.append(
                {
                    "code": "authorization_refused",
                    "detail": getattr(exc, "reason", None) or str(exc),
                }
            )
            record = build_l2_execution_record(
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
        status = "completed" if executed else str(computation.get("status") or "failed")
        record = build_l2_execution_record(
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
        )
        record["computation"] = {
            "operation": operation,
            "status": computation.get("status"),
            "result_id": computation.get("result_id"),
            "executed": computation.get("executed", executed),
        }
        return ExperimentExecutionResult(
            status=status,
            executed=executed,
            blocked=not executed,
            blockers=[],
            execution_record=record,
            message="L2 registered computation completed." if executed else "L2 computation did not execute.",
        )

    def _blocked(
        self,
        request: ExperimentExecutionRequest,
        started: str,
        blockers: list[dict[str, Any]],
        *,
        message: str,
        gate: L2GateResult | None = None,
    ) -> ExperimentExecutionResult:
        record = build_l2_execution_record(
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


def run_l2_experiment(
    *,
    specification: dict[str, Any],
    experiment_budget: int,
    execution_authorized: bool,
    authorizer: Any = None,
    journal: Any = None,
    explicit: Any = None,
    question: Any = None,
    run_id: str | None = None,
    gate: L2GateResult | None = None,
    require_gate: bool = True,
    cancel: threading.Event | None = None,
) -> ExperimentExecutionResult:
    runner = AuthorizedL2ExperimentRunner(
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
        execution_class="l2_local",
        execution_level="L2",
        experiment_budget=experiment_budget,
        execution_authorized=execution_authorized,
        run_id=run_id,
    )
    return runner.execute(request)
