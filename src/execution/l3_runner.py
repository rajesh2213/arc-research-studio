"""Authorized L3 isolated / generated-code admission .

Does not execute arbitrary code in-process. Without an open L3 gate + container isolation + D85,
all requests are blocked with provenance. When open, records an isolation intent
record; live container dispatch remains behind experiment_container integration.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from contracts.experiment_runner import ExperimentExecutionRequest, ExperimentExecutionResult
from execution.l3_gate import L3GateResult, deny_generated_code_outside_l3, evaluate_l3_gate
from science.independent_validation import canonical_fingerprint

L3_EXECUTION_RECORD_KIND = "l3_execution_record"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class AuthorizedL3ExperimentRunner:
    """Fail-closed L3 runner. Generated-code never falls through to L1/L2."""

    def __init__(
        self,
        *,
        gate: L3GateResult | None = None,
        require_gate: bool = True,
        container_isolation_accepted: bool = False,
    ) -> None:
        self.gate = gate
        self.require_gate = require_gate
        self.container_isolation_accepted = container_isolation_accepted

    def execute(self, request: ExperimentExecutionRequest) -> ExperimentExecutionResult:
        started = _now()
        blockers: list[dict[str, Any]] = []
        denial = deny_generated_code_outside_l3(request.execution_class, request.execution_level or "L3")
        # For this runner, generated_code with L3 is OK to attempt; other classes limited
        if request.execution_class not in {"generated_code", "container", "l3_isolated", "secure_execution"}:
            blockers.append(
                {
                    "code": "execution_class_unsupported",
                    "message": f"L3 runner refuses execution_class={request.execution_class!r}",
                }
            )
        gate = self.gate
        if self.require_gate:
            if gate is None:
                gate = evaluate_l3_gate(None, None, container_isolation_accepted=self.container_isolation_accepted)
            if not gate.allowed:
                blockers.extend(gate.blockers)
        if denial and (request.execution_level or "").upper() != "L3":
            blockers.append(denial)
        if not request.execution_authorized:
            blockers.append({"code": "blocked_authorization", "message": "execution_authorized=false"})
        if request.experiment_budget <= 0:
            blockers.append({"code": "blocked_budget", "message": "budget must be > 0"})

        record = {
            "kind": L3_EXECUTION_RECORD_KIND,
            "schema_version": 1,
            "execution_level": "L3",
            "execution_class": request.execution_class,
            "executed": False,
            "blocked": True,
            "status": "blocked",
            "gate": None if gate is None else gate.record(),
            "blockers": blockers,
            "started_at": started,
            "finished_at": _now(),
            "discovery_claim": False,
            "provenance": {
                "runner": "execution.l3_runner.AuthorizedL3ExperimentRunner",
                "policy": "D85-01 / container isolation",
                "in_process_generated_code": False,
                "requires_container_isolation": True,
            },
        }
        if blockers:
            record["execution_record_fingerprint"] = canonical_fingerprint(record)
            return ExperimentExecutionResult(
                status="blocked",
                executed=False,
                blocked=True,
                blockers=blockers,
                execution_record=record,
                message="L3 gate closed or preconditions failed.",
            )

        # Gate open: still do not run generated code in-process — emit isolation-required record.
        record["status"] = "awaiting_container_dispatch"
        record["blocked"] = True
        record["executed"] = False
        record["blockers"] = [
            {
                "code": "container_dispatch_required",
                "message": "L3 authorized but live container dispatch is container isolation-gated; no in-process generated code.",
            }
        ]
        record["execution_record_fingerprint"] = canonical_fingerprint(
            {k: v for k, v in record.items() if k != "execution_record_fingerprint"}
        )
        return ExperimentExecutionResult(
            status="blocked",
            executed=False,
            blocked=True,
            blockers=record["blockers"],
            execution_record=record,
            message="L3 admitted; container dispatch required (no host generated-code execution).",
        )


def assert_l1_l2_refuse_generated_code(execution_class: str) -> dict[str, str] | None:
    if (execution_class or "").strip().lower() == "generated_code":
        return {
            "code": "generated_code_requires_l3",
            "message": "L1/L2 runners must refuse generated_code ",
        }
    return None
