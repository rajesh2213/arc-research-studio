"""Experiment runner contract stub . Design and readiness already exist under ``agents.exp_*``. This module only
defines the execution boundary. The default runner refuses all execution so
Release 1 posture (budget 0 / no secure execution) cannot be accidentally
opened by importing contracts."""

from __future__ import annotations

from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)


class ExperimentExecutionRequest(_Model):
    """Input to a runner. Presence of a request is not authorization."""

    kind: str = "experiment_execution_request"
    specification: dict[str, Any] = Field(default_factory=dict)
    execution_class: str = "in_process_registered"
    execution_level: str = "L1"
    experiment_budget: int = Field(default=0, ge=0)
    execution_authorized: bool = False
    run_id: str | None = None


class ExperimentExecutionResult(_Model):
    """Structured runner outcome. ``executed`` is never implied by process success alone."""

    kind: str = "experiment_execution_result"
    status: str
    executed: bool = False
    blocked: bool = True
    blockers: list[dict[str, Any]] = Field(default_factory=list)
    execution_record: dict[str, Any] | None = None
    message: str


class ExperimentRunner(Protocol):
    """Future execution adapter. Implementations land in later prompts."""

    def execute(self, request: ExperimentExecutionRequest) -> ExperimentExecutionResult: ...


class BlockedExperimentRunner:
    """Fail-closed stub: never executes, regardless of request fields."""

    def execute(self, request: ExperimentExecutionRequest) -> ExperimentExecutionResult:
        blockers: list[dict[str, Any]] = []
        if request.experiment_budget <= 0:
            blockers.append(
                {
                    "code": "blocked_budget",
                    "detail": {"budget": request.experiment_budget},
                    "policy": "D54-03 default deny",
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
        blockers.append(
            {
                "code": "runner_not_enabled",
                "detail": "BlockedExperimentRunner is a prior gated work stub; L1 enablement requires prior gated work + owner decision D57-02",
                "policy": "prior gated work scaffolding",
            }
        )
        return ExperimentExecutionResult(
            status="blocked",
            executed=False,
            blocked=True,
            blockers=blockers,
            execution_record=None,
            message="Experiment execution is not enabled in the foundation-contracts release posture.",
        )


DEFAULT_EXPERIMENT_RUNNER = BlockedExperimentRunner()
