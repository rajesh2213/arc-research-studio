"""Attach a computation or bounded simulation without changing research claims.

The hypothesis stays as it was supplied. This module does not execute a
general experiment and does not raise the experiment-execution budget.
The research graph does not call ``attach_simulation``.
"""

from __future__ import annotations

from typing import Any

from agents.research_refinement import RefinementPolicy
from science.constant_acceleration import ConstantAccelerationRequest
from science.registry import run_registered_computation
from science.schemas import ComputationRequest


def attach_computation(
    state: dict[str, Any],
    request: ComputationRequest | dict[str, object],
    policy: RefinementPolicy,
) -> dict[str, Any]:
    """Return a report that links a computation to the supplied research state."""
    if not isinstance(policy, RefinementPolicy):
        raise ValueError("Computation request is invalid")
    result = run_registered_computation("verify_mathematics", request)
    return {
        "computation_result": result.model_dump(mode="json"),
        "hypotheses": state.get("hypotheses"),
        "claims": state.get("claims"),
        "research_task_plan": state.get("research_task_plan"),
        "refinement_budget_used": state.get("refinement_budget_used"),
        "policy": policy.model_dump(),
        "experiment_execution_budget": policy.experiment_execution_budget,
    }


def attach_simulation(
    state: dict[str, Any],
    request: ConstantAccelerationRequest | dict[str, object],
    policy: RefinementPolicy,
) -> dict[str, Any]:
    """Link one bounded simulation to the supplied research state.

    Direct invocation is available for deterministic tests. Refinement does
    not select this operation, and an approval gate is left unchanged.
    """
    if not isinstance(policy, RefinementPolicy):
        raise ValueError("Simulation request is invalid")
    result = run_registered_computation("simulate_constant_acceleration", request)
    return {
        "simulation_result": result.model_dump(mode="json"),
        "hypotheses": state.get("hypotheses"),
        "claims": state.get("claims"),
        "research_task_plan": state.get("research_task_plan"),
        "refinement_budget_used": state.get("refinement_budget_used"),
        "policy": policy.model_dump(),
        "experiment_execution_budget": policy.experiment_execution_budget,
        "simulation_executed": result.executed,
        "general_experiment": False,
    }


def attach_specification(
    state: dict[str, Any],
    request: dict[str, object],
    policy: RefinementPolicy,
) -> dict[str, Any]:
    """Record one experiment specification beside the supplied research state.

    The research graph does not call this function. Generation leaves the
    hypothesis proposed and the experiment-execution budget unchanged.
    """
    if not isinstance(policy, RefinementPolicy):
        raise ValueError("Specification request is invalid")
    result = run_registered_computation(
        "generate_experiment_specification",
        {"state": state, "request": request},
    )
    return {
        "specification_result": result.model_dump(mode="json"),
        "hypotheses": state.get("hypotheses"),
        "claims": state.get("claims"),
        "research_task_plan": state.get("research_task_plan"),
        "refinement_budget_used": state.get("refinement_budget_used"),
        "policy": policy.model_dump(),
        "experiment_execution_budget": policy.experiment_execution_budget,
        "experiment_executed": False,
        "task_executed": False,
        "general_experiment": False,
    }


def attach_evaluation(
    state: dict[str, Any],
    request: dict[str, object],
    specification: dict[str, object],
    policy: RefinementPolicy,
) -> dict[str, Any]:
    """Attach one evaluation without approving it or running a general experiment."""
    if not isinstance(policy, RefinementPolicy):
        raise ValueError("Evaluation request is invalid")
    result = run_registered_computation(
        "evaluate_experiment",
        {"request": request, "specification": specification},
    )
    return {
        "evaluation_result": result.model_dump(mode="json"),
        "hypotheses": state.get("hypotheses"),
        "claims": state.get("claims"),
        "research_task_plan": state.get("research_task_plan"),
        "refinement_budget_used": state.get("refinement_budget_used"),
        "policy": policy.model_dump(),
        "experiment_execution_budget": policy.experiment_execution_budget,
        "experiment_executed": False,
        "approval_requested": False,
        "general_experiment": False,
    }
