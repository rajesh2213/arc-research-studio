"""Registered bounded computations.

This registry is not the agent tool registry. ``verify_mathematics`` checks a
constrained expression. ``simulate_constant_acceleration`` runs one fixed
kinematics formula. ``simulate_constant_jerk`` evaluates the closed-form
constant-jerk model. ``simulate_projectile_motion`` evaluates two-dimensional
projectile motion under uniform gravity without drag.
``simulate_simple_harmonic_motion`` evaluates the ideal undamped, unforced
one-dimensional harmonic oscillator. ``count_sorting_comparisons`` counts element
comparisons of fixed insertion-sort and merge-sort implementations on one
structured input family. ``count_heap_sort_comparisons`` counts key comparisons
of a fixed bottom-up heap sort on the same inputs. ``generate_experiment_specification`` records a planned
specification. ``evaluate_experiment`` compares declared configurations.
Calling an unknown name does not execute an experiment or generated code.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass
from typing import Any, Iterator

from science.constant_acceleration import SimulationResult, simulate_constant_acceleration
from science.constant_jerk import ConstantJerkResult, simulate_constant_jerk
from science.evaluation import EvaluationResult, evaluate_experiment
from science.experiment_specification import SpecificationResult, generate_experiment_specification
from science.heap_sort_comparisons import HeapSortResult, count_heap_sort_comparisons
from science.projectile_motion import ProjectileResult, simulate_projectile_motion
from science.schemas import SCHEMA_VERSION, ComputationRequest, ComputationResult
from science.simple_harmonic_motion import HarmonicResult, simulate_simple_harmonic_motion
from science.sorting_comparisons import SortingResult, count_sorting_comparisons
from science.verify import verify_mathematics


class ComputationUnauthorized(RuntimeError):
    """A registered operation was refused before it ran."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__("Registered computation is not authorised")


@dataclass(frozen=True)
class _RegisteredBinding:
    authorizer: Any
    journal: Any
    explicit: Any
    question: Any
    run_id: str | None
    requester: str


_CURRENT: ContextVar[_RegisteredBinding | None] = ContextVar(
    "arc_registered_computation_authorization",
    default=None,
)


def bind_registered_computation(
    authorizer: Any,
    journal: Any,
    explicit: Any,
    *,
    question: Any,
    run_id: str | None = None,
    requester: str = "registered_computation",
) -> Token[_RegisteredBinding | None]:
    """Remember one explicit decision for later registry calls on this task.

    The binding is not a grant. ``run_registered_computation`` still evaluates
    live policy before every operation.
    """
    return _CURRENT.set(
        _RegisteredBinding(authorizer, journal, explicit, question, run_id, requester)
    )


def reset_registered_computation(token: Token[_RegisteredBinding | None]) -> None:
    _CURRENT.reset(token)


@contextmanager
def registered_computation_authorization(
    authorizer: Any,
    journal: Any,
    explicit: Any,
    *,
    question: Any,
    run_id: str | None = None,
    requester: str = "registered_computation",
) -> Iterator[None]:
    """Supply the explicit decision for registered calls inside this block."""
    token = bind_registered_computation(
        authorizer,
        journal,
        explicit,
        question=question,
        run_id=run_id,
        requester=requester,
    )
    try:
        yield
    finally:
        reset_registered_computation(token)


COMPUTATION_OPERATIONS = {
    "verify_mathematics": verify_mathematics,
    "simulate_constant_acceleration": simulate_constant_acceleration,
    "simulate_constant_jerk": simulate_constant_jerk,
    "simulate_projectile_motion": simulate_projectile_motion,
    "simulate_simple_harmonic_motion": simulate_simple_harmonic_motion,
    "count_sorting_comparisons": count_sorting_comparisons,
    "count_heap_sort_comparisons": count_heap_sort_comparisons,
    "generate_experiment_specification": generate_experiment_specification,
    "evaluate_experiment": evaluate_experiment,
}


def run_registered_computation(
    name: str,
    request: ComputationRequest | dict[str, object],
    *,
    authorizer: Any = None,
    journal: Any = None,
    explicit: Any = None,
    question: Any = None,
    run_id: str | None = None,
    requester: str | None = None,
) -> (
    ComputationResult
    | SimulationResult
    | ConstantJerkResult
    | ProjectileResult
    | HarmonicResult
    | SortingResult
    | HeapSortResult
    | SpecificationResult
    | EvaluationResult
):
    """Dispatch one registered computation. Unknown names do not execute.

    A known operation enforces the live decision itself through
    ``require_registered_operation``. Keyword arguments select the explicit
    decision for that call. A stored approval is not read.
    """
    operation = COMPUTATION_OPERATIONS.get(name)
    if operation is None:
        return ComputationResult(
            result_id="calcres-rejected",
            request_id="calc-rejected",
            schema_version=SCHEMA_VERSION,
            engine="c1",
            executed=False,
            status="unsupported",
            operations=[],
            errors=[{"code": "unsupported", "message": "Computation operation is not registered"}],
            warnings=[],
            assumptions=[],
            checks=[],
        )
    supplied = authorizer is not None or journal is not None or explicit is not None
    token = None
    if supplied:
        token = bind_registered_computation(
            authorizer,
            journal,
            explicit,
            question=question,
            run_id=run_id,
            requester=requester or "registered_computation",
        )
    try:
        return operation(request)
    finally:
        if token is not None:
            reset_registered_computation(token)


def require_registered_operation() -> None:
    """Fresh live decision for one registered operation. A binding is not a grant."""
    current = _CURRENT.get()
    if current is None:
        raise ComputationUnauthorized("authorization_missing")
    from permissions.authorization import authorize_in_process

    reason = authorize_in_process(
        current.authorizer,
        current.journal,
        current.explicit,
        activity="computation",
        question=current.question,
        run_id=current.run_id,
        requester=current.requester,
    )
    if reason is not None:
        raise ComputationUnauthorized(reason)
