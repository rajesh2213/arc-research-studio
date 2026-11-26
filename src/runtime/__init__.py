"""Local research runtime composition (RT-02) + F2 RuntimeAdapter.

``compose_runtime`` builds one workspace's providers, permissions, store and
prices. ``ResearchRuntime.prepare_run`` binds one shared ``BudgetManager`` for
a run, and ``resume_run`` restores that budget from the persisted ledger.

F2 adds ``RuntimeAdapter`` / ``LocalRuntimeAdapter`` wrapping ``RunManager``
for Attempt place/start/signal/heartbeat/fetch without a second engine.
"""

from runtime.adapter import (
    EventBatch,
    ExecutionId,
    Health,
    OutputRef,
    PlacementHandle,
    RunObservation,
    RuntimeAdapter,
    RuntimeAdapterError,
    StartSpec,
    map_run_observation_to_attempt_status,
)
from runtime.compose import PreparedRun, ResearchRuntime, ResumedRun, RuntimeCompositionError, compose_runtime
from runtime.local_adapter import LocalRuntimeAdapter
from runtime.manager import Cancellation, RunManager, RunManagerError, RunStatus

__all__ = [
    "Cancellation",
    "EventBatch",
    "ExecutionId",
    "Health",
    "LocalRuntimeAdapter",
    "OutputRef",
    "PlacementHandle",
    "PreparedRun",
    "ResearchRuntime",
    "ResumedRun",
    "RunManager",
    "RunManagerError",
    "RunObservation",
    "RunStatus",
    "RuntimeAdapter",
    "RuntimeAdapterError",
    "RuntimeCompositionError",
    "StartSpec",
    "compose_runtime",
    "map_run_observation_to_attempt_status",
]
