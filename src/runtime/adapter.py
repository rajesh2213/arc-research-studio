"""RuntimeAdapter port (F2) — portable execution surface for Attempts.

Local F2 implements this against ``RunManager``. A future hosted adapter can
satisfy the same Protocol without changing Attempt HTTP wiring.

Lifecycle mapping to Attempt statuses lives in ``programs.attempts``
(``map_run_observation_to_attempt_status`` / ``AttemptStore.reconcile_from_run``).
This module owns shared adapter types and the Protocol only.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, Protocol, Sequence

# Re-export A's mapping so Agent C can import from one runtime surface.
from programs.attempts import (  # noqa: F401
    map_run_observation_to_attempt_status,
)

_ATTEMPT = re.compile(r"^att-[a-z0-9]{8,32}\Z")
_RUN = re.compile(r"^run-[a-z0-9]{8,32}\Z")
_EVENT = re.compile(r"^event-[a-f0-9]{32}\Z")

RuntimeSignal = Literal["cancel", "pause", "resume"]
ExecutionKind = Literal["research_run", "lab_session"]
PlacementKind = Literal["local"]

SUPPORTED_EXECUTION_KINDS = frozenset({"research_run"})
SUPPORTED_SIGNALS = frozenset({"cancel", "pause", "resume"})


class RuntimeAdapterError(RuntimeError):
    """Adapter refused a place/start/signal/heartbeat/fetch request.

    ``code`` values used in F2:
    ``unknown_execution``, ``unknown_attempt``, ``invalid_attempt``,
    ``workspace_mismatch``, ``unsupported_execution_kind``,
    ``unsupported_signal``, ``unsupported_heartbeat``, ``invalid_spec``,
    ``invalid_cursor``, ``capacity``, ``already_running``, ``shutting_down``,
    ``not_recoverable``, ``not_pausable``, ``placement_required``,
    ``start_failed``.
    """

    def __init__(self, code: str, message: str, *, fields: list[str] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.fields = list(fields or [])


@dataclass(frozen=True)
class PlacementHandle:
    """Opaque local placement for one Attempt before ``start``."""

    placement: PlacementKind
    workspace: str
    attempt_id: str
    program_id: str
    task_id: str
    execution_kind: ExecutionKind = "research_run"


# For research_run, ExecutionId equals the Research Run id.
ExecutionId = str


@dataclass(frozen=True)
class Health:
    """Honest local health — never fabricates cloud-worker heartbeat clocks."""

    ok: bool
    source: Literal["worker_alive", "store", "unsupported"]
    fabricated: bool = False
    execution_id: str | None = None
    state: str | None = None
    lifecycle: str | None = None
    detail: str | None = None


@dataclass(frozen=True)
class EventBatch:
    """Recorded run events after an optional cursor (pointers / public fields)."""

    execution_id: str
    events: list[dict[str, Any]]
    next_cursor: str | None = None
    exhausted: bool = True


@dataclass(frozen=True)
class OutputRef:
    """Pointer-only output reference for an Attempt row."""

    kind: Literal["run_report", "run_artifact", "stored_artifact", "event_cursor"]
    ref: str
    run_id: str | None = None

    def as_dict(self) -> dict[str, Any]:
        body: dict[str, Any] = {"kind": self.kind, "ref": self.ref}
        if self.run_id is not None:
            body["run_id"] = self.run_id
        return body


@dataclass(frozen=True)
class StartSpec:
    """Spec for ``RuntimeAdapter.start`` (research_run)."""

    execution_kind: ExecutionKind
    problem: Mapping[str, Any]
    run_id: str
    execution: Mapping[str, Any] | None = None
    authorization_journal: Any = None
    explicit_authorization: Any = None

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> StartSpec:
        if not isinstance(raw, Mapping):
            raise RuntimeAdapterError("invalid_spec", "start spec must be an object")
        kind = raw.get("execution_kind", "research_run")
        if kind not in {"research_run", "lab_session"}:
            raise RuntimeAdapterError(
                "unsupported_execution_kind",
                f"execution_kind {kind!r} is not recognised",
                fields=["execution_kind"],
            )
        problem = raw.get("problem")
        if not isinstance(problem, Mapping):
            raise RuntimeAdapterError(
                "invalid_spec", "problem is required", fields=["problem"]
            )
        run_id = raw.get("run_id")
        if not isinstance(run_id, str) or _RUN.fullmatch(run_id) is None:
            raise RuntimeAdapterError(
                "invalid_spec", "run_id is invalid", fields=["run_id"]
            )
        execution = raw.get("execution")
        if execution is not None and not isinstance(execution, Mapping):
            raise RuntimeAdapterError(
                "invalid_spec", "execution must be an object", fields=["execution"]
            )
        return cls(
            execution_kind=kind,  # type: ignore[arg-type]
            problem=dict(problem),
            run_id=run_id,
            execution=dict(execution) if execution is not None else None,
            authorization_journal=raw.get("authorization_journal"),
            explicit_authorization=raw.get("explicit_authorization"),
        )


@dataclass
class RunObservation:
    """Snapshot used to reconcile Attempt status after adapter operations."""

    execution_id: str
    run_id: str
    state: str
    lifecycle: str | None
    stop_reason: str | None
    stage: str | None
    attempt_status: str | None
    worker_alive: bool = False
    recoverable: bool = False


class RuntimeAdapter(Protocol):
    """Portable execution adapter (fleet §5.3 / F2 §4)."""

    def place(self, attempt: Mapping[str, Any]) -> PlacementHandle:
        """Validate and accept an Attempt for local placement."""

    def start(self, handle: PlacementHandle, spec: StartSpec | Mapping[str, Any]) -> ExecutionId:
        """Start execution. Success means the worker was acquired — not Attempt completed."""

    def signal(self, execution_id: ExecutionId, signal: RuntimeSignal) -> None:
        """Send cancel / pause / resume. Cancel is cooperative and idempotent."""

    def heartbeat(self, execution_id: ExecutionId) -> Health:
        """Local health only — fail-closed or derived; never fabricate timestamps."""

    def fetch_events(
        self, execution_id: ExecutionId, cursor: str | None = None
    ) -> EventBatch:
        """Return recorded events for the linked run after ``cursor``."""

    def fetch_outputs(self, execution_id: ExecutionId) -> Sequence[OutputRef]:
        """Return pointer-only output refs for the linked run."""


def validate_attempt_id(attempt_id: object) -> str:
    if not isinstance(attempt_id, str) or _ATTEMPT.fullmatch(attempt_id) is None:
        raise RuntimeAdapterError(
            "invalid_attempt", "attempt id is invalid", fields=["attempt_id"]
        )
    return attempt_id


def validate_run_id(run_id: object) -> str:
    if not isinstance(run_id, str) or _RUN.fullmatch(run_id) is None:
        raise RuntimeAdapterError(
            "invalid_spec", "run id is invalid", fields=["run_id"]
        )
    return run_id


def validate_event_cursor(cursor: str | None) -> str | None:
    if cursor is None:
        return None
    if not isinstance(cursor, str) or _EVENT.fullmatch(cursor) is None:
        raise RuntimeAdapterError(
            "invalid_cursor", "event cursor is invalid", fields=["cursor"]
        )
    return cursor


def events_after_cursor(
    events: Sequence[Mapping[str, Any]], cursor: str | None
) -> list[dict[str, Any]]:
    """Stored events strictly after ``cursor``. ``None`` starts at the beginning.

    Mirrors ``api.stream.events_after`` semantics without importing the API layer.
    """
    cursor = validate_event_cursor(cursor)
    rows = [dict(item) for item in events]
    if cursor is None:
        return rows
    found = [index for index, item in enumerate(rows) if item.get("event_id") == cursor]
    if len(found) != 1:
        raise RuntimeAdapterError(
            "invalid_cursor",
            "that event is outside the retained history for this run",
            fields=["cursor"],
        )
    return rows[found[0] + 1 :]


def public_runtime_event(item: Mapping[str, Any]) -> dict[str, Any]:
    """Minimal public event fields (no secrets / raw payloads)."""
    payload = item.get("payload") if isinstance(item.get("payload"), dict) else {}
    return {
        "event_id": item.get("event_id"),
        "sequence": item.get("sequence"),
        "event_type": item.get("event_type"),
        "status": item.get("status"),
        "stage": payload.get("stage") if isinstance(payload, dict) else None,
        "created_at": item.get("created_at"),
    }


@dataclass
class _ExecutionBinding:
    """In-adapter registry: execution_id → placement / run identity."""

    execution_id: str
    run_id: str
    attempt_id: str
    workspace: str
    program_id: str
    task_id: str
    execution_kind: ExecutionKind = "research_run"
    metadata: dict[str, Any] = field(default_factory=dict)
