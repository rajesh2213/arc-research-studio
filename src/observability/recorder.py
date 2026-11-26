"""Recording run events through an injected sink (OB-01).

``RunEventRecorder`` is bound to one run id and one ``EventSink``. Providers
(``ModelProvider.observer``), the tool executor (``ToolExecutor(events=)``)
and the research graph (``build_research_graph(events=)``) call it; it builds
a ``RunEvent`` from what they report and writes it.

Recording never raises into the caller. An event written before its run row
exists (the graph creates the run after planning) is held in order and
written with the next event or ``flush()``. Any other write failure is kept in
``failures`` by error code. ``require_persisted()`` raises when anything is
still pending or failed, so a caller cannot report a complete trail that was
not stored. ``provider.calls`` stays an in-memory list; the persisted trail is
what this recorder wrote.
"""

from __future__ import annotations

import functools
import re
import threading
from collections.abc import Callable, Iterable
from typing import Any, Protocol, TypeVar

from pydantic import ValidationError

from observability.events import BudgetEvent, RunEvent, StopReason, safe_code
from persistence.errors import PersistenceError, RecordNotFound

_RUN_ID = re.compile(r"^run-[a-z0-9]{8,32}$")
_PERMISSION_FIELDS = ("action", "target", "reason", "scope")
_STOP_CATEGORIES = {
    "permission_denied": "permission_denied",
    "credential_unavailable": "credential_unavailable",
    "malformed_output": "schema_failure",
    "schema_mismatch": "schema_failure",
    "empty_output": "schema_failure",
    "budget_exhausted": "budget",
    "deadline_exceeded": "budget",
    "concurrency_limit": "budget",
    "pricing_unavailable": "budget",
    "ledger_unavailable": "budget",
    "context_exceeded": "workflow",
    "context_unknown": "workflow",
    "routing_failed": "workflow",
}
_ROUTE_FIELDS = ("role", "attempt", "route_reason", "route_source", "failed_model")
_BUDGET_FIELDS = (
    "reservation_id",
    "cost_status",
    "cost_basis",
    "usage_charged",
    "reserved_cost_usd",
    "estimated_cost_usd",
    "pricing_fingerprint",
    "estimate_method",
    "input_tokens_bound",
    "output_tokens_bound",
    "context_length",
)
_BUDGET_STOPS = frozenset({"budget_exhausted", "deadline_exceeded"})


_Hook = TypeVar("_Hook", bound=Callable[..., None])


def _guarded(hook: _Hook) -> _Hook:
    """An event that cannot be built is counted as a failure instead of raising into the instrumented code."""

    @functools.wraps(hook)
    def run(self: RunEventRecorder, *args: Any, **kwargs: Any) -> None:
        try:
            hook(self, *args, **kwargs)
        except (ValidationError, ValueError, TypeError, AttributeError):
            self.failures.append("invalid_event")

    return run  # type: ignore[return-value]


class EventSink(Protocol):
    def write(self, run_id: str, event: RunEvent) -> Any: ...


class RepositoryEventSink:
    """Writes events to ``research_run_events`` through a ``ResearchRunRepository``."""

    def __init__(self, repository: Any) -> None:
        self.repository = repository

    def write(self, run_id: str, event: RunEvent) -> dict[str, Any]:
        return self.repository.record_event(run_id, event.kind, event.outcome, payload=event.payload())


class MemoryEventSink:
    """Keeps payloads in memory, for a run without persistence. Nothing here is durable."""

    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    def write(self, run_id: str, event: RunEvent) -> None:
        self.events.append((run_id, event.payload()))


class EventsNotPersisted(PersistenceError):
    """Some run events were not written; the event trail is incomplete."""

    code = "events_not_persisted"


class RunEventRecorder:
    def __init__(self, sink: EventSink, run_id: str) -> None:
        if not isinstance(run_id, str) or _RUN_ID.fullmatch(run_id) is None:
            raise ValueError("run id is invalid")
        if not callable(getattr(sink, "write", None)):
            raise TypeError("sink must provide write(run_id, event)")
        self.sink = sink
        self.run_id = run_id
        self.pending: list[RunEvent] = []
        self.failures: list[str] = []
        self.written = 0
        self._lock = threading.RLock()

    def emit(self, event: RunEvent) -> None:
        with self._lock:
            self.pending.append(event)
            self.flush()

    def flush(self) -> int:
        """Write held events in order. Returns how many are still held."""
        with self._lock:
            while self.pending:
                try:
                    self.sink.write(self.run_id, self.pending[0])
                except RecordNotFound:
                    break
                except PersistenceError as exc:
                    self.failures.append(getattr(exc, "code", "persistence_error"))
                    self.pending.pop(0)
                    continue
                except Exception as exc:
                    self.failures.append(type(exc).__name__)
                    self.pending.pop(0)
                    continue
                self.pending.pop(0)
                self.written += 1
            return len(self.pending)

    def require_persisted(self) -> None:
        self.flush()
        if self.pending or self.failures:
            raise EventsNotPersisted(
                f"{len(self.pending)} run event(s) are pending and {len(self.failures)} failed to be written"
            )

    @_guarded
    def stage(self, name: str, outcome: str, *, error: str | None = None) -> None:
        stop = None
        if outcome == "failed":
            stop = StopReason(code=safe_code(error, fallback="stage_failed"), category="workflow")
        self.emit(RunEvent(kind="stage", outcome=outcome, stage=safe_code(name), stop_reason=stop))

    @_guarded
    def model_call(
        self,
        call: Any,
        *,
        latency_ms: float | None = None,
        permission: dict[str, Any] | None = None,
        role: str | None = None,
    ) -> None:
        identity = call.identity
        metadata: dict[str, Any] = {
            "provider": identity.provider,
            "provider_kind": identity.kind,
            "model": identity.model,
            "locality": identity.locality,
            "schema": call.schema,
            "usage_status": call.usage.status,
        }
        route = getattr(call, "route", None)
        if isinstance(route, dict):
            metadata.update({key: value for key, value in route.items() if key in _ROUTE_FIELDS and value is not None})
        if role is not None:
            metadata["role"] = role
        budget = getattr(call, "budget", None)
        if isinstance(budget, dict):
            metadata.update({key: value for key, value in budget.items() if key in _BUDGET_FIELDS and value is not None})
        for key in ("input_tokens", "output_tokens", "total_tokens"):
            value = getattr(call.usage, key)
            if value is not None:
                metadata[key] = value
        if call.response_model is not None:
            metadata["response_model"] = call.response_model
        if latency_ms is not None:
            metadata["latency_ms"] = round(float(latency_ms), 3)
        stop = None
        if call.status == "failed":
            code = call.error_code or "unexpected_error"
            metadata["error_code"] = code
            details = _permission_summary(permission) if code == "permission_denied" else {}
            if isinstance(budget, dict) and isinstance(budget.get("refusal"), dict):
                details = budget["refusal"]
            stop = StopReason(code=code, category=_STOP_CATEGORIES.get(code, "provider_failure"), details=details)
        self.emit(
            RunEvent(
                kind="model_call",
                outcome=call.status,
                operation=safe_code(call.schema),
                metadata=metadata,
                stop_reason=stop,
            )
        )
        tokens = {
            key: metadata[key]
            for key in ("input_tokens", "output_tokens", "total_tokens")
            if key in metadata
        }
        if tokens and call.status == "succeeded":
            self.token_burn(tokens, stage=None, operation=safe_code(call.schema), role=role)

    @_guarded
    def tool_call(
        self,
        tool: str,
        *,
        outcome: str,
        duration_ms: float | None = None,
        error_code: str | None = None,
        capability: str | None = None,
        input_fingerprint: str | None = None,
        output_fingerprint: str | None = None,
        permission: dict[str, Any] | None = None,
    ) -> None:
        metadata: dict[str, Any] = {"tool": safe_code(tool)}
        for key, value in (
            ("capability", capability),
            ("input_fingerprint", input_fingerprint),
            ("output_fingerprint", output_fingerprint),
        ):
            if value is not None:
                metadata[key] = value
        if duration_ms is not None:
            metadata["duration_ms"] = round(float(duration_ms), 3)
        stop = None
        if outcome != "succeeded":
            code = safe_code(error_code, fallback="tool_failed")
            metadata["error_code"] = code
            if outcome == "denied":
                stop = StopReason(code="permission_denied", category="permission_denied", details=_permission_summary(permission))
            else:
                stop = StopReason(code=code, category="budget" if _STOP_CATEGORIES.get(code) == "budget" else "tool_failure")
        self.emit(RunEvent(kind="tool_call", outcome=outcome, operation=safe_code(tool), metadata=metadata, stop_reason=stop))

    @_guarded
    def budget(self, event: BudgetEvent) -> None:
        self.emit(event.event())

    @_guarded
    def routing(
        self,
        outcome: str,
        *,
        role: str,
        provider: str | None = None,
        model: str | None = None,
        locality: str | None = None,
        attempt: int | None = None,
        reason: str | None = None,
        failed_model: str | None = None,
        error_code: str | None = None,
    ) -> None:
        metadata = {
            key: value
            for key, value in (
                ("role", safe_code(role)),
                ("provider", provider),
                ("model", model),
                ("locality", locality),
                ("attempt", attempt),
                ("route_reason", reason),
                ("failed_model", failed_model),
                ("error_code", safe_code(error_code) if error_code is not None else None),
            )
            if value is not None
        }
        stop = None
        if outcome == "failed":
            stop = StopReason(code=safe_code(error_code, fallback="routing_failed"), category="workflow")
        self.emit(RunEvent(kind="routing", outcome=outcome, operation=safe_code(role), metadata=metadata, stop_reason=stop))

    @_guarded
    def check(self, name: str, outcome: str, *, stage: str | None = None, metadata: dict[str, Any] | None = None) -> None:
        self.emit(RunEvent(kind="check", outcome=outcome, stage=stage, operation=safe_code(name), metadata=metadata or {}))

    @_guarded
    def decision(self, records: Any, *, stage: str | None = "finish") -> None:
        if not isinstance(records, dict):
            return
        decisions = records.get("decisions")
        metadata: dict[str, Any] = {"count": len(decisions) if isinstance(decisions, list) else 0}
        status = records.get("status")
        if isinstance(status, str):
            metadata["status"] = safe_code(status)
        version = records.get("version")
        if isinstance(version, (str, int)) and not isinstance(version, bool):
            metadata["version"] = version
        outcome = "unavailable" if status == "unavailable" else "recorded"
        self.emit(RunEvent(kind="decision", outcome=outcome, stage=stage, metadata=metadata))

    @_guarded
    def approval(
        self,
        outcome: str,
        *,
        action_id: str | None = None,
        action_type: str | None = None,
        decision_id: str | None = None,
        stage: str | None = None,
    ) -> None:
        metadata = {
            key: safe_code(value)
            for key, value in (("action_id", action_id), ("action_type", action_type), ("decision_id", decision_id))
            if isinstance(value, str)
        }
        stop = StopReason(code="approval_rejected", category="approval") if outcome == "rejected" else None
        self.emit(RunEvent(kind="approval", outcome=outcome, stage=stage, metadata=metadata, stop_reason=stop))

    @_guarded
    def refusal(self, code: str, *, category: str, stage: str | None = None, details: dict[str, Any] | None = None) -> None:
        stop = StopReason(code=safe_code(code), category=category, details=details or {})
        self.emit(RunEvent(kind="refusal", outcome="refused", stage=stage, stop_reason=stop))

    @_guarded
    def error(self, code: str, *, stage: str | None = None, category: str = "workflow") -> None:
        stop = StopReason(code=safe_code(code), category=category)
        self.emit(RunEvent(kind="error", outcome="failed", stage=stage, stop_reason=stop))

    @_guarded
    def cancellation(self, *, stage: str | None = None, reason: str = "cancelled") -> None:
        stop = StopReason(code=safe_code(reason), category="cancelled")
        self.emit(RunEvent(kind="cancellation", outcome="cancelled", stage=stage, stop_reason=stop))

    @_guarded
    def terminal(self, lifecycle: str, *, stop_reason: str | None = None, artifacts: Iterable[dict[str, Any]] = ()) -> None:
        stop = None
        if stop_reason is not None:
            stop = StopReason(code=safe_code(stop_reason), category=_terminal_category(lifecycle, stop_reason))
        self.emit(
            RunEvent(kind="terminal", outcome=lifecycle, stage="finish", artifacts=list(artifacts), stop_reason=stop)
        )

    @_guarded
    def search(
        self,
        outcome: str,
        *,
        query: str | None = None,
        hit_count: int | None = None,
        tool: str | None = None,
        stage: str | None = "gather",
        subquestion: str | None = None,
    ) -> None:
        metadata: dict[str, Any] = {}
        if isinstance(query, str) and query.strip():
            metadata["query"] = query.strip()[:200]
        if isinstance(hit_count, int) and not isinstance(hit_count, bool) and hit_count >= 0:
            metadata["hit_count"] = hit_count
        if tool is not None:
            metadata["tool"] = safe_code(tool)
        if isinstance(subquestion, str) and subquestion.strip():
            metadata["subquestion"] = subquestion.strip()[:200]
        self.emit(RunEvent(kind="search", outcome=outcome, stage=stage, operation=safe_code(tool) if tool else None, metadata=metadata))

    @_guarded
    def source_retrieve(
        self,
        outcome: str,
        *,
        query: str | None = None,
        source_count: int | None = None,
        tool: str | None = None,
        stage: str | None = "gather",
    ) -> None:
        metadata: dict[str, Any] = {}
        if isinstance(query, str) and query.strip():
            metadata["query"] = query.strip()[:200]
        if isinstance(source_count, int) and not isinstance(source_count, bool) and source_count >= 0:
            metadata["source_count"] = source_count
        if tool is not None:
            metadata["tool"] = safe_code(tool)
        self.emit(
            RunEvent(
                kind="source_retrieve",
                outcome=outcome,
                stage=stage,
                operation=safe_code(tool) if tool else None,
                metadata=metadata,
            )
        )

    @_guarded
    def evidence_extract(
        self,
        outcome: str,
        *,
        span_count: int | None = None,
        tool: str | None = None,
        stage: str | None = "gather",
    ) -> None:
        metadata: dict[str, Any] = {}
        if isinstance(span_count, int) and not isinstance(span_count, bool) and span_count >= 0:
            metadata["span_count"] = span_count
        if tool is not None:
            metadata["tool"] = safe_code(tool)
        self.emit(
            RunEvent(
                kind="evidence_extract",
                outcome=outcome,
                stage=stage,
                operation=safe_code(tool) if tool else None,
                metadata=metadata,
            )
        )

    @_guarded
    def hypothesis_event(
        self,
        outcome: str,
        *,
        hypothesis_id: str | None = None,
        subquestion: str | None = None,
        stage: str | None = "hypothesize",
    ) -> None:
        metadata: dict[str, Any] = {}
        if isinstance(hypothesis_id, str) and hypothesis_id:
            metadata["hypothesis_id"] = safe_code(hypothesis_id)
        del subquestion
        self.emit(RunEvent(kind="hypothesis", outcome=outcome, stage=stage, metadata=metadata))

    @_guarded
    def experiment_queue(
        self,
        outcome: str,
        *,
        reason: str | None = None,
        stage: str | None = "experiments",
        count: int | None = None,
    ) -> None:
        """Record that specs are queued or blocked — never implies a live run from artifacts."""
        metadata: dict[str, Any] = {"execution_implied": False}
        if isinstance(reason, str) and reason:
            metadata["blocker"] = safe_code(reason)
        if isinstance(count, int) and not isinstance(count, bool) and count >= 0:
            metadata["spec_count"] = count
        self.emit(RunEvent(kind="experiment_queue", outcome=outcome, stage=stage, metadata=metadata))

    @_guarded
    def experiment_progress(
        self,
        outcome: str,
        *,
        stage: str | None = "experiments",
        detail: str | None = None,
    ) -> None:
        metadata: dict[str, Any] = {}
        if isinstance(detail, str) and detail.strip():
            metadata["detail"] = detail.strip()[:200]
        self.emit(RunEvent(kind="experiment_progress", outcome=outcome, stage=stage, metadata=metadata))

    @_guarded
    def token_burn(
        self,
        tokens: dict[str, int],
        *,
        stage: str | None = None,
        operation: str | None = None,
        role: str | None = None,
        spend_usd: str | None = None,
    ) -> None:
        metadata: dict[str, Any] = {
            key: value
            for key, value in tokens.items()
            if key in {"input_tokens", "output_tokens", "total_tokens"} and isinstance(value, int) and not isinstance(value, bool)
        }
        if role is not None:
            metadata["role"] = safe_code(role)
        if isinstance(spend_usd, str) and spend_usd:
            metadata["spend_usd"] = spend_usd
        if not metadata:
            return
        self.emit(RunEvent(kind="token_burn", outcome="recorded", stage=stage, operation=operation, metadata=metadata))

    def live_op_from_tool(
        self,
        tool: str,
        *,
        outcome: str,
        arguments: dict[str, Any] | None = None,
        result: Any = None,
    ) -> None:
        """Map common literature tools onto research-ops events."""
        args = arguments if isinstance(arguments, dict) else {}
        query = args.get("query") if isinstance(args.get("query"), str) else args.get("question") if isinstance(args.get("question"), str) else None
        hit_count = _count_hits(result)
        if tool in {"search_papers", "search_arxiv", "search_openalex", "federated_scholarly_search"}:
            search_outcome = "failed" if outcome == "failed" else ("denied" if outcome == "denied" else ("empty" if hit_count == 0 else "completed"))
            if search_outcome == "denied":
                search_outcome = "failed"
            self.search(search_outcome, query=query, hit_count=hit_count, tool=tool)
            return
        if tool in {"retrieve_evidence", "resolve_doi"}:
            retrieve_outcome = "denied" if outcome == "denied" else ("failed" if outcome != "succeeded" else "completed")
            self.source_retrieve(retrieve_outcome, query=query, source_count=hit_count, tool=tool)
            if retrieve_outcome == "completed":
                extract_outcome = "empty" if hit_count == 0 else "completed"
                self.evidence_extract(extract_outcome, span_count=hit_count, tool=tool)
            return
        if tool == "query_research_graph":
            extract_outcome = "failed" if outcome != "succeeded" else ("empty" if hit_count == 0 else "completed")
            self.evidence_extract(extract_outcome, span_count=hit_count, tool=tool)

    def observe_provider(self, provider: Any, *, role: str | None = None) -> None:
        """Make ``provider`` report every call here. ``role`` is recorded only when the caller knows it."""
        if not hasattr(provider, "observer"):
            raise TypeError("provider does not accept an observer")
        provider.observer = _ProviderObserver(self, role)


class _ProviderObserver:
    def __init__(self, recorder: RunEventRecorder, role: str | None) -> None:
        self.recorder = recorder
        self.role = role

    def model_call(self, call: Any, *, latency_ms: float | None = None, permission: dict[str, Any] | None = None) -> None:
        self.recorder.model_call(call, latency_ms=latency_ms, permission=permission, role=self.role)


def _count_hits(result: Any) -> int:
    if result is None:
        return 0
    if isinstance(result, list):
        return len(result)
    if isinstance(result, dict):
        for key in ("hits", "results", "documents", "passages", "items", "papers", "evidence"):
            value = result.get(key)
            if isinstance(value, list):
                return len(value)
        if "count" in result and isinstance(result["count"], int) and not isinstance(result["count"], bool):
            return max(0, result["count"])
    return 0


def _permission_summary(permission: Any) -> dict[str, Any]:
    if not isinstance(permission, dict):
        return {}
    return {key: safe_code(permission.get(key)) for key in _PERMISSION_FIELDS if isinstance(permission.get(key), str)}


def _terminal_category(lifecycle: str, stop_reason: str) -> str:
    if stop_reason == "persistence_unavailable":
        return "persistence"
    if stop_reason == "awaiting_approval" or lifecycle == "rejected":
        return "approval"
    if stop_reason == "permission_denied":
        return "permission_denied"
    if stop_reason in _BUDGET_STOPS:
        return "budget"
    return "workflow"
