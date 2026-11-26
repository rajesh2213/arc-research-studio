"""Uniform capability invocation envelope (CP-03).

Every built-in capability call returns this envelope. A manifest, an installed
package or a passing import does not make a capability eligible: permission and
execution-class checks run before the handler. Resource limits declared on the
manifest are enforced here (BG-04). The experiment execution budget stays zero
and is not raised by this module.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any, Callable

from persistence.repository import canonical_fingerprint

FAILURE_CLASSES = frozenset(
    {
        "invalid_input",
        "refused",
        "unavailable",
        "timeout",
        "resource_limit",
        "budget",
        "tool_failure",
    }
)

Handler = Callable[[Any], Any]


@dataclass(frozen=True)
class InvocationEnvelope:
    """Typed result of one capability call. ``ok`` is true only when a result was produced."""

    ok: bool
    capability_id: str
    capability_version: str | None
    failure_class: str | None
    input_fingerprint: str | None
    output_fingerprint: str | None
    duration_ms: float
    result: Any
    error: str | None
    details: dict[str, Any]

    def as_body(self) -> dict[str, Any]:
        body = {
            "ok": self.ok,
            "capability_id": self.capability_id,
            "capability_version": self.capability_version,
            "failure_class": self.failure_class,
            "input_fingerprint": self.input_fingerprint,
            "output_fingerprint": self.output_fingerprint,
            "duration_ms": round(self.duration_ms, 3),
            "result": self.result,
            "error": self.error,
            "details": dict(self.details),
        }
        if self.failure_class is not None and self.failure_class not in FAILURE_CLASSES:
            raise ValueError(f"unknown failure class {self.failure_class}")
        return body


@dataclass(frozen=True)
class BoundCapability:
    """One callable plus the declarative limits used to gate it. Limits are enforced, not estimates alone."""

    capability_id: str
    version: str
    handler: Handler
    capability_class: str
    execution_class: str = "in_process_registered"
    max_seconds_per_call: float | None = None
    max_input_bytes: int | None = None
    max_output_bytes: int | None = None
    enabled: bool = True


class CapabilityInvoker:
    """Invoke a bound capability through the CP-03 envelope with BG-04 size and time checks."""

    def __init__(
        self,
        *,
        authorizer: Any = None,
        events: Any = None,
        budget: Any = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.authorizer = authorizer
        self.events = events
        self.budget = budget
        self._clock = clock or time.perf_counter

    def invoke(self, bound: BoundCapability, payload: Any) -> InvocationEnvelope:
        started = self._clock()
        observed: dict[str, Any] = {}
        envelope = self._invoke(bound, payload, observed, started)
        if self.events is not None:
            self._report(envelope, observed)
        return envelope

    def _invoke(
        self,
        bound: BoundCapability,
        payload: Any,
        observed: dict[str, Any],
        started: float,
    ) -> InvocationEnvelope:
        if not bound.enabled:
            return self._fail(bound, started, "refused", "the capability is not enabled in this workspace", observed)

        if self.authorizer is not None:
            decision = self.authorizer.check_capability(bound.capability_class)
            if not decision.allowed:
                observed["permission"] = decision.describe()
                return self._fail(
                    bound,
                    started,
                    "refused",
                    "permission denied for this capability class",
                    observed,
                    details={"permission": decision.describe()},
                )
            execution = getattr(self.authorizer, "check_execution", None)
            if callable(execution):
                exec_decision = execution(bound.execution_class)
                if not getattr(exec_decision, "allowed", True):
                    observed["permission"] = exec_decision.describe()
                    return self._fail(
                        bound,
                        started,
                        "refused",
                        "the execution class is not authorised",
                        observed,
                        details={"permission": exec_decision.describe()},
                    )

        try:
            raw_input = _encode(payload)
        except (TypeError, ValueError):
            return self._fail(bound, started, "invalid_input", "the input cannot be encoded", observed)

        if bound.max_input_bytes is not None and len(raw_input) > bound.max_input_bytes:
            return self._fail(
                bound,
                started,
                "resource_limit",
                "the input exceeds the capability size limit",
                observed,
                details={"limit": "max_input_bytes", "max_bytes": bound.max_input_bytes, "size_bytes": len(raw_input)},
            )

        input_fingerprint = canonical_fingerprint(payload if _jsonable(payload) else {"bytes": len(raw_input)})
        observed["input_fingerprint"] = input_fingerprint

        reservation = None
        if self.budget is not None:
            from budget.errors import BudgetRefused

            try:
                reservation = self.budget.admit_capability_call(bound.capability_id, bound.capability_class)
            except BudgetRefused as exc:
                return self._fail(
                    bound,
                    started,
                    "budget",
                    "the run budget refused this capability call",
                    observed,
                    details=exc.details(),
                )

        failure_code: str | None = None
        try:
            result = bound.handler(payload)
        except TimeoutError:
            failure_code = "timeout"
            return self._fail(bound, started, "timeout", "the capability exceeded its time limit", observed)
        except Exception as exc:
            code = getattr(exc, "code", None) or getattr(exc, "reason", None)
            if code in {"authorization_missing", "denied", "explicit_denial"} or type(exc).__name__ == "ComputationUnauthorized":
                failure_code = "refused"
                return self._fail(
                    bound,
                    started,
                    "refused",
                    "execution was refused before the capability ran",
                    observed,
                    details={"reason": str(code or "refused")},
                )
            failure_code = "tool_failure"
            return self._fail(bound, started, "tool_failure", "the capability failed during execution", observed)
        finally:
            if reservation is not None:
                reservation.settle(error_code=failure_code)

        duration = (self._clock() - started) * 1000.0
        if bound.max_seconds_per_call is not None and duration > bound.max_seconds_per_call * 1000.0:
            return self._fail(
                bound,
                started,
                "timeout",
                "the capability exceeded its time limit",
                observed,
                details={"limit": "max_seconds_per_call", "max_seconds": bound.max_seconds_per_call, "duration_ms": round(duration, 3)},
            )

        try:
            raw_output = _encode(result)
        except (TypeError, ValueError):
            return self._fail(bound, started, "tool_failure", "the capability returned a non-encodable result", observed)

        if bound.max_output_bytes is not None and len(raw_output) > bound.max_output_bytes:
            return self._fail(
                bound,
                started,
                "resource_limit",
                "the output exceeds the capability size limit",
                observed,
                details={"limit": "max_output_bytes", "max_bytes": bound.max_output_bytes, "size_bytes": len(raw_output)},
            )

        output_fingerprint = canonical_fingerprint(result if _jsonable(result) else {"bytes": len(raw_output)})
        observed["output_fingerprint"] = output_fingerprint
        return InvocationEnvelope(
            ok=True,
            capability_id=bound.capability_id,
            capability_version=bound.version,
            failure_class=None,
            input_fingerprint=input_fingerprint,
            output_fingerprint=output_fingerprint,
            duration_ms=duration,
            result=result,
            error=None,
            details={},
        )

    def _fail(
        self,
        bound: BoundCapability,
        started: float,
        failure_class: str,
        message: str,
        observed: dict[str, Any],
        *,
        details: dict[str, Any] | None = None,
    ) -> InvocationEnvelope:
        observed["error_code"] = failure_class
        return InvocationEnvelope(
            ok=False,
            capability_id=bound.capability_id,
            capability_version=bound.version,
            failure_class=failure_class,
            input_fingerprint=observed.get("input_fingerprint"),
            output_fingerprint=None,
            duration_ms=(self._clock() - started) * 1000.0,
            result=None,
            error=message,
            details=dict(details or {}),
        )

    def _report(self, envelope: InvocationEnvelope, observed: dict[str, Any]) -> None:
        outcome = "succeeded" if envelope.ok else ("denied" if envelope.failure_class == "refused" else "failed")
        try:
            self.events.tool_call(
                envelope.capability_id,
                outcome=outcome,
                duration_ms=envelope.duration_ms,
                error_code=envelope.failure_class,
                capability=envelope.capability_id,
                input_fingerprint=envelope.input_fingerprint,
                output_fingerprint=envelope.output_fingerprint,
                permission=observed.get("permission"),
            )
        except Exception:
            return


def bound_from_manifest(manifest: Any, handler: Handler, *, enabled: bool = True) -> BoundCapability:
    """Build a BoundCapability from a validated CapabilityManifest."""
    resources = manifest.resources
    return BoundCapability(
        capability_id=manifest.id,
        version=manifest.version,
        handler=handler,
        capability_class=manifest.capability_class,
        execution_class=manifest.execution.execution_class,
        max_seconds_per_call=resources.max_seconds_per_call,
        max_input_bytes=resources.max_input_bytes,
        max_output_bytes=resources.max_output_bytes,
        enabled=enabled,
    )


def _encode(value: Any) -> bytes:
    if isinstance(value, (bytes, bytearray)):
        return bytes(value)
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, default=str).encode("utf-8")


def _jsonable(value: Any) -> bool:
    try:
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError):
        return False
    return True
