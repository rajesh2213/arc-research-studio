"""ARC's model-provider contract.

A provider answers one structured request: a Pydantic schema and the input the
research graph already builds (a dict with ``instructions`` plus context, a
string, or a list of chat messages). The graph keeps calling
``provider.with_structured_output(Schema).invoke(value)`` and receives a
validated ``Schema`` instance.

Every call, successful or not, is appended to ``provider.calls`` as a
``ModelCall`` with the model identity, the usage the server reported (or
``unavailable``), the model id the server reported, and an error code on
failure. Nothing here routes, retries or falls back (``providers.routing``
does); prices and budgets are applied by the attached budget gate.

Authorisation: a provider may hold an ``authorizer`` (``permissions.PermissionAuthorizer``
or anything with its ``authorize_model_call(identity, value)``). It is asked
before every call; a refusal fails the call with ``permission_denied`` and
nothing is sent. A provider with ``requires_authorization`` and no authorizer
refuses every call.

Observation: a provider may hold an ``observer`` (``observability`` attaches
one with ``RunEventRecorder.observe_provider``). It is told about every
recorded call with the call's latency and, for a refusal, the permission
decision. It never sees the request or the response. ``provider.calls`` is an
in-memory list, not a persisted log.

Budget: a provider may hold a ``budget`` (``budget.manager.BudgetManager`` or
anything with its ``admit_model_call``). After authorisation and before
``_complete`` it reserves the call's worst case; a refusal fails the call with
the refusal's code (``budget_exhausted``, ``deadline_exceeded``,
``concurrency_limit``, ``pricing_unavailable``, ``context_exceeded``,
``context_unknown``, ``ledger_unavailable``) and nothing is sent. Whatever
happens after admission, the reservation is settled exactly once with the
usage the server reported. Permission is always checked first: a budget never
authorises a call and a grant never bypasses the budget.

A ``CallContext`` (given by ``providers.routing``) names the role, the attempt
and why this model was chosen; it is recorded on the call with the budget
fields, never the request.
"""

from __future__ import annotations

import json
import logging
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Generic, Literal, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

logger = logging.getLogger(__name__)
SchemaT = TypeVar("SchemaT", bound=BaseModel)
Locality = Literal["local", "remote"]

ERROR_CODES = frozenset(
    {
        "invalid_input",
        "timeout",
        "connection",
        "authentication",
        "not_found",
        "rate_limited",
        "bad_request",
        "server_error",
        "http_error",
        "malformed_response",
        "empty_output",
        "truncated",
        "refused",
        "malformed_output",
        "schema_mismatch",
        "script_exhausted",
        "permission_denied",
        "credential_unavailable",
        "unexpected_error",
        "budget_exhausted",
        "deadline_exceeded",
        "concurrency_limit",
        "pricing_unavailable",
        "context_exceeded",
        "context_unknown",
        "ledger_unavailable",
        "routing_failed",
    }
)
_FENCE = re.compile(r"^```(?:json)?\s*\n(.*)\n```$", re.DOTALL)


@dataclass(frozen=True)
class ModelIdentity:
    """Which model answered. ``context_length`` is None when it was not configured or reported."""

    provider: str
    kind: str
    model: str
    locality: Locality
    context_length: int | None = None

    def __post_init__(self) -> None:
        if self.locality not in ("local", "remote"):
            raise ValueError("locality must be local or remote")
        if self.context_length is not None and (isinstance(self.context_length, bool) or self.context_length < 1):
            raise ValueError("context_length must be a positive integer or None")

    @property
    def label(self) -> str:
        return f"{self.provider}/{self.model}"

    def describe(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "kind": self.kind,
            "model": self.model,
            "locality": self.locality,
            "context_length": self.context_length,
        }


@dataclass(frozen=True)
class Usage:
    """Token counts as reported. ``unavailable`` means none were reported; counts are never estimated."""

    status: Literal["reported", "unavailable"]
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None

    def __post_init__(self) -> None:
        counts = (self.input_tokens, self.output_tokens, self.total_tokens)
        if any(value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 0) for value in counts):
            raise ValueError("token counts must be non-negative integers or None")
        if self.status == "unavailable" and any(value is not None for value in counts):
            raise ValueError("unavailable usage carries no counts")
        if self.status == "reported" and all(value is None for value in counts):
            raise ValueError("reported usage needs at least one count")

    @classmethod
    def unavailable(cls) -> Usage:
        return cls("unavailable")

    @classmethod
    def from_counts(cls, input_tokens: Any, output_tokens: Any, total_tokens: Any = None) -> Usage:
        """Reported usage from raw counts; anything that is not a non-negative integer is dropped."""

        def count(value: Any) -> int | None:
            return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None

        counts = (count(input_tokens), count(output_tokens), count(total_tokens))
        if all(value is None for value in counts):
            return cls.unavailable()
        return cls("reported", *counts)

    def describe(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
        }


class ProviderError(Exception):
    """A failed model call. The message never contains a credential, a prompt or response text."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        identity: ModelIdentity | None = None,
        usage: Usage | None = None,
        status_code: int | None = None,
        response_model: str | None = None,
        permission: dict[str, Any] | None = None,
        budget: dict[str, Any] | None = None,
    ) -> None:
        if code not in ERROR_CODES:
            raise ValueError(f"unknown provider error code {code!r}")
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.identity = identity
        self.usage = usage if usage is not None else Usage.unavailable()
        self.status_code = status_code
        self.response_model = response_model
        self.permission = permission
        self.budget = budget


@dataclass(frozen=True)
class CallContext:
    """Why a call is made: its role, attempt number and routing reason, plus the configured limits of the target."""

    role: str | None = None
    attempt: int = 1
    reason: str = "primary"
    source: str | None = None
    failed_model: str | None = None
    context_length: int | None = None

    def describe(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "attempt": self.attempt,
            "route_reason": self.reason,
            "route_source": self.source,
            "failed_model": self.failed_model,
        }


@dataclass(frozen=True)
class ModelCall:
    """One call as later event logging and budgeting need it."""

    identity: ModelIdentity
    schema: str
    status: Literal["succeeded", "failed"]
    usage: Usage
    response_model: str | None = None
    error_code: str | None = None
    route: dict[str, Any] | None = None
    budget: dict[str, Any] | None = None

    def describe(self) -> dict[str, Any]:
        body = {
            "identity": self.identity.describe(),
            "schema": self.schema,
            "status": self.status,
            "usage": self.usage.describe(),
            "response_model": self.response_model,
            "error_code": self.error_code,
        }
        if self.route is not None:
            body["route"] = dict(self.route)
        if self.budget is not None:
            body["budget"] = dict(self.budget)
        return body


@dataclass(frozen=True)
class Completion:
    """What a provider's transport returned: content not yet validated against the schema."""

    content: Any
    usage: Usage = field(default_factory=Usage.unavailable)
    response_model: str | None = None


@dataclass(frozen=True)
class StructuredResult(Generic[SchemaT]):
    output: SchemaT
    call: ModelCall


class StructuredRunnable(Protocol[SchemaT]):
    def invoke(self, value: Any) -> SchemaT: ...


class StructuredModel(Protocol):
    """The shape the research graph calls."""

    def with_structured_output(self, schema: type[SchemaT]) -> StructuredRunnable[SchemaT]: ...


class StructuredOutput(Generic[SchemaT]):
    """``provider.with_structured_output(schema)``: one schema bound to one provider."""

    def __init__(self, provider: ModelProvider, schema: type[SchemaT]) -> None:
        self.provider = provider
        self.schema = schema

    def invoke(self, value: Any) -> SchemaT:
        return self.provider.generate(self.schema, value).output

    def invoke_with_metadata(self, value: Any) -> StructuredResult[SchemaT]:
        return self.provider.generate(self.schema, value)


class ModelCallAuthorizer(Protocol):
    def authorize_model_call(self, identity: ModelIdentity, value: Any) -> Any: ...


class ModelCallObserver(Protocol):
    def model_call(self, call: ModelCall, *, latency_ms: float | None = None, permission: dict[str, Any] | None = None) -> None: ...


class CallReservation(Protocol):
    def settle(self, usage: Any = None, *, error_code: str | None = None) -> dict[str, Any]: ...

    def describe(self) -> dict[str, Any]: ...


class ModelCallBudget(Protocol):
    def admit_model_call(self, provider: ModelProvider, schema: type[BaseModel], value: Any, context: CallContext | None = None) -> CallReservation: ...


class ModelProvider(ABC):
    """Base for providers. Subclasses implement ``_complete``; authorisation, budget, validation and call records live here."""

    requires_authorization = False

    def __init__(
        self,
        identity: ModelIdentity,
        *,
        authorizer: ModelCallAuthorizer | None = None,
        observer: ModelCallObserver | None = None,
        budget: ModelCallBudget | None = None,
    ) -> None:
        if authorizer is not None and not callable(getattr(authorizer, "authorize_model_call", None)):
            raise TypeError("authorizer must provide authorize_model_call(identity, value)")
        self.identity = identity
        self.authorizer = authorizer
        self.observer = observer
        self.budget = budget
        self.calls: list[ModelCall] = []

    @property
    def budget(self) -> ModelCallBudget | None:
        return getattr(self, "_budget", None)

    @budget.setter
    def budget(self, value: ModelCallBudget | None) -> None:
        if value is not None and not callable(getattr(value, "admit_model_call", None)):
            raise TypeError("budget must provide admit_model_call(provider, schema, value, context)")
        self._budget = value

    @property
    def model_name(self) -> str:
        return self.identity.model

    @property
    def adapter_implements(self) -> frozenset[str]:
        """Capabilities this adapter path actually implements. Subclasses declare honestly; never inferred from model names."""
        from providers.capabilities import adapter_implements

        return frozenset(adapter_implements(self.identity.kind))

    @property
    def output_token_limit(self) -> int | None:
        """The output-token limit sent with every request, or None when the provider sends none."""
        return None

    def with_structured_output(self, schema: type[SchemaT]) -> StructuredOutput[SchemaT]:
        if not (isinstance(schema, type) and issubclass(schema, BaseModel)):
            raise TypeError("schema must be a Pydantic model class")
        return StructuredOutput(self, schema)

    def generate(self, schema: type[SchemaT], value: Any, *, context: CallContext | None = None) -> StructuredResult[SchemaT]:
        """Run one call and validate its output. Raises ``ProviderError``; the call is recorded either way."""
        started = time.perf_counter()
        route = context.describe() if context is not None else None
        refusal = self._refusal(value)
        if refusal is not None:
            self._record(schema, "failed", Usage.unavailable(), None, "permission_denied", started=started, permission=refusal[1], route=route)
            raise ProviderError("permission_denied", refusal[0], identity=self.identity, permission=refusal[1])
        reservation = None
        gate = getattr(self, "_budget", None)
        if gate is not None:
            from budget.errors import BudgetRefused

            try:
                reservation = gate.admit_model_call(self, schema, value, context)
            except BudgetRefused as exc:
                details = exc.details()
                self._record(schema, "failed", Usage.unavailable(), None, exc.code, started=started, route=route, budget={"refusal": details})
                raise ProviderError(exc.code, exc.message, identity=self.identity, budget=details) from None
        settled = False

        def settle(usage: Usage | None, error_code: str | None) -> dict[str, Any] | None:
            nonlocal settled
            if reservation is None:
                return None
            settled = True
            reservation.settle(usage, error_code=error_code)
            return reservation.describe()

        try:
            try:
                completion = self._complete(schema, value)
            except ProviderError as exc:
                budget = settle(exc.usage, exc.code)
                self._record(schema, "failed", exc.usage, exc.response_model, exc.code, started=started, route=route, budget=budget)
                raise
            except Exception:
                budget = settle(None, "unexpected_error")
                self._record(schema, "failed", Usage.unavailable(), None, "unexpected_error", started=started, route=route, budget=budget)
                raise
            output, failure = _validated(schema, completion.content)
            budget = settle(completion.usage, failure[0] if failure is not None else None)
            if failure is not None:
                self._record(schema, "failed", completion.usage, completion.response_model, failure[0], started=started, route=route, budget=budget)
                raise ProviderError(
                    failure[0],
                    failure[1],
                    identity=self.identity,
                    usage=completion.usage,
                    response_model=completion.response_model,
                )
            assert output is not None
            call = self._record(schema, "succeeded", completion.usage, completion.response_model, None, started=started, route=route, budget=budget)
            return StructuredResult(output=output, call=call)
        finally:
            if reservation is not None and not settled:
                reservation.settle(None, error_code="unexpected_error")

    def _refusal(self, value: Any) -> tuple[str, dict[str, Any]] | None:
        if self.authorizer is None:
            if not self.requires_authorization:
                return None
            message = "no permission policy is attached; every request is denied"
            return message, {
                "action": "model_call",
                "target": self.identity.provider,
                "allowed": False,
                "reason": "no_policy",
                "scope": None,
                "data_classes": [],
                "message": message,
                "required_grant": None,
            }
        decision = self.authorizer.authorize_model_call(self.identity, value)
        if getattr(decision, "allowed", False) is True:
            return None
        described = decision.describe() if callable(getattr(decision, "describe", None)) else {"allowed": False}
        return str(described.get("message") or "the call is not authorised"), described

    @property
    def last_call(self) -> ModelCall | None:
        return self.calls[-1] if self.calls else None

    @abstractmethod
    def _complete(self, schema: type[BaseModel], value: Any) -> Completion:
        """Return raw content for ``value``, or raise ``ProviderError``."""

    def _record(
        self,
        schema: type[BaseModel],
        status: Literal["succeeded", "failed"],
        usage: Usage,
        response_model: str | None,
        error_code: str | None,
        *,
        started: float | None = None,
        permission: dict[str, Any] | None = None,
        route: dict[str, Any] | None = None,
        budget: dict[str, Any] | None = None,
    ) -> ModelCall:
        call = ModelCall(
            identity=self.identity,
            schema=schema.__name__,
            status=status,
            usage=usage,
            response_model=response_model,
            error_code=error_code,
            route=route,
            budget=budget,
        )
        self.calls.append(call)
        if self.observer is not None:
            latency = None if started is None else (time.perf_counter() - started) * 1000.0
            try:
                self.observer.model_call(call, latency_ms=latency, permission=permission)
            except Exception:
                logger.warning("Model call observer failed")
        return call


def _validated(schema: type[SchemaT], content: Any) -> tuple[SchemaT | None, tuple[str, str] | None]:
    if isinstance(content, schema):
        return content, None
    if isinstance(content, str):
        text = content.strip()
        if not text:
            return None, ("empty_output", "the model returned no content")
        fenced = _FENCE.match(text)
        if fenced:
            text = fenced.group(1).strip()
        try:
            content = json.loads(text)
        except json.JSONDecodeError as exc:
            return None, ("malformed_output", f"the output is not JSON ({exc.msg} at line {exc.lineno} column {exc.colno})")
    try:
        return schema.model_validate(content), None
    except ValidationError as exc:
        fields = sorted({".".join(str(part) for part in error["loc"]) or "(root)" for error in exc.errors(include_input=False)})
        shown = ", ".join(fields[:5]) + (" and more" if len(fields) > 5 else "")
        return None, ("schema_mismatch", f"the output does not match {schema.__name__} ({len(exc.errors())} error(s) at {shown})")


def model_identity_label(model: Any) -> str:
    """The identity string the graph records for decisions."""
    identity = getattr(model, "identity", None)
    if isinstance(identity, ModelIdentity):
        return identity.label
    return str(getattr(model, "model_name", None) or type(model).__name__)
