"""Typed, redacted run events (OB-01).

A ``RunEvent`` says what happened at one point of a run: its ``kind``, its
``outcome``, the ``stage`` or ``operation`` it belongs to, non-sensitive
``metadata``, references to stored artifacts (id and digest, never bytes) and,
when the run stops or is refused, a structured ``StopReason``. The event id,
run id, sequence and timestamp are assigned by the store that persists it
(``research_run_events``).

Metadata is limited to JSON scalars, short lists and shallow objects with
snake_case keys. Before validation every string has known credential values
replaced (``credentials.redaction``) and any credential- or connection-shaped
text replaced with ``<redacted>``; secret-named fields are dropped and
counted. Builders put identities, counts, codes and fingerprints here and
never prompts, model responses, documents, credential values or exception
text. Nothing is estimated: a field that was not reported is left out.

Budget events: ``BudgetEvent`` records the reservations, reconciliations,
denials and exhaustion that ``budget.manager.BudgetManager`` emits through
``RunEventRecorder.budget``; nothing here enforces a budget. The resources
mirror ``config.workspace.Budgets``. A ledger entry carries every resource in
``amounts`` (counts as integers, spend as a decimal string in USD); token
amounts come from ``providers.Usage`` when reported, otherwise from the
reservation, and spend only from the user's price table. A run's budget can be
rebuilt from these events.

Routing events record which provider and model a role was routed to, every
fallback or escalation with its reason, and candidates skipped as ineligible.
"""

from __future__ import annotations

import math
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from credentials.redaction import REDACTED, redact_text

EVENT_SCHEMA = "arc.event.v1"
EventKind = Literal[
    "stage",
    "model_call",
    "tool_call",
    "budget",
    "check",
    "decision",
    "approval",
    "refusal",
    "error",
    "cancellation",
    "terminal",
    "artifact",
    "routing",
                                               
    "search",
    "source_retrieve",
    "evidence_extract",
    "hypothesis",
    "experiment_queue",
    "experiment_progress",
    "token_burn",
]
OUTCOMES: dict[str, frozenset[str]] = {
    "routing": frozenset({"selected", "fallback", "escalated", "skipped", "failed"}),
    "stage": frozenset({"started", "completed", "failed"}),
    "model_call": frozenset({"succeeded", "failed"}),
    "tool_call": frozenset({"succeeded", "failed", "denied"}),
    "budget": frozenset({"reserved", "reconciled", "denied", "exhausted"}),
    "check": frozenset({"passed", "failed"}),
    "decision": frozenset({"recorded", "unavailable"}),
    "approval": frozenset({"requested", "approved", "rejected"}),
    "refusal": frozenset({"refused"}),
    "error": frozenset({"failed"}),
    "cancellation": frozenset({"cancelled"}),
    "terminal": frozenset({"completed", "limited", "failed", "rejected", "paused", "interrupted"}),
    "artifact": frozenset({"stored"}),
    "search": frozenset({"started", "completed", "empty", "failed"}),
    "source_retrieve": frozenset({"started", "completed", "failed", "denied"}),
    "evidence_extract": frozenset({"completed", "empty", "failed"}),
    "hypothesis": frozenset({"proposed", "revised", "rejected"}),
    # queued/blocked only — never claim a live experiment from a static artifact
    "experiment_queue": frozenset({"queued", "blocked"}),
    "experiment_progress": frozenset({"started", "progressed", "completed", "failed"}),
    "token_burn": frozenset({"recorded"}),
}
StopCategory = Literal[
    "permission_denied",
    "credential_unavailable",
    "provider_failure",
    "schema_failure",
    "tool_failure",
    "budget",
    "approval",
    "cancelled",
    "persistence",
    "workflow",
]
BudgetResource = Literal[
    "spend_usd",
    "model_calls",
    "input_tokens",
    "output_tokens",
    "capability_calls",
    "retries",
    "wall_clock_seconds",
    "concurrent_operations",
    "context_tokens",
    "pricing",
]
CODE_PATTERN = r"^[a-z][a-z0-9_.:-]{0,63}$"
_KEY = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_SECRET_FIELDS = frozenset(
    {
        "api_key",
        "apikey",
        "token",
        "password",
        "secret",
        "authorization",
        "database_url",
        "openai_api_key",
        "credential",
        "credential_value",
        "pdf_path",
        "file_path",
        "local_path",
    }
)
_SECRET_MARKERS = ("sk-", "postgresql://", "postgresql+", "postgres://", "bearer ")
MAX_TEXT = 200
MAX_ITEMS = 32
MAX_DEPTH = 3


def sanitize_metadata(value: Any) -> dict[str, Any]:
    """A redacted copy of ``value``. Raises ``ValueError`` for a shape events do not carry."""
    if not isinstance(value, dict):
        raise ValueError("event metadata must be an object")
    return _clean_object(value, 1)


def safe_code(text: Any, *, fallback: str = "unspecified") -> str:
    """A code from a fixed vocabulary string, e.g. a graph error constant. Free text never passes through."""
    if not isinstance(text, str):
        return fallback
    code = re.sub(r"[^a-z0-9]+", "_", text.strip().lower()).strip("_")[:64]
    return code if code and re.fullmatch(CODE_PATTERN, code) else fallback


def _clean_object(value: dict[Any, Any], depth: int) -> dict[str, Any]:
    if depth > MAX_DEPTH:
        raise ValueError("event metadata is nested too deeply")
    cleaned: dict[str, Any] = {}
    dropped = 0
    for key, item in value.items():
        if not isinstance(key, str) or _KEY.fullmatch(key) is None:
            raise ValueError("event metadata keys are snake_case identifiers")
        if key in _SECRET_FIELDS or key.endswith("_path"):
            dropped += 1
            continue
        cleaned[key] = _clean_value(item, depth)
    if dropped:
        cleaned["redacted_fields"] = cleaned.get("redacted_fields", 0) + dropped
    return cleaned


def _clean_value(value: Any, depth: int) -> Any:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("event metadata numbers are finite")
        return value
    if isinstance(value, str):
        return _clean_text(value)
    if isinstance(value, (list, tuple)):
        if len(value) > MAX_ITEMS:
            raise ValueError("event metadata lists are short")
        return [_clean_value(item, depth + 1) for item in value]
    if isinstance(value, dict):
        return _clean_object(value, depth + 1)
    raise ValueError("event metadata values are JSON scalars, lists or objects")


def _clean_text(text: str) -> str:
    redacted = redact_text(text)
    lowered = redacted.lower()
    if any(marker in lowered for marker in _SECRET_MARKERS):
        return REDACTED
    return redacted if len(redacted) <= MAX_TEXT else redacted[: MAX_TEXT - 1] + "\u2026"


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ArtifactReference(_Model):
    """A stored artifact named by its metadata id and content digest."""

    artifact_id: str | None = Field(default=None, pattern=r"^artifact-[a-f0-9]{32}$")
    digest: str = Field(pattern=r"^[0-9a-f]{64}$")


class StopReason(_Model):
    """Why a run, stage or call stopped. ``details`` follows the metadata rules."""

    code: str = Field(pattern=CODE_PATTERN)
    category: StopCategory
    details: dict[str, Any] = Field(default_factory=dict)

    @field_validator("details", mode="before")
    @classmethod
    def _details(cls, value: Any) -> dict[str, Any]:
        return sanitize_metadata(value if value is not None else {})


class RunEvent(_Model):
    kind: EventKind
    outcome: str
    stage: str | None = Field(default=None, pattern=CODE_PATTERN)
    operation: str | None = Field(default=None, pattern=CODE_PATTERN)
    metadata: dict[str, Any] = Field(default_factory=dict)
    artifacts: list[ArtifactReference] = Field(default_factory=list, max_length=MAX_ITEMS)
    stop_reason: StopReason | None = None

    @field_validator("metadata", mode="before")
    @classmethod
    def _metadata(cls, value: Any) -> dict[str, Any]:
        return sanitize_metadata(value if value is not None else {})

    @model_validator(mode="after")
    def _outcome(self) -> RunEvent:
        if self.outcome not in OUTCOMES[self.kind]:
            raise ValueError(f"outcome is not one of {sorted(OUTCOMES[self.kind])} for {self.kind} events")
        return self

    def payload(self) -> dict[str, Any]:
        """The JSON body stored in ``research_run_events.payload``."""
        return {"schema": EVENT_SCHEMA, **self.model_dump(mode="json")}


class BudgetEvent(_Model):
    """One budget accounting step: what the enforcer reserved, charged, refused or found exhausted.

    ``amounts`` is a ledger entry over every resource; ``details`` adds identities,
    the pricing fingerprint and the charging basis. ``code`` overrides the stop
    code of a denial or exhaustion (for example ``deadline_exceeded``).
    """

    outcome: Literal["reserved", "reconciled", "denied", "exhausted"]
    resource: BudgetResource | None = None
    amount: float | int | None = Field(default=None, ge=0)
    limit: float | int | None = Field(default=None, ge=0)
    remaining: float | int | None = Field(default=None, ge=0)
    reservation_id: str | None = Field(default=None, pattern=CODE_PATTERN)
    stage: str | None = Field(default=None, pattern=CODE_PATTERN)
    operation: str | None = Field(default=None, pattern=CODE_PATTERN)
    code: str | None = Field(default=None, pattern=CODE_PATTERN)
    amounts: dict[str, int | str] | None = None
    details: dict[str, Any] | None = None

    @field_validator("amounts")
    @classmethod
    def _amounts(cls, value: dict[str, int | str] | None) -> dict[str, int | str] | None:
        if value is None:
            return None
        for key, item in value.items():
            if _KEY.fullmatch(key) is None:
                raise ValueError("budget amounts are keyed by resource")
            if isinstance(item, bool) or (isinstance(item, int) and item < 0):
                raise ValueError("budget counts are non-negative integers")
            if isinstance(item, str) and re.fullmatch(r"[0-9]+(\.[0-9]+)?", item) is None:
                raise ValueError("budget money amounts are non-negative decimal strings")
        return value

    def event(self) -> RunEvent:
        metadata: dict[str, Any] = dict(self.details or {})
        metadata.update(
            {
                key: value
                for key, value in {
                    "resource": self.resource,
                    "amount": self.amount,
                    "limit": self.limit,
                    "remaining": self.remaining,
                    "reservation_id": self.reservation_id,
                    "amounts": self.amounts,
                }.items()
                if value is not None
            }
        )
        stop = None
        if self.outcome in {"denied", "exhausted"}:
            details = {"resource": self.resource} if self.resource is not None else {}
            stop = StopReason(code=self.code or f"budget_{self.outcome}", category="budget", details=details)
        return RunEvent(
            kind="budget",
            outcome=self.outcome,
            stage=self.stage,
            operation=self.operation,
            metadata=metadata,
            stop_reason=stop,
        )
