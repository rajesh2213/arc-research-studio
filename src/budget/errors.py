"""Typed refusals raised before an operation runs."""

from __future__ import annotations

from typing import Any

REFUSAL_CODES = frozenset(
    {
        "budget_exhausted",
        "deadline_exceeded",
        "concurrency_limit",
        "pricing_unavailable",
        "context_exceeded",
        "context_unknown",
        "ledger_unavailable",
    }
)
# Refusals that end the run's budget: nothing else may be reserved afterwards.
TERMINAL_CODES = frozenset({"budget_exhausted", "deadline_exceeded"})


class BudgetRefused(Exception):
    """An operation was refused before it started. Names resources and amounts, never request content.

    ``resource`` is the limit involved (for example ``spend_usd`` or ``model_calls``);
    ``limit``, ``consumed`` and ``requested`` are JSON values (money as decimal strings).
    """

    def __init__(
        self,
        code: str,
        message: str,
        *,
        resource: str | None = None,
        limit: Any = None,
        consumed: Any = None,
        requested: Any = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        if code not in REFUSAL_CODES:
            raise ValueError(f"unknown refusal code {code!r}")
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.resource = resource
        self.limit = limit
        self.consumed = consumed
        self.requested = requested
        self.extra = dict(details or {})

    @property
    def terminal(self) -> bool:
        return self.code in TERMINAL_CODES

    def details(self) -> dict[str, Any]:
        body = {
            key: value
            for key, value in (
                ("code", self.code),
                ("resource", self.resource),
                ("limit", self.limit),
                ("consumed", self.consumed),
                ("requested", self.requested),
            )
            if value is not None
        }
        return {**body, **self.extra}
