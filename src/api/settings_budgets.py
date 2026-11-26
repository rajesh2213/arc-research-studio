"""Validated workspace budget updates and public budget/pricing views.

Pricing on the workspace file remains operator-authored and read-only through
``PUT …/settings/budgets`` — this module never mutates ``pricing``. Spend labels
distinguish estimates (from user price tables) from metered provider bills; ARC
does not fabricate ``actual_metered_cost``.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from config.workspace import Budgets, WorkspaceConfig, WorkspaceConfigError, config_record, validate_config

SpendBasis = Literal[
    "estimate_from_user_prices",
    "estimate_override",
    "unpriced_or_unknown",
    "actual_metered",
]

BUDGET_PATCH_FIELDS = (
    "max_spend_usd",
    "max_model_calls",
    "max_input_tokens",
    "max_output_tokens",
    "max_capability_calls",
    "max_retries",
    "wall_clock_seconds",
    "max_concurrent_runs",
    "max_concurrent_operations",
)


class BudgetUpdateEdit(BaseModel):
    """PATCH-shaped body for workspace run limits. Pricing is not accepted here."""

    model_config = ConfigDict(extra="forbid")

    max_spend_usd: float | None = Field(default=None, ge=0.0, le=1_000_000.0)
    max_model_calls: int | None = Field(default=None, ge=0, le=100_000)
    max_input_tokens: int | None = Field(default=None, ge=0, le=1_000_000_000)
    max_output_tokens: int | None = Field(default=None, ge=0, le=1_000_000_000)
    max_capability_calls: int | None = Field(default=None, ge=0, le=100_000)
    max_retries: int | None = Field(default=None, ge=0, le=10)
    wall_clock_seconds: int | None = Field(default=None, ge=1, le=7 * 24 * 3600)
    max_concurrent_runs: int | None = Field(default=None, ge=1, le=16)
    max_concurrent_operations: int | None = Field(default=None, ge=1, le=64)
    acknowledge_concurrency: bool = False


def replace_budgets(config: WorkspaceConfig, raw: object) -> WorkspaceConfig:
    """Apply validated budget fields. Raises ``WorkspaceConfigError`` on policy violations."""
    try:
        edit = BudgetUpdateEdit.model_validate(raw)
    except ValidationError as exc:
        raise WorkspaceConfigError(_from_validation(exc)) from exc

    provided = {key: getattr(edit, key) for key in BUDGET_PATCH_FIELDS if getattr(edit, key) is not None}
    if not provided:
        raise WorkspaceConfigError(
            [{"field": "body", "code": "empty", "message": "at least one budget field must be set"}]
        )

    current_runs = config.budgets.max_concurrent_runs
    target_runs = int(provided.get("max_concurrent_runs", current_runs))
    if target_runs > 1 and not edit.acknowledge_concurrency:
        raise WorkspaceConfigError(
            [
                {
                    "field": "acknowledge_concurrency",
                    "code": "required",
                    "message": (
                        "max_concurrent_runs above 1 is workspace-scoped parallelism; "
                        "set acknowledge_concurrency to true after reviewing capacity"
                    ),
                }
            ]
        )
    if target_runs > current_runs and not edit.acknowledge_concurrency:
        raise WorkspaceConfigError(
            [
                {
                    "field": "acknowledge_concurrency",
                    "code": "required",
                    "message": "increasing max_concurrent_runs requires acknowledge_concurrency",
                }
            ]
        )

    record = config_record(config)
    budgets: dict[str, Any] = dict(record.get("budgets") or {})
    for key, value in provided.items():
        budgets[key] = value
    record["budgets"] = budgets
    return validate_config(record)


def budgets_public(config: WorkspaceConfig) -> dict[str, Any]:
    """Budget limits for settings UI and plan review (no spend fabrication)."""
    budgets = config.budgets
    return {
        "max_spend_usd": budgets.max_spend_usd,
        "max_model_calls": budgets.max_model_calls,
        "max_input_tokens": budgets.max_input_tokens,
        "max_output_tokens": budgets.max_output_tokens,
        "max_capability_calls": budgets.max_capability_calls,
        "max_retries": budgets.max_retries,
        "wall_clock_seconds": budgets.wall_clock_seconds,
        "max_concurrent_runs": budgets.max_concurrent_runs,
        "max_concurrent_operations": budgets.max_concurrent_operations,
        "defaults": {
            "max_concurrent_runs": Budgets.model_fields["max_concurrent_runs"].default,
        },
    }


def pricing_public(config: WorkspaceConfig) -> dict[str, Any]:
    """Read-only pricing table; user entries are labeled estimate_override."""
    pricing = config.pricing
    prices: dict[str, dict[str, dict[str, Any]]] = {}
    for provider, models in sorted(pricing.prices.items()):
        bucket: dict[str, dict[str, Any]] = {}
        for model, entry in sorted(models.items()):
            bucket[model] = {
                "currency": entry.currency,
                "tokens_per_unit": entry.tokens_per_unit,
                "input_price": entry.input_price,
                "output_price": entry.output_price,
                "request_price": entry.request_price,
                "spend_basis": "estimate_override",
                "label": "estimate_override",
            }
        prices[provider] = bucket
    return {
        "read_only": True,
        "prices": prices,
        "allow_unpriced": list(pricing.allow_unpriced),
        "note": (
            "Operator price entries drive spend estimates only — not metered bills. "
            "Unpriced remote models require allow_unpriced or a complete price row."
        ),
    }


def spend_display_public(*, metered_spend_usd: Decimal | None = None) -> dict[str, Any]:
    """Honest spend labels for plan review; pass metered only when a provider billed it."""
    basis: SpendBasis = "unpriced_or_unknown"
    estimated: str | None = None
    actual_metered: str | None = None
    if metered_spend_usd is not None:
        basis = "actual_metered"
        actual_metered = format(metered_spend_usd, "f")
    body: dict[str, Any] = {
        "spend_basis": basis,
        "estimated_cost": estimated,
        "user_estimate": estimated,
        "actual_metered_cost": actual_metered,
    }
    if basis == "estimate_override":
        body["label"] = "estimate_override"
    elif basis == "actual_metered":
        body["label"] = "actual_metered"
    return body


def public_budget_settings(config: WorkspaceConfig, *, metered_spend_usd: Decimal | None = None) -> dict[str, Any]:
    """Aggregate payload for GET/PUT …/settings/budgets responses."""
    pricing = pricing_public(config)
    has_user_prices = bool(pricing["prices"])
    spend = spend_display_public(metered_spend_usd=metered_spend_usd)
    if has_user_prices and spend["spend_basis"] != "actual_metered":
        spend["spend_basis"] = "estimate_from_user_prices"
        spend["label"] = "estimate_override"
    return {
        "budgets": budgets_public(config),
        "pricing": pricing,
        "spend": spend,
        "concurrency_note": (
            "max_concurrent_runs defaults to 1. Raising it allows overlapping runs "
            "in this workspace only after explicit operator acknowledgment."
        ),
    }


def _from_validation(exc: ValidationError) -> list[dict[str, str]]:
    errors: list[dict[str, str]] = []
    for item in exc.errors():
        field = ".".join(str(part) for part in item.get("loc") or ()) or "body"
        errors.append({"field": field, "code": "invalid", "message": "the value is not accepted"})
    return errors or [{"field": "body", "code": "invalid", "message": "the value is not accepted"}]