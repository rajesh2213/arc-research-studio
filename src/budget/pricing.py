"""User-edited model prices (BG-02).

Prices come only from the workspace file (``pricing``); nothing here contacts a
provider or carries a built-in price list. Amounts are ``Decimal``: a price is
charged per ``tokens_per_unit`` tokens plus ``request_price`` per request, and
fractions smaller than ``MONEY_QUANTUM`` are rounded up, so a computed cost is
never below the exact one.

A quote says what is known about a model's cost:
  - ``priced``: a complete entry for a remote model; a spend cap can be enforced.
  - ``local``: the provider is local; external spend is zero, other usage still counts.
  - ``unpriced_allowed``: no complete entry, but the user listed the provider in
    ``allow_unpriced``; the call may run, its spend is unknown and no monetary cap
    is guaranteed for it.
  - ``missing`` / ``incomplete``: no entry, or one without an input or output price;
    the call is refused.

Costs computed here are estimates from the user's table and the usage the
provider reported. They are not a provider's bill.
"""

from __future__ import annotations

import decimal
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Literal

from config.workspace import PriceEntry, PricingConfig, ProviderConfig, WorkspaceConfig
from persistence.repository import canonical_fingerprint

PRICING_FINGERPRINT_VERSION = 1
MONEY_QUANTUM = Decimal("1e-12")
PriceStatus = Literal["priced", "local", "unpriced_allowed", "missing", "incomplete"]
_CONTEXT = decimal.Context(prec=60, rounding=decimal.ROUND_CEILING)


def money(value: Any) -> Decimal:
    """A ``Decimal`` for a configured amount. A float is read through its shortest text, so ``2.5`` stays ``2.5``."""
    if isinstance(value, bool):
        raise TypeError("money is not a boolean")
    if isinstance(value, float):
        return Decimal(repr(value))
    return Decimal(value)


def money_text(value: Decimal) -> str:
    """Plain decimal text without an exponent, for records."""
    text = format(value.quantize(MONEY_QUANTUM, context=_CONTEXT), "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


@dataclass(frozen=True)
class Price:
    provider: str
    model: str
    currency: str
    tokens_per_unit: int
    input_price: Decimal
    output_price: Decimal
    request_price: Decimal

    def cost(self, input_tokens: int, output_tokens: int, requests: int = 1) -> Decimal:
        tokens = _CONTEXT.add(
            _CONTEXT.multiply(Decimal(input_tokens), self.input_price),
            _CONTEXT.multiply(Decimal(output_tokens), self.output_price),
        )
        per_tokens = _CONTEXT.divide(tokens, Decimal(self.tokens_per_unit))
        total = _CONTEXT.add(per_tokens, _CONTEXT.multiply(Decimal(requests), self.request_price))
        return total.quantize(MONEY_QUANTUM, context=_CONTEXT)


@dataclass(frozen=True)
class PriceQuote:
    status: PriceStatus
    provider: str
    model: str
    price: Price | None = None

    @property
    def callable(self) -> bool:
        return self.status in ("priced", "local", "unpriced_allowed")

    @property
    def cap_guaranteed(self) -> bool:
        """Whether this call's spend is bounded by the run's monetary cap."""
        return self.status in ("priced", "local")


class PriceTable:
    """The workspace's price table and unpriced-call policy, with a fingerprint for run records."""

    def __init__(self, pricing: PricingConfig, providers: dict[str, ProviderConfig]) -> None:
        if not isinstance(pricing, PricingConfig):
            raise TypeError("pricing must be a validated PricingConfig")
        self.pricing = pricing
        self.providers = dict(providers)
        body = {"pricing_fingerprint_version": PRICING_FINGERPRINT_VERSION, "pricing": pricing.model_dump(mode="json")}
        self.fingerprint = canonical_fingerprint(body)

    @classmethod
    def from_config(cls, config: WorkspaceConfig) -> PriceTable:
        return cls(config.pricing, config.providers)

    @classmethod
    def empty(cls) -> PriceTable:
        return cls(PricingConfig(), {})

    def quote(self, provider: str, model: str, locality: str) -> PriceQuote:
        """The quote for one model. A provider is local only if both its identity and its declaration say so."""
        declared = self.providers.get(provider)
        remote = locality != "local" or (declared is not None and declared.locality != "local")
        if not remote:
            return PriceQuote("local", provider, model)
        entry = self.pricing.prices.get(provider, {}).get(model)
        if entry is not None and entry.input_price is not None and entry.output_price is not None:
            return PriceQuote("priced", provider, model, _price(provider, model, entry))
        if provider in self.pricing.allow_unpriced:
            return PriceQuote("unpriced_allowed", provider, model)
        return PriceQuote("incomplete" if entry is not None else "missing", provider, model)

    def record(self) -> dict[str, Any]:
        """What a run records about the prices it used: the fingerprint and policy, not the whole table."""
        return {
            "pricing_fingerprint": self.fingerprint,
            "pricing_fingerprint_version": PRICING_FINGERPRINT_VERSION,
            "currency": "USD",
            "priced_models": sum(len(models) for models in self.pricing.prices.values()),
            "allow_unpriced": list(self.pricing.allow_unpriced),
        }


def _price(provider: str, model: str, entry: PriceEntry) -> Price:
    assert entry.input_price is not None and entry.output_price is not None
    return Price(
        provider=provider,
        model=model,
        currency=entry.currency,
        tokens_per_unit=entry.tokens_per_unit,
        input_price=Decimal(entry.input_price),
        output_price=Decimal(entry.output_price),
        request_price=Decimal(entry.request_price),
    )
