"""Run-budget contract and enforcement (BG-01).

``RunBudget`` is the contract for one run, read from ``config.workspace.Budgets``:
an external spend cap in USD (``Decimal``), model calls, input and output
tokens, capability calls, retries, a wall-clock deadline, a bound on concurrent
operations, and the iteration limits the graph already enforces
(``RefinementPolicy`` for refinement, ``MethodBudget`` for method development),
which ``graph_options`` and ``method`` hand to the graph so one contract sets them.

``BudgetManager`` is the gate. ``ModelProvider.generate`` calls
``admit_model_call`` after the PM-01 permission check and before anything is
sent; ``ToolExecutor`` and the graph's in-process capability stages call
``admit_capability_call`` after their permission checks and before the
capability runs. Admission:
  1. refuses everything once the budget is exhausted or the deadline has passed;
  2. quotes the model's price (``budget.pricing``): a remote model without a
     complete price is refused unless the user allowed unpriced calls for it;
  3. bounds the request (``budget.estimate``): input from its serialised size,
     output from the limit sent with the request, and checks the context window;
  4. reserves the worst case of every resource atomically, under one lock, so
     reserved plus confirmed usage never exceeds a limit even with concurrent
     callers, and records the reservation as a persisted budget event before the
     caller proceeds; a reservation that cannot be recorded is withdrawn and the
     operation refused (``ledger_unavailable``).

``Reservation.settle`` reconciles once, whatever happens after admission:
reported token counts replace the reservation; a count that was not reported is
charged at the reserved amount, also for failed and unparseable calls; spend is
priced from the charged tokens. Only failures that occur before anything leaves
the process (``invalid_input``, ``credential_unavailable``) release the
reservation. Settling twice changes nothing, so an error that crosses several
layers is charged once.

A provider that reports more usage than its own request limit allows is an
overrun: the reported usage is charged as reported, the overrun is recorded,
and if any total now exceeds its limit the budget is exhausted. With output
limits sent on every request and inputs bounded from above, an overrun needs a
provider that ignores its request limit; ARC cannot prevent that and records it.

Exhaustion is terminal for the run: the operation that would exceed a limit is
refused with ``budget_exhausted`` naming the resource, limit, consumption and
request, and every later admission is refused too, retries and fallbacks
included. A passed deadline is ``deadline_exceeded``. A full concurrency bound
is ``concurrency_limit`` and not terminal.

``BudgetManager.restore`` rebuilds the ledger from a run's persisted budget
events; reservations never reconciled (a crash during a call) are charged in
full, and an exhausted budget stays exhausted.

Unpriced calls (``pricing.allow_unpriced``) consume calls, tokens and time like
any other, but their spend is unknown: it is not added to the spend total,
``summary()`` reports ``spend_cap_guaranteed: false`` and each such
reservation logs a warning. Local models have zero external spend; their calls,
tokens and time still count. CPU, GPU, memory and per-capability limits are not
enforced here (``BG-04``).
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from agents.method_development import MethodBudget
from agents.research_refinement import RefinementPolicy
from budget.errors import BudgetRefused
from budget.estimate import RequestEstimate, estimate_request
from budget.pricing import PriceQuote, PriceTable, money, money_text
from config.workspace import Budgets

logger = logging.getLogger(__name__)

RESOURCES = ("spend_usd", "model_calls", "input_tokens", "output_tokens", "capability_calls", "retries")
# Failures raised before a request leaves the process; their reservation is released.
NOT_DISPATCHED = frozenset({"invalid_input", "credential_unavailable", "permission_denied"})
BUDGET_EXHAUSTED = "budget_exhausted"


@dataclass(frozen=True)
class RunBudget:
    """Limits for one run. Money is ``Decimal`` USD; every other limit is a whole number."""

    max_spend_usd: Decimal
    max_model_calls: int
    max_input_tokens: int
    max_output_tokens: int
    max_capability_calls: int
    max_retries: int
    wall_clock_seconds: int
    max_concurrent_operations: int = 1
    refinement: RefinementPolicy = field(default_factory=RefinementPolicy)
    method: MethodBudget | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.max_spend_usd, Decimal) or not self.max_spend_usd.is_finite() or self.max_spend_usd < 0:
            raise ValueError("max_spend_usd must be a non-negative Decimal")
        for name in ("max_model_calls", "max_input_tokens", "max_output_tokens", "max_capability_calls", "max_retries"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative whole number")
        for name in ("wall_clock_seconds", "max_concurrent_operations"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive whole number")
        if not isinstance(self.refinement, RefinementPolicy):
            raise TypeError("refinement must be a RefinementPolicy")
        if self.method is not None and not isinstance(self.method, MethodBudget):
            raise TypeError("method must be a MethodBudget")

    @classmethod
    def from_config(cls, budgets: Budgets) -> RunBudget:
        return cls(
            max_spend_usd=money(budgets.max_spend_usd),
            max_model_calls=budgets.max_model_calls,
            max_input_tokens=budgets.max_input_tokens,
            max_output_tokens=budgets.max_output_tokens,
            max_capability_calls=budgets.max_capability_calls,
            max_retries=budgets.max_retries,
            wall_clock_seconds=budgets.wall_clock_seconds,
            max_concurrent_operations=budgets.max_concurrent_operations,
            refinement=budgets.refinement,
            method=budgets.method,
        )

    def limits(self) -> dict[str, Decimal]:
        return {
            "spend_usd": self.max_spend_usd,
            "model_calls": Decimal(self.max_model_calls),
            "input_tokens": Decimal(self.max_input_tokens),
            "output_tokens": Decimal(self.max_output_tokens),
            "capability_calls": Decimal(self.max_capability_calls),
            "retries": Decimal(self.max_retries),
        }

    def graph_options(self) -> dict[str, int]:
        """``build_research_graph`` keyword arguments that apply the refinement iteration limits."""
        policy = self.refinement
        return {
            "max_refinement_rounds": policy.max_rounds,
            "max_refinement_tasks": policy.max_tasks,
            "max_task_attempts": policy.max_task_attempts,
            "max_refinement_planning_attempts": policy.max_planning_attempts,
            "max_stalls": policy.max_stalls,
        }

    def record(self) -> dict[str, Any]:
        return {
            "limits": _amounts_json(self.limits()),
            "wall_clock_seconds": self.wall_clock_seconds,
            "max_concurrent_operations": self.max_concurrent_operations,
            "refinement": self.refinement.model_dump(),
            "method": self.method.model_dump() if self.method is not None else None,
        }


def _zero() -> dict[str, Decimal]:
    return {name: Decimal(0) for name in RESOURCES}


def _amount_json(resource: str, value: Decimal) -> int | str:
    return money_text(value) if resource == "spend_usd" else int(value)


def _amounts_json(amounts: dict[str, Decimal]) -> dict[str, int | str]:
    return {name: _amount_json(name, amounts[name]) for name in RESOURCES}


def _amounts_from(record: Any) -> dict[str, Decimal]:
    amounts = _zero()
    if isinstance(record, dict):
        for name in RESOURCES:
            value = record.get(name)
            if isinstance(value, (int, str)) and not isinstance(value, bool):
                amounts[name] = Decimal(value)
    return amounts


@dataclass
class Reservation:
    """Worst-case amounts held for one operation until it is settled."""

    manager: BudgetManager
    reservation_id: str
    kind: str
    operation: str
    amounts: dict[str, Decimal]
    quote: PriceQuote | None = None
    estimate: RequestEstimate | None = None
    stage: str | None = None
    settled: bool = False
    charged: dict[str, Any] | None = None

    def settle(self, usage: Any = None, *, error_code: str | None = None) -> dict[str, Any]:
        """Charge the operation once. Later calls return the first result unchanged."""
        return self.manager._settle(self, usage, error_code)

    def describe(self) -> dict[str, Any]:
        """Budget fields for the call record. Amounts and identities only."""
        body: dict[str, Any] = {
            "reservation_id": self.reservation_id,
            "cost_status": self.quote.status if self.quote is not None else None,
            "pricing_fingerprint": self.manager.prices.fingerprint if self.kind == "model_call" else None,
        }
        if self.quote is not None and self.quote.status == "priced":
            body["reserved_cost_usd"] = money_text(self.amounts["spend_usd"])
        if self.estimate is not None:
            body.update(
                estimate_method=self.estimate.method,
                input_tokens_bound=self.estimate.input_tokens,
                output_tokens_bound=self.estimate.output_tokens,
                context_length=self.estimate.context_length,
            )
        if self.charged is not None:
            body["usage_charged"] = self.charged.get("basis")
            if self.charged.get("estimated_cost_usd") is not None:
                body["estimated_cost_usd"] = self.charged["estimated_cost_usd"]
            body["cost_basis"] = self.charged.get("cost_basis")
        return body


class BudgetManager:
    """Atomic reservation and reconciliation against one ``RunBudget``. Thread-safe."""

    def __init__(
        self,
        contract: RunBudget,
        *,
        prices: PriceTable | None = None,
        events: Any = None,
        clock: Callable[[], float] = time.monotonic,
        concurrency_wait_seconds: float = 0.0,
        elapsed_offset: float = 0.0,
    ) -> None:
        if not isinstance(contract, RunBudget):
            raise TypeError("contract must be a RunBudget")
        self.contract = contract
        self.prices = prices if prices is not None else PriceTable.empty()
        self.events = events
        self._clock = clock
        self._started = clock()
        self._offset = float(elapsed_offset)
        self._wait = float(concurrency_wait_seconds)
        self._lock = threading.Condition(threading.RLock())
        self.confirmed = _zero()
        self.reserved = _zero()
        self._open: dict[str, Reservation] = {}
        self.in_flight = 0
        self.exhausted: dict[str, Any] | None = None
        self.unknown_usage_calls = 0
        self.unpriced_calls = 0
        self.overruns = 0
        self.recovered_open = 0


    def elapsed(self) -> float:
        return self._offset + (self._clock() - self._started)

    def remaining(self) -> dict[str, Decimal]:
        with self._lock:
            limits = self.contract.limits()
            return {name: max(Decimal(0), limits[name] - self.confirmed[name] - self.reserved[name]) for name in RESOURCES}

    def summary(self) -> dict[str, Any]:
        """The budget as a run result reports it. Spend is an estimate from the user's prices, not a bill."""
        with self._lock:
            return {
                "limits": _amounts_json(self.contract.limits()),
                "confirmed": _amounts_json(self.confirmed),
                "reserved": _amounts_json(self.reserved),
                "remaining": _amounts_json(self.remaining()),
                "in_flight": self.in_flight,
                "wall_clock_seconds": self.contract.wall_clock_seconds,
                "elapsed_seconds": round(self.elapsed(), 3),
                "unknown_usage_calls": self.unknown_usage_calls,
                "unpriced_calls": self.unpriced_calls,
                "overruns": self.overruns,
                "recovered_open_reservations": self.recovered_open,
                "spend_basis": "estimate_from_user_prices",
                "spend_cap_guaranteed": self.unpriced_calls == 0 and self.overruns == 0,
                "pricing": self.prices.record(),
                "exhausted": dict(self.exhausted) if self.exhausted is not None else None,
            }


    def check_deadline(self, *, stage: str | None = None) -> None:
        """Raise ``BudgetRefused`` when the budget is exhausted or the deadline has passed (node boundaries)."""
        with self._lock:
            self._check_open(stage, None)

    def admit_model_call(self, provider: Any, schema: Any, value: Any, context: Any = None) -> Reservation:
        identity = provider.identity
        label = f"{identity.provider}/{identity.model}"
        stage = getattr(context, "role", None)
        with self._lock:
            self._check_open(stage, "model_call")
        quote = self.prices.quote(identity.provider, identity.model, identity.locality)
        if not quote.callable:
            self._refuse(
                BudgetRefused(
                    "pricing_unavailable",
                    f"{label} is remote and its pricing is {quote.status}; add a complete price entry or list the provider in pricing.allow_unpriced",
                    resource="pricing",
                    details={"model": label, "price_status": quote.status},
                ),
                stage,
                "model_call",
            )
        try:
            estimate = estimate_request(provider, schema, value, configured_context=getattr(context, "context_length", None))
        except BudgetRefused as exc:
            exc.resource = exc.resource or "context_tokens"
            self._refuse(exc, stage, "model_call")
        amounts = _zero()
        amounts["model_calls"] = Decimal(1)
        amounts["input_tokens"] = Decimal(estimate.input_tokens)
        amounts["output_tokens"] = Decimal(estimate.output_tokens)
        if quote.price is not None:
            amounts["spend_usd"] = quote.price.cost(estimate.input_tokens, estimate.output_tokens)
        attempt = getattr(context, "attempt", 1)
        if isinstance(attempt, int) and not isinstance(attempt, bool) and attempt > 1:
            amounts["retries"] = Decimal(1)
        if quote.status == "unpriced_allowed":
            logger.warning("Unpriced call to %s allowed by pricing.allow_unpriced: no spend cap is guaranteed for it", label)
        target = {"provider": identity.provider, "model": identity.model, "locality": identity.locality}
        if isinstance(attempt, int) and not isinstance(attempt, bool):
            target["attempt"] = attempt
        return self._reserve("model_call", "model_call", amounts, target, stage=stage, quote=quote, estimate=estimate)

    def admit_capability_call(self, name: str, capability_class: str | None = None, *, stage: str | None = None) -> Reservation:
        amounts = _zero()
        amounts["capability_calls"] = Decimal(1)
        target: dict[str, Any] = {"capability": name}
        if capability_class is not None:
            target["capability_class"] = capability_class
        return self._reserve("capability_call", name, amounts, target, stage=stage)

    def _check_open(self, stage: str | None, operation: str | None) -> None:
        if self.exhausted is not None:
            refusal = BudgetRefused(
                self.exhausted["code"],
                f"the run budget is exhausted ({self.exhausted.get('resource')}); nothing further is started",
                resource=self.exhausted.get("resource"),
                limit=self.exhausted.get("limit"),
                consumed=self.exhausted.get("consumed"),
                details={"exhausted_by": self.exhausted.get("reason", self.exhausted["code"])},
            )
            self._emit_refusal("denied", refusal, stage, operation)
            raise refusal
        elapsed = self.elapsed()
        if elapsed >= self.contract.wall_clock_seconds:
            self._exhaust(
                BudgetRefused(
                    "deadline_exceeded",
                    f"the run's wall-clock deadline of {self.contract.wall_clock_seconds} s has passed",
                    resource="wall_clock_seconds",
                    limit=self.contract.wall_clock_seconds,
                    consumed=round(elapsed, 3),
                ),
                stage,
                operation,
            )

    def _reserve(
        self,
        kind: str,
        operation: str,
        amounts: dict[str, Decimal],
        target: dict[str, Any],
        *,
        stage: str | None = None,
        quote: PriceQuote | None = None,
        estimate: RequestEstimate | None = None,
    ) -> Reservation:
        with self._lock:
            self._check_open(stage, kind)
            if self.in_flight >= self.contract.max_concurrent_operations:
                ready = self._lock.wait_for(
                    lambda: self.in_flight < self.contract.max_concurrent_operations or self.exhausted is not None,
                    timeout=self._wait,
                )
                self._check_open(stage, kind)
                if not ready:
                    self._refuse(
                        BudgetRefused(
                            "concurrency_limit",
                            f"{self.in_flight} operation(s) are running, the limit is {self.contract.max_concurrent_operations}",
                            resource="concurrent_operations",
                            limit=self.contract.max_concurrent_operations,
                            consumed=self.in_flight,
                            requested=1,
                        ),
                        stage,
                        kind,
                    )
            limits = self.contract.limits()
            for name in RESOURCES:
                need = amounts[name]
                used = self.confirmed[name] + self.reserved[name]
                if need > 0 and used + need > limits[name]:
                    self._exhaust(
                        BudgetRefused(
                            BUDGET_EXHAUSTED,
                            f"the next {kind.replace('_', ' ')} needs {_amount_json(name, need)} {name} and {_amount_json(name, limits[name] - used if limits[name] > used else Decimal(0))} remain",
                            resource=name,
                            limit=_amount_json(name, limits[name]),
                            consumed=_amount_json(name, used),
                            requested=_amount_json(name, need),
                        ),
                        stage,
                        kind,
                    )
            reservation = Reservation(
                manager=self,
                reservation_id=f"rsv-{uuid.uuid4().hex[:20]}",
                kind=kind,
                operation=operation,
                amounts=dict(amounts),
                quote=quote,
                estimate=estimate,
                stage=stage,
            )
            for name in RESOURCES:
                self.reserved[name] += amounts[name]
            self.in_flight += 1
            self._open[reservation.reservation_id] = reservation
            failures = len(getattr(self.events, "failures", ()) or ())
            details: dict[str, Any] = {"operation_kind": kind, **target, "elapsed_ms": int(self.elapsed() * 1000)}
            if quote is not None:
                details.update(cost_status=quote.status, pricing_fingerprint=self.prices.fingerprint, spend_cap_guaranteed=quote.cap_guaranteed)
            if estimate is not None:
                details.update(estimate_method=estimate.method, context_length=estimate.context_length, output_basis=estimate.output_basis)
            self._emit("reserved", reservation_id=reservation.reservation_id, amounts=_amounts_json(amounts), details=details, stage=stage, operation=kind)
            if len(getattr(self.events, "failures", ()) or ()) > failures:
                for name in RESOURCES:
                    self.reserved[name] -= amounts[name]
                self.in_flight -= 1
                del self._open[reservation.reservation_id]
                self._lock.notify_all()
                raise BudgetRefused("ledger_unavailable", "the reservation could not be recorded; nothing was started")
            return reservation


    def _settle(self, reservation: Reservation, usage: Any, error_code: str | None) -> dict[str, Any]:
        with self._lock:
            if reservation.settled:
                return dict(reservation.charged or {})
            reserved = reservation.amounts
            charged = _zero()
            cost_basis: str | None = None
            estimated: str | None = None
            if error_code in NOT_DISPATCHED:
                basis = "not_dispatched"
            elif reservation.kind == "capability_call":
                basis = "counted"
                charged["capability_calls"] = reserved["capability_calls"]
            else:
                charged["model_calls"] = reserved["model_calls"]
                charged["retries"] = reserved["retries"]
                reported = getattr(usage, "status", None) == "reported"
                input_tokens = getattr(usage, "input_tokens", None) if reported else None
                output_tokens = getattr(usage, "output_tokens", None) if reported else None
                known = (input_tokens is not None, output_tokens is not None)
                basis = "reported" if all(known) else ("partial" if any(known) else "reservation")
                charged["input_tokens"] = Decimal(input_tokens) if input_tokens is not None else reserved["input_tokens"]
                charged["output_tokens"] = Decimal(output_tokens) if output_tokens is not None else reserved["output_tokens"]
                quote = reservation.quote
                if quote is not None and quote.price is not None:
                    charged["spend_usd"] = quote.price.cost(int(charged["input_tokens"]), int(charged["output_tokens"]))
                    estimated, cost_basis = money_text(charged["spend_usd"]), "user_price_table"
                elif quote is not None and quote.status == "local":
                    estimated, cost_basis = "0", "local_no_external_spend"
                else:
                    cost_basis = "unpriced_unknown"
                    self.unpriced_calls += 1
                if basis != "reported":
                    self.unknown_usage_calls += 1
            overrun = [name for name in RESOURCES if charged[name] > reserved[name]]
            for name in RESOURCES:
                self.reserved[name] -= reserved[name]
                self.confirmed[name] += charged[name]
            self.in_flight -= 1
            self._open.pop(reservation.reservation_id, None)
            reservation.settled = True
            reservation.charged = {
                "reservation_id": reservation.reservation_id,
                "basis": basis,
                "charged": _amounts_json(charged),
                "estimated_cost_usd": estimated,
                "cost_basis": cost_basis,
                "overrun": overrun,
            }
            details: dict[str, Any] = {
                "operation_kind": reservation.kind,
                "usage_charged": basis,
                "elapsed_ms": int(self.elapsed() * 1000),
            }
            if error_code is not None:
                details["error_code"] = error_code
            if cost_basis is not None:
                details.update(cost_basis=cost_basis, pricing_fingerprint=self.prices.fingerprint)
            if overrun:
                details["overrun"] = overrun
            self._emit("reconciled", reservation_id=reservation.reservation_id, amounts=_amounts_json(charged), details=details, stage=reservation.stage, operation=reservation.kind)
            if overrun:
                self.overruns += 1
                logger.warning("A provider reported more usage than its reservation (%s); charged as reported", ", ".join(overrun))
                limits = self.contract.limits()
                over = next((name for name in RESOURCES if self.confirmed[name] > limits[name]), None)
                if over is not None and self.exhausted is None:
                    self._mark_exhausted(
                        BudgetRefused(
                            BUDGET_EXHAUSTED,
                            "reported usage exceeded the reservation and the limit",
                            resource=over,
                            limit=_amount_json(over, limits[over]),
                            consumed=_amount_json(over, self.confirmed[over]),
                            details={"reason": "usage_overrun"},
                        ),
                        reservation.stage,
                        reservation.kind,
                    )
            self._lock.notify_all()
            return dict(reservation.charged)


    def _refuse(self, refusal: BudgetRefused, stage: str | None, operation: str | None) -> None:
        self._emit_refusal("denied", refusal, stage, operation)
        raise refusal

    def _exhaust(self, refusal: BudgetRefused, stage: str | None, operation: str | None) -> None:
        self._emit_refusal("denied", refusal, stage, operation)
        self._mark_exhausted(refusal, stage, operation)
        raise refusal

    def _mark_exhausted(self, refusal: BudgetRefused, stage: str | None, operation: str | None) -> None:
        self.exhausted = {
            "code": refusal.code,
            "resource": refusal.resource,
            "limit": refusal.limit,
            "consumed": refusal.consumed,
            "requested": refusal.requested,
            "reason": refusal.extra.get("reason", refusal.code),
        }
        self._emit_refusal("exhausted", refusal, stage, operation)
        self._lock.notify_all()

    def _emit_refusal(self, outcome: str, refusal: BudgetRefused, stage: str | None, operation: str | None) -> None:
        details = {key: value for key, value in refusal.details().items() if key != "code"}
        details["refusal_code"] = refusal.code
        resource = refusal.resource if refusal.resource in _EVENT_RESOURCES else None
        self._emit(outcome, resource=resource, code=refusal.code, details=details, stage=stage, operation=operation)

    def _emit(self, outcome: str, **fields: Any) -> None:
        hook = getattr(self.events, "budget", None)
        if not callable(hook):
            return
        from observability.events import BudgetEvent, safe_code

        stage = fields.pop("stage", None)
        operation = fields.pop("operation", None)
        hook(
            BudgetEvent(
                outcome=outcome,
                stage=safe_code(stage) if stage is not None else None,
                operation=safe_code(operation) if operation is not None else None,
                **fields,
            )
        )


    @classmethod
    def restore(
        cls,
        contract: RunBudget,
        events: Iterable[dict[str, Any]],
        *,
        prices: PriceTable | None = None,
        recorder: Any = None,
        clock: Callable[[], float] = time.monotonic,
        concurrency_wait_seconds: float = 0.0,
    ) -> BudgetManager:
        """Rebuild a run's budget from its persisted events (``repository.list_events``).

        Reconciled amounts are confirmed; reservations without a reconciliation are
        charged in full; an exhaustion stays in force; elapsed time resumes from the
        latest recorded value.
        """
        manager = cls(contract, prices=prices, events=None, clock=clock, concurrency_wait_seconds=concurrency_wait_seconds)
        open_amounts: dict[str, dict[str, Decimal]] = {}
        elapsed_ms = 0
        for event in events:
            if not isinstance(event, dict) or event.get("event_type") != "budget":
                continue
            payload = event.get("payload") if isinstance(event.get("payload"), dict) else {}
            metadata = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
            recorded = metadata.get("elapsed_ms")
            if isinstance(recorded, int) and not isinstance(recorded, bool):
                elapsed_ms = max(elapsed_ms, recorded)
            outcome = event.get("status")
            reservation_id = metadata.get("reservation_id")
            if outcome == "reserved" and isinstance(reservation_id, str):
                open_amounts[reservation_id] = _amounts_from(metadata.get("amounts"))
            elif outcome == "reconciled" and isinstance(reservation_id, str):
                open_amounts.pop(reservation_id, None)
                for name, value in _amounts_from(metadata.get("amounts")).items():
                    manager.confirmed[name] += value
                if metadata.get("usage_charged") in ("reservation", "partial"):
                    manager.unknown_usage_calls += 1
                if metadata.get("cost_basis") == "unpriced_unknown":
                    manager.unpriced_calls += 1
                if metadata.get("overrun"):
                    manager.overruns += 1
            elif outcome == "exhausted":
                manager.exhausted = {
                    "code": metadata.get("refusal_code") or BUDGET_EXHAUSTED,
                    "resource": metadata.get("resource"),
                    "limit": metadata.get("limit"),
                    "consumed": metadata.get("consumed"),
                    "requested": metadata.get("requested"),
                    "reason": metadata.get("reason") or metadata.get("refusal_code") or BUDGET_EXHAUSTED,
                }
        for amounts in open_amounts.values():
            for name, value in amounts.items():
                manager.confirmed[name] += value
            manager.recovered_open += 1
            manager.unknown_usage_calls += 1
        manager._offset = elapsed_ms / 1000.0
        manager.events = recorder
        limits = contract.limits()
        over = next((name for name in RESOURCES if manager.confirmed[name] > limits[name]), None)
        if manager.exhausted is None and over is not None:
            with manager._lock:
                manager._mark_exhausted(
                    BudgetRefused(
                        BUDGET_EXHAUSTED,
                        "recovered usage exceeds the limit",
                        resource=over,
                        limit=_amount_json(over, limits[over]),
                        consumed=_amount_json(over, manager.confirmed[over]),
                        details={"reason": "recovered_usage"},
                    ),
                    None,
                    None,
                )
        return manager


_EVENT_RESOURCES = frozenset(
    {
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
    }
)
