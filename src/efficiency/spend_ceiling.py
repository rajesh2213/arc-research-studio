"""Live-provider spend ceiling ( / D81-01)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from contracts.owner_decisions import LIVE_PROVIDER_SPEND_CEILING_USD


@dataclass
class SpendCeilingLedger:
    """Tracks estimated USD spend; refuses further admissions past the ceiling."""

    ceiling_usd: float = LIVE_PROVIDER_SPEND_CEILING_USD
    spent_usd: float = 0.0
    admissions: list[dict[str, Any]] = field(default_factory=list)
    refusals: list[dict[str, Any]] = field(default_factory=list)

    def remaining_usd(self) -> float:
        return max(0.0, float(self.ceiling_usd) - float(self.spent_usd))

    def admit(self, *, estimated_usd: float, label: str) -> dict[str, Any]:
        estimate = max(0.0, float(estimated_usd))
        if estimate > self.remaining_usd() + 1e-9:
            refusal = {
                "ok": False,
                "code": "spend_ceiling_exceeded",
                "label": label,
                "estimated_usd": estimate,
                "spent_usd": self.spent_usd,
                "ceiling_usd": self.ceiling_usd,
                "remaining_usd": self.remaining_usd(),
            }
            self.refusals.append(refusal)
            return refusal
        self.spent_usd = round(self.spent_usd + estimate, 6)
        row = {
            "ok": True,
            "code": "admitted",
            "label": label,
            "estimated_usd": estimate,
            "spent_usd": self.spent_usd,
            "ceiling_usd": self.ceiling_usd,
            "remaining_usd": self.remaining_usd(),
        }
        self.admissions.append(row)
        return row

    def record(self) -> dict[str, Any]:
        return {
            "kind": "spend_ceiling_ledger",
            "decision_id": "D81-01",
            "ceiling_usd": self.ceiling_usd,
            "spent_usd": self.spent_usd,
            "remaining_usd": self.remaining_usd(),
            "admissions": list(self.admissions),
            "refusals": list(self.refusals),
            "within_ceiling": self.spent_usd <= self.ceiling_usd + 1e-9,
        }
