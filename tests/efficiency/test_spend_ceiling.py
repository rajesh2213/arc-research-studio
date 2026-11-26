""" owner decision spend ceiling ledger."""

from __future__ import annotations

from efficiency.spend_ceiling import SpendCeilingLedger


def test_spend_ceiling_admits_then_refuses() -> None:
    ledger = SpendCeilingLedger(ceiling_usd=25.0)
    assert ledger.admit(estimated_usd=0.05, label="a")["ok"] is True
    assert ledger.admit(estimated_usd=30.0, label="b")["ok"] is False
    assert ledger.admit(estimated_usd=30.0, label="b")["code"] == "spend_ceiling_exceeded"
    record = ledger.record()
    assert record["within_ceiling"] is True
    assert record["spent_usd"] == 0.05
