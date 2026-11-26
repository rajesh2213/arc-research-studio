"""Settlement idempotency keys must accept stop reasons with spaces."""

from __future__ import annotations

from programs.attempt_execution_recovery import _IDEM
from programs.attempt_terminal import (
    _settlement_idempotency_key,
    sanitize_idempotency_key,
)


def test_sanitize_idempotency_key_strips_spaces_and_punctuation() -> None:
    key = sanitize_idempotency_key(
        "terminal-settle:aop-8b3545f3f9d54d41:failed:Synthesis failed"
    )
    assert " " not in key
    assert _IDEM.fullmatch(key)
    assert "Synthesis" in key
    assert "failed" in key


def test_settlement_key_for_synthesis_failed_is_valid() -> None:
    key = _settlement_idempotency_key(
        "aop-8b3545f3f9d54d41",
        run_lifecycle="failed",
        stop_reason="Synthesis failed",
    )
    assert _IDEM.fullmatch(key)
    assert key.startswith("terminal-settle:aop-8b3545f3f9d54d41:failed:")
