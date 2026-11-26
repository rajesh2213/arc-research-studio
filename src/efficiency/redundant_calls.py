"""Redundant-call detector ().

Tracks operation fingerprints within a run. A second identical call is marked
redundant so routers/tools can skip or reuse cache instead of re-invoking.
"""

from __future__ import annotations

import threading
from typing import Any

from efficiency.cache import fingerprint_payload


class CallLedger:
    """Per-run ledger of operation fingerprints."""

    def __init__(self) -> None:
        self._seen: dict[str, int] = {}
        self._redundant = 0
        self._total = 0
        self._lock = threading.Lock()

    def clear(self) -> None:
        with self._lock:
            self._seen.clear()
            self._redundant = 0
            self._total = 0

    def record(self, operation: str, payload: Any = None) -> dict[str, Any]:
        key = f"{operation}:{fingerprint_payload(payload if payload is not None else {})}"
        with self._lock:
            self._total += 1
            count = self._seen.get(key, 0)
            self._seen[key] = count + 1
            redundant = count > 0
            if redundant:
                self._redundant += 1
            return {
                "operation": operation,
                "fingerprint": key[:16],
                "redundant": redundant,
                "prior_count": count,
                "total_calls": self._total,
                "redundant_calls": self._redundant,
            }

    def stats(self) -> dict[str, Any]:
        with self._lock:
            rate = (self._redundant / self._total) if self._total else None
            return {
                "total_calls": self._total,
                "redundant_calls": self._redundant,
                "unique_fingerprints": len(self._seen),
                "redundant_call_rate": rate,
                "instrumented": True,
            }


DEFAULT_CALL_LEDGER = CallLedger()


def detect_redundant_calls(events: list[dict[str, Any]] | None) -> dict[str, Any]:
    """Offline detector over recorded tool/model events (scripted or live)."""
    ledger = CallLedger()
    details: list[dict[str, Any]] = []
    for event in events or []:
        if not isinstance(event, dict):
            continue
        event_type = str(event.get("event_type") or "")
        if event_type not in {"tool_call", "model_call", "connector_query", "token_burn"}:
            continue
        payload = event.get("payload") if isinstance(event.get("payload"), dict) else {}
        operation = str(
            payload.get("tool")
            or payload.get("operation")
            or payload.get("connector_id")
            or event_type
        )
        fingerprint_src = {
            "stage": payload.get("stage") or event.get("stage"),
            "tool": payload.get("tool"),
            "operation": payload.get("operation"),
            "query": payload.get("query"),
            "model": payload.get("model"),
            "input_digest": payload.get("input_digest") or payload.get("digest"),
        }
        row = ledger.record(operation, fingerprint_src)
        if row["redundant"]:
            details.append(row)
    stats = ledger.stats()
    return {
        "kind": "redundant_call_detection",
        **stats,
        "redundant_details": details[:50],
        "note": "Identical operation fingerprints within a run are counted as redundant.",
    }
