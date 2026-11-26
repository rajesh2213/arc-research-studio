"""Deterministic result cache with hit-rate instrumentation ().

Caches keyed by operation + canonical fingerprint of inputs. Does not authorize
network or spend; it only avoids repeating identical local work.
"""

from __future__ import annotations

import hashlib
import json
import threading
from typing import Any, Callable


def fingerprint_payload(payload: Any) -> str:
    """Stable SHA-256 over canonical JSON (or string form)."""
    if isinstance(payload, str):
        raw = payload.encode("utf-8")
    else:
        raw = json.dumps(payload, sort_keys=True, default=str, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class ResultCache:
    """Thread-safe in-process cache with hit/miss counters."""

    def __init__(self, *, max_entries: int = 256) -> None:
        self._max = max(1, int(max_entries))
        self._store: dict[str, Any] = {}
        self._order: list[str] = []
        self._hits = 0
        self._misses = 0
        self._lock = threading.Lock()

    def clear(self) -> None:
        with self._lock:
            self._store.clear()
            self._order.clear()
            self._hits = 0
            self._misses = 0

    def stats(self) -> dict[str, Any]:
        with self._lock:
            total = self._hits + self._misses
            rate = (self._hits / total) if total else None
            return {
                "hits": self._hits,
                "misses": self._misses,
                "entries": len(self._store),
                "max_entries": self._max,
                "hit_rate": rate,
                "instrumented": True,
            }

    def get(self, key: str) -> tuple[bool, Any]:
        with self._lock:
            if key in self._store:
                self._hits += 1
                return True, self._store[key]
            self._misses += 1
            return False, None

    def put(self, key: str, value: Any) -> None:
        with self._lock:
            if key not in self._store and len(self._store) >= self._max and self._order:
                oldest = self._order.pop(0)
                self._store.pop(oldest, None)
            if key not in self._store:
                self._order.append(key)
            self._store[key] = value

    def cache_key(self, operation: str, payload: Any) -> str:
        return f"{operation}:{fingerprint_payload(payload)}"

    def get_or_compute(
        self,
        operation: str,
        payload: Any,
        compute: Callable[[], Any],
    ) -> dict[str, Any]:
        key = self.cache_key(operation, payload)
        hit, value = self.get(key)
        if hit:
            return {"hit": True, "key": key, "value": value, "stats": self.stats()}
        value = compute()
        self.put(key, value)
        return {"hit": False, "key": key, "value": value, "stats": self.stats()}


                                                                 
DEFAULT_RESULT_CACHE = ResultCache()
