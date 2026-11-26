"""Simple minimum-interval rate limiter for scholarly connectors."""

from __future__ import annotations

import threading
import time


class MinIntervalLimiter:
    """Enforce at least ``min_interval_s`` between successful wait() calls."""

    def __init__(self, min_interval_s: float = 3.0) -> None:
        self.min_interval_s = max(0.0, float(min_interval_s))
        self._lock = threading.Lock()
        self._last = 0.0

    def wait(self) -> float:
        """Block until the interval has elapsed. Returns seconds slept."""
        with self._lock:
            now = time.monotonic()
            delay = self.min_interval_s - (now - self._last)
            if delay > 0:
                time.sleep(delay)
                slept = delay
            else:
                slept = 0.0
            self._last = time.monotonic()
            return slept
