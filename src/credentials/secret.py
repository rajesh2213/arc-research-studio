"""The one in-memory form of a credential value, and the registry redaction reads.

Every ``Credential`` is registered weakly while it is alive, so redaction can
find known values without ARC keeping another copy of them. Python strings
cannot be wiped, so a value lives until its last ``Credential`` and the SDK
client holding it are collected.
"""

from __future__ import annotations

import threading
import weakref
from typing import Any

_LIVE: "weakref.WeakSet[Credential]" = weakref.WeakSet()
_LOCK = threading.Lock()


class Credential:
    """A key handed to a provider by its caller. Its value never appears in ``repr``, ``str`` or errors."""

    __slots__ = ("_value", "__weakref__")

    def __init__(self, value: str) -> None:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("a credential must be non-empty text")
        self._value = value
        with _LOCK:
            _LIVE.add(self)

    def reveal(self) -> str:
        return self._value

    def __repr__(self) -> str:
        return "Credential(<redacted>)"

    __str__ = __repr__

    def __reduce__(self) -> Any:
        raise TypeError("credentials cannot be pickled")

    def __reduce_ex__(self, protocol: Any) -> Any:
        raise TypeError("credentials cannot be pickled or copied")


def live_values() -> list[str]:
    """Values of the credentials currently alive, longest first."""
    with _LOCK:
        values = {item._value for item in list(_LIVE)}
    return sorted(values, key=len, reverse=True)
