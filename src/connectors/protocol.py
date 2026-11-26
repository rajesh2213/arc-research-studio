"""Scholarly connector protocol ().

Connectors discover, fetch, and parse sources. They do not bypass paywalls and
do not enable live network by themselves — the fabric enforces grants and gates.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class ScholarlyConnector(Protocol):
    """Minimal search / fetch / parse surface for federated literature sources."""

    connector_id: str
    supports: tuple[str, ...]

    def search(self, query: str, *, limit: int = 5, **kwargs: Any) -> dict[str, Any]:
        """Return normalized hit rows for ``query`` (may be empty)."""

    def fetch(self, external_id: str, *, want_full_text: bool = False, **kwargs: Any) -> dict[str, Any]:
        """Retrieve metadata and optionally full text/PDF bytes when permitted."""

    def parse(self, document: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        """Parse a fetched document into structured fields + quotable text."""
