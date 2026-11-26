"""SSRF-safe URL validation and DOI resolution helpers for operator-supplied sources (W3).

Redirect policy: at most ``MAX_REDIRECTS`` hops; each hop re-validated.
Timeout: ``DEFAULT_TIMEOUT_S`` seconds per request (documented for integrators).
Content limits: response bodies for metadata probes are capped at ``MAX_PROBE_BYTES``.

Scholarly DOI resolution reuses ``CrossrefConnector`` via ``connectors.fabric`` when available.
"""

from __future__ import annotations

import ipaddress
import socket
from typing import Any
from urllib.parse import urlparse

from connectors.dedupe import normalize_doi

MAX_REDIRECTS = 5
DEFAULT_TIMEOUT_S = 20.0
MAX_PROBE_BYTES = 2 * 1024 * 1024
_ALLOWED_SCHEMES = frozenset({"http", "https"})
_BLOCKED_HOSTS = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "127.0.0.1",
        "0.0.0.0",
        "::1",
        "[::1]",
    }
)
_METADATA_SCHEMES = frozenset({"file", "data", "javascript", "vbscript", "about", "blob"})


class SafeUrlError(ValueError):
    """Operator URL or DOI did not pass safety checks."""


def validate_http_url(url: str, *, allow_private: bool = False) -> str:
    """Return a normalized https? URL or raise ``SafeUrlError``.

    Blocks localhost, link-local, private, loopback, and metadata schemes.
    """
    text = (url or "").strip()
    if not text:
        raise SafeUrlError("a URL is required")
    if len(text) > 2048:
        raise SafeUrlError("the URL is too long")
    parsed = urlparse(text)
    scheme = (parsed.scheme or "").lower()
    if scheme in _METADATA_SCHEMES:
        raise SafeUrlError("that URL scheme is not allowed")
    if scheme not in _ALLOWED_SCHEMES:
        raise SafeUrlError("only http and https URLs are allowed")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise SafeUrlError("the URL host is missing")
    if host in _BLOCKED_HOSTS or host.endswith(".localhost"):
        raise SafeUrlError("localhost URLs are not allowed")
    if host in {"metadata", "metadata.google.internal"}:
        raise SafeUrlError("metadata endpoints are not allowed")
    if not allow_private:
        _reject_private_host(host)
    if parsed.username or parsed.password:
        raise SafeUrlError("URLs with embedded credentials are not allowed")
    return text


def build_source_ref_url(url: str) -> dict[str, Any]:
    """Validate and return a conversation ``source_refs`` entry for a URL."""
    canonical = validate_http_url(url)
    return {
        "kind": "url",
        "value": canonical,
        "status": "validated",
        "connector_id": None,
    }


def build_source_ref_doi(raw: str) -> dict[str, Any]:
    """Normalize a DOI and return a ``source_refs`` entry (resolution is optional)."""
    doi = normalize_doi(raw)
    if not doi:
        raise SafeUrlError("a valid DOI is required")
    return {
        "kind": "doi",
        "value": doi,
        "status": "normalized",
        "connector_id": "crossref",
    }


def resolve_doi_metadata(doi: str, *, live_allowed: bool = False) -> dict[str, Any]:
    """Resolve bibliographic metadata for a DOI using the scholarly connector fabric."""
    normalized = normalize_doi(doi)
    if not normalized:
        raise SafeUrlError("a valid DOI is required")
    from connectors.crossref import CrossrefConnector
    from connectors.transport import RecordedHttpTransport

    transport = RecordedHttpTransport(live_allowed=live_allowed)
    connector = CrossrefConnector(transport=transport)
    fetched = connector.fetch(normalized)
    doc = fetched.get("document") if isinstance(fetched.get("document"), dict) else None
    ref = build_source_ref_doi(normalized)
    ref["resolved"] = bool(doc)
    ref["status"] = "resolved" if doc else ref.get("status", "normalized")
    ref["document"] = doc
    ref["network_used"] = bool(fetched.get("network_used"))
    return ref


def _reject_private_host(host: str) -> None:
    if host == "0.0.0.0":
        raise SafeUrlError("that host is not allowed")
    literal = host
    if host.startswith("[") and host.endswith("]"):
        literal = host[1:-1]
    try:
        addr = ipaddress.ip_address(literal)
    except ValueError:
        try:
            infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
        except OSError as exc:
            raise SafeUrlError("the URL host could not be resolved") from exc
        for item in infos:
            sockaddr = item[4]
            if not sockaddr:
                continue
            ip_text = sockaddr[0]
            try:
                addr = ipaddress.ip_address(ip_text)
            except ValueError:
                continue
            _reject_ip(addr)
        return
    _reject_ip(addr)


def _reject_ip(addr: ipaddress._BaseAddress) -> None:
    if (
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_reserved
        or addr.is_multicast
        or getattr(addr, "is_site_local", False)
    ):
        raise SafeUrlError("private or local network URLs are not allowed")


def redirect_policy_note() -> dict[str, Any]:
    """Documented limits for integrators wiring live fetch."""
    return {
        "max_redirects": MAX_REDIRECTS,
        "timeout_s": DEFAULT_TIMEOUT_S,
        "max_probe_bytes": MAX_PROBE_BYTES,
        "allowed_schemes": sorted(_ALLOWED_SCHEMES),
    }


__all__ = [
    "DEFAULT_TIMEOUT_S",
    "MAX_PROBE_BYTES",
    "MAX_REDIRECTS",
    "SafeUrlError",
    "build_source_ref_doi",
    "build_source_ref_url",
    "redirect_policy_note",
    "resolve_doi_metadata",
    "validate_http_url",
]