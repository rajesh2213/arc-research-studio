"""Per-launch access for the local API (API-02).

The token exists only in this process. The launcher prints it once. It is not
written to a workspace, a credential store, or an HTTP response. A new server
draws a new token. Shutdown retires the previous one.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
from dataclasses import dataclass

from api.errors import ApiError

_LOOPBACK = frozenset({"127.0.0.1", "::1"})
_WILDCARD = frozenset({"0.0.0.0", "::", ""})


@dataclass(frozen=True)
class BindDecision:
    host: str
    warning: str | None


def new_launch_token() -> str:
    return secrets.token_urlsafe(32)


def token_matches(expected: str, presented: str) -> bool:
    """Compare two tokens without revealing a shared prefix through an early return."""
    if not isinstance(presented, str) or not presented or len(presented) > 512 or "\x00" in presented:
        return False
    left = hashlib.sha256(expected.encode("utf-8")).digest()
    right = hashlib.sha256(presented.encode("utf-8")).digest()
    return hmac.compare_digest(left, right)


def resolve_bind(host: str, *, allow_remote: bool) -> BindDecision:
    """Choose a listen address. Wildcard addresses are refused. Other addresses need an explicit opt-in."""
    normalized = (host or "").strip().lower()
    if normalized == "localhost":
        normalized = "127.0.0.1"
    if normalized in _WILDCARD:
        raise ApiError(400, "bind_not_allowed", "a wildcard address is not a bind target")
    if normalized in _LOOPBACK:
        return BindDecision(normalized, None)
    if not allow_remote:
        raise ApiError(400, "bind_not_allowed", "a non-loopback bind needs an explicit opt-in")
    warning = (
        f"WARNING: ARC is listening on {normalized}. Other devices on this network may reach this process. "
        "A launch token does not make that exposure safe."
    )
    return BindDecision(normalized, warning)


def allowed_hosts(bind_host: str) -> frozenset[str]:
    """Hostnames this process will accept. A non-loopback bind accepts only its own address."""
    if bind_host in _LOOPBACK:
        return frozenset({"127.0.0.1", "localhost", "::1", "[::1]"})
    if ":" in bind_host:
        return frozenset({bind_host, f"[{bind_host}]"})
    return frozenset({bind_host})
