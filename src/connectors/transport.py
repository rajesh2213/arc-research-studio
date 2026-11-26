"""HTTP transport with recorded fixtures and optional live probe ().

Live sockets open only when ``live_allowed`` is True. CI uses fixtures.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

LIVE_ENV = "ARC_ARXIV_LIVE"                                              
SCHOLARLY_LIVE_ENV = "ARC_SCHOLARLY_LIVE"                                
DEFAULT_USER_AGENT = "ARC-research/0.1 (scholarly connector; +https://github.com/rajesh2213/arc)"


def live_probe_enabled() -> bool:
    """True only when an explicit live-probe environment flag is set."""
    return os.environ.get(SCHOLARLY_LIVE_ENV, "").strip() == "1" or os.environ.get(LIVE_ENV, "").strip() == "1"


def fixture_key(method: str, url: str, body: bytes | None = None) -> str:
    payload = body.decode("utf-8", errors="replace") if body else ""
    return f"{method.upper()} {url}\n{payload}".strip()


class RecordedHttpTransport:
    """Serve recorded responses; optionally fall through to live HTTP."""

    def __init__(
        self,
        *,
        fixtures: dict[str, dict[str, Any]] | None = None,
        fixture_dir: Path | None = None,
        live_allowed: bool = False,
        timeout_s: float = 20.0,
        user_agent: str = DEFAULT_USER_AGENT,
        opener: Callable[..., Any] | None = None,
    ) -> None:
        self.fixtures = dict(fixtures or {})
        if fixture_dir is not None:
            self.fixtures.update(load_fixture_dir(fixture_dir))
        self.live_allowed = bool(live_allowed)
        self.timeout_s = float(timeout_s)
        self.user_agent = user_agent
        self._opener = opener or urlopen
        self.calls: list[dict[str, Any]] = []

    def request(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        data: bytes | None = None,
        query: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        full_url = url
        if query:
            sep = "&" if "?" in url else "?"
            full_url = f"{url}{sep}{urlencode(query, doseq=True)}"
        key = fixture_key(method, full_url, data)
                                                                             
        alt_keys = [key, fixture_key(method, full_url.split("?", 1)[-1] if "?" in full_url else full_url, data)]
        for candidate in list(self.fixtures):
            if candidate in alt_keys or full_url in candidate or candidate.endswith(full_url):
                recorded = dict(self.fixtures[candidate])
                self.calls.append({"method": method, "url": full_url, "source": "fixture"})
                return {
                    "status": int(recorded.get("status") or 200),
                    "headers": dict(recorded.get("headers") or {}),
                    "body": recorded.get("body") if isinstance(recorded.get("body"), (bytes, bytearray)) else str(recorded.get("body") or "").encode("utf-8"),
                    "url": full_url,
                    "network_used": False,
                    "from_cache": True,
                    "source": "fixture",
                }

                                                                                   
        for recorded in self.fixtures.values():
            if not isinstance(recorded, dict):
                continue
            needles = [
                recorded.get("url"),
                recorded.get("match_url"),
                recorded.get("match_contains"),
            ]
            matched = False
            for needle in needles:
                if not needle:
                    continue
                if needle == full_url or str(needle) in full_url:
                    matched = True
                    break
            if not matched:
                continue
            self.calls.append({"method": method, "url": full_url, "source": "fixture"})
            body = recorded.get("body")
            return {
                "status": int(recorded.get("status") or 200),
                "headers": dict(recorded.get("headers") or {}),
                "body": body if isinstance(body, (bytes, bytearray)) else str(body or "").encode("utf-8"),
                "url": full_url,
                "network_used": False,
                "from_cache": True,
                "source": "fixture",
            }

        if not self.live_allowed:
            self.calls.append({"method": method, "url": full_url, "source": "denied_live"})
            return {
                "status": 0,
                "headers": {},
                "body": b"",
                "url": full_url,
                "network_used": False,
                "from_cache": False,
                "source": "live_disabled",
                "error": "live_network_disabled",
            }

        req_headers = {"User-Agent": self.user_agent, **(headers or {})}
        request = Request(full_url, data=data, headers=req_headers, method=method.upper())
        try:
            with self._opener(request, timeout=self.timeout_s) as response:
                body = response.read()
                status = getattr(response, "status", None) or response.getcode()
                resp_headers = dict(getattr(response, "headers", {}) or {})
        except HTTPError as exc:
            body = exc.read() if hasattr(exc, "read") else b""
            self.calls.append({"method": method, "url": full_url, "source": "live_http_error"})
            return {
                "status": int(exc.code),
                "headers": dict(getattr(exc, "headers", {}) or {}),
                "body": body if isinstance(body, (bytes, bytearray)) else b"",
                "url": full_url,
                "network_used": True,
                "from_cache": False,
                "source": "live",
                "error": "http_error",
            }
        except URLError:
            self.calls.append({"method": method, "url": full_url, "source": "live_url_error"})
            return {
                "status": 0,
                "headers": {},
                "body": b"",
                "url": full_url,
                "network_used": True,
                "from_cache": False,
                "source": "live",
                "error": "url_error",
            }

        self.calls.append({"method": method, "url": full_url, "source": "live"})
        return {
            "status": int(status),
            "headers": resp_headers,
            "body": body if isinstance(body, (bytes, bytearray)) else bytes(body),
            "url": full_url,
            "network_used": True,
            "from_cache": False,
            "source": "live",
        }


def load_fixture_dir(path: Path) -> dict[str, dict[str, Any]]:
    """Load ``*.json`` fixture files: each has match_url/url, status, body (str)."""
    out: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return out
    for file in sorted(path.glob("*.json")):
        data = json.loads(file.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            continue
        url = str(data.get("match_url") or data.get("url") or "")
        method = str(data.get("method") or "GET")
        key = fixture_key(method, url)
        body = data.get("body")
        if isinstance(body, str):
            data = {**data, "body": body.encode("utf-8")}
        out[key] = data
        out[file.stem] = data
    return out
