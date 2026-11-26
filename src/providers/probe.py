"""Live connectivity checks for configured providers (settings Test only).

Probe success confirms reachability / listed model ids only. It never upgrades
``structured_json``, ``tools``, or ``streaming`` provenance (M2 rule).
"""

from __future__ import annotations

import json
import socket
import urllib.error
import urllib.request
from typing import Any, Callable, Mapping, Protocol

from providers.anthropic import ANTHROPIC_VERSION, DEFAULT_ANTHROPIC_BASE_URL
from providers.gemini import DEFAULT_GEMINI_BASE_URL
from providers.openai_compatible import DEFAULT_OPENAI_BASE_URL, NO_CREDENTIAL

FetchFn = Callable[[str, dict[str, str], float], tuple[int, bytes]]
_DEFAULT_TIMEOUT = 8.0


class _CredentialResolve(Protocol):
    def exists(self, reference: str) -> bool: ...

    def resolve(self, reference: str) -> Any: ...


def _default_fetch(url: str, headers: dict[str, str], timeout: float) -> tuple[int, bytes]:
    request = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return int(response.status), response.read()
    except urllib.error.HTTPError as exc:
        return int(exc.code), exc.read()


def _scripted_result(models: list[str]) -> dict[str, Any]:
    return {
        "ok": True,
        "models": list(models),
        "live": True,
        "detail": (
            "Scripted provider runs in process; no network check was needed. "
            "This is not a structured_json, tools, or streaming capability probe."
        ),
    }


def _connectivity_ok_detail(listed: list[str]) -> dict[str, Any]:
    return {
        "ok": True,
        "models": listed,
        "live": True,
        "detail": (
            "Live check listed models from the endpoint. "
            "This does not record structured_json, tools, or streaming capability."
        ),
    }


class OpenAICompatibleConnectivityProbe:
    """GET ``{base_url}/models`` with optional bearer auth; never echoes secrets.

    Also dispatches ``scripted`` short-circuit and native ``anthropic`` /
    ``gemini`` probes so Settings Test works for every workspace kind.
    """

    def __init__(
        self,
        providers: Mapping[str, Any],
        credentials: _CredentialResolve | None = None,
        *,
        timeout_seconds: float = _DEFAULT_TIMEOUT,
        fetch: FetchFn | None = None,
    ) -> None:
        self._providers = providers
        self._credentials = credentials
        self._timeout = timeout_seconds
        self._fetch = fetch or _default_fetch

    def check(self, name: str, *, kind: str, locality: str, models: list[str]) -> dict[str, Any] | None:
        if kind == "scripted":
            return _scripted_result(models)
        if kind == "anthropic":
            return self._check_anthropic(name, models=models)
        if kind == "gemini":
            return self._check_gemini(name, models=models)
        if kind != "openai_compatible":
            return {
                "ok": False,
                "code": "network",
                "live": True,
                "detail": f"No connectivity probe is registered for kind {kind!r}.",
            }
        return self._check_openai_compatible(name, locality=locality, models=models)

    def _resolve_token(self, reference: str | None, *, remote_placeholder: bool) -> tuple[str | None, dict[str, Any] | None]:
        if reference is None:
            if remote_placeholder:
                return NO_CREDENTIAL, None
            return None, None
        if self._credentials is None or not self._credentials.exists(reference):
            return None, {
                "ok": False,
                "code": "auth",
                "live": True,
                "detail": "The credential reference is not stored; add it under Credentials before testing.",
            }
        try:
            credential = self._credentials.resolve(reference)
            return credential.reveal(), None
        except Exception:
            return None, {"ok": False, "code": "auth", "live": True, "detail": "The credential could not be resolved."}

    def _fetch_status(self, url: str, headers: dict[str, str]) -> tuple[int, bytes] | dict[str, Any]:
        try:
            return self._fetch(url, headers, self._timeout)
        except TimeoutError:
            return {
                "ok": False,
                "code": "network",
                "live": True,
                "detail": f"The request timed out after {self._timeout:g} seconds.",
            }
        except urllib.error.URLError:
            return {"ok": False, "code": "network", "live": True, "detail": "Could not connect to the base URL."}
        except socket.timeout:
            return {
                "ok": False,
                "code": "network",
                "live": True,
                "detail": f"The request timed out after {self._timeout:g} seconds.",
            }
        except OSError:
            return {"ok": False, "code": "network", "live": True, "detail": "Could not connect to the base URL."}

    def _http_failure(self, status: int) -> dict[str, Any]:
        if status in (401, 403):
            return {
                "ok": False,
                "code": "auth",
                "live": True,
                "detail": f"The endpoint refused the credential (HTTP {status}).",
            }
        return {
            "ok": False,
            "code": "network",
            "live": True,
            "detail": f"The models endpoint returned HTTP {status}.",
        }

    def _missing_models(self, listed: list[str], models: list[str]) -> dict[str, Any] | None:
        if not models:
            return None
        missing = [item for item in models if item not in listed]
        if not missing:
            return None
        return {
            "ok": False,
            "code": "model_missing",
            "models": listed,
            "live": True,
            "detail": f"Routing names model(s) not returned by the server: {', '.join(missing)}.",
        }

    def _check_openai_compatible(self, name: str, *, locality: str, models: list[str]) -> dict[str, Any]:
        provider = self._providers.get(name)
        if provider is None:
            return {"ok": False, "code": "network", "live": True, "detail": "The provider name is not in the workspace configuration."}
        base_url = getattr(provider, "base_url", None) or DEFAULT_OPENAI_BASE_URL
        base_url = base_url.rstrip("/")
        reference = getattr(provider, "credential", None)
        token, err = self._resolve_token(reference, remote_placeholder=(locality == "remote"))
        if err is not None:
            return err
        headers: dict[str, str] = {"Accept": "application/json"}
        if token is not None:
            headers["Authorization"] = f"Bearer {token}"
        result = self._fetch_status(f"{base_url}/models", headers)
        if isinstance(result, dict):
            return result
        status, body = result
        if status >= 400:
            return self._http_failure(status)
        listed = _openai_model_ids(body)
        if listed is None:
            return {
                "ok": False,
                "code": "network",
                "live": True,
                "detail": "The models response was not a recognizable JSON model list.",
            }
        missing = self._missing_models(listed, models)
        if missing is not None:
            return missing
        return _connectivity_ok_detail(listed)

    def _check_anthropic(self, name: str, *, models: list[str]) -> dict[str, Any]:
        provider = self._providers.get(name)
        if provider is None:
            return {"ok": False, "code": "network", "live": True, "detail": "The provider name is not in the workspace configuration."}
        base_url = (getattr(provider, "base_url", None) or DEFAULT_ANTHROPIC_BASE_URL).rstrip("/")
        reference = getattr(provider, "credential", None)
        token, err = self._resolve_token(reference, remote_placeholder=False)
        if err is not None:
            return err
        if token is None:
            return {
                "ok": False,
                "code": "auth",
                "live": True,
                "detail": "Anthropic remote probes require a stored credential reference.",
            }
        headers = {
            "Accept": "application/json",
            "x-api-key": token,
            "anthropic-version": ANTHROPIC_VERSION,
        }
        result = self._fetch_status(f"{base_url}/v1/models", headers)
        if isinstance(result, dict):
            return result
        status, body = result
        if status >= 400:
            return self._http_failure(status)
        listed = _openai_model_ids(body)
        if listed is None:
            return {
                "ok": False,
                "code": "network",
                "live": True,
                "detail": "The Anthropic models response was not a recognizable JSON model list.",
            }
        missing = self._missing_models(listed, models)
        if missing is not None:
            return missing
        return _connectivity_ok_detail(listed)

    def _check_gemini(self, name: str, *, models: list[str]) -> dict[str, Any]:
        provider = self._providers.get(name)
        if provider is None:
            return {"ok": False, "code": "network", "live": True, "detail": "The provider name is not in the workspace configuration."}
        base_url = (getattr(provider, "base_url", None) or DEFAULT_GEMINI_BASE_URL).rstrip("/")
        reference = getattr(provider, "credential", None)
        token, err = self._resolve_token(reference, remote_placeholder=False)
        if err is not None:
            return err
        if token is None:
            return {
                "ok": False,
                "code": "auth",
                "live": True,
                "detail": "Gemini remote probes require a stored credential reference.",
            }
        headers = {
            "Accept": "application/json",
            "x-goog-api-key": token,
        }
        result = self._fetch_status(f"{base_url}/v1beta/models", headers)
        if isinstance(result, dict):
            return result
        status, body = result
        if status >= 400:
            return self._http_failure(status)
        listed = _gemini_model_ids(body)
        if listed is None:
            return {
                "ok": False,
                "code": "network",
                "live": True,
                "detail": "The Gemini models response was not a recognizable JSON model list.",
            }
        # Routed ids may be short names (gemini-2.0-flash) while the API lists models/gemini-…
        normalized = {_gemini_short_name(item) for item in listed}
        missing = []
        for item in models:
            if item not in listed and item not in normalized and f"models/{item}" not in listed:
                missing.append(item)
        if missing:
            return {
                "ok": False,
                "code": "model_missing",
                "models": listed,
                "live": True,
                "detail": f"Routing names model(s) not returned by the server: {', '.join(missing)}.",
            }
        return _connectivity_ok_detail(listed)


# Back-compat alias used by application.py / tests.
WorkspaceConnectivityProbe = OpenAICompatibleConnectivityProbe


def _openai_model_ids(raw: bytes) -> list[str] | None:
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    data = payload.get("data")
    if not isinstance(data, list):
        return None
    found: list[str] = []
    for item in data:
        if isinstance(item, dict) and isinstance(item.get("id"), str):
            found.append(item["id"])
    return found


def _gemini_model_ids(raw: bytes) -> list[str] | None:
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    data = payload.get("models")
    if not isinstance(data, list):
        return None
    found: list[str] = []
    for item in data:
        if isinstance(item, dict) and isinstance(item.get("name"), str):
            found.append(item["name"])
    return found


def _gemini_short_name(name: str) -> str:
    if name.startswith("models/"):
        return name[len("models/") :]
    return name
