"""Resolve an OpenAI-compatible API key without unintended environment fallback.

Product paths use a ``CredentialResolver`` (or an explicit key argument). Reading
``OPENAI_API_KEY`` from the environment is opt-in only via
``ARC_ALLOW_OPENAI_API_KEY_ENV=1`` for documented local migration. Model *names*
may still come from ``ARC_EVAL_MODEL`` / ``ARC_ANSWER_MODEL``; those are not secrets.
"""

from __future__ import annotations

import os
from typing import Any

from credentials.errors import CredentialError, CredentialNotFound
from credentials.secret import Credential

DEFAULT_OPENAI_REFERENCE = "openai-api-key"
ALLOW_ENV_FLAG = "ARC_ALLOW_OPENAI_API_KEY_ENV"
REFERENCE_ENV = "ARC_OPENAI_CREDENTIAL_REF"


class OpenAIKeyUnavailable(RuntimeError):
    """No usable OpenAI API key. The message never includes a secret value."""

    def __init__(self, reason: str = "openai_api_key_unavailable") -> None:
        self.reason = reason
        super().__init__(
            "OpenAI API key is not configured; store it under a credential reference "
            f"(default {DEFAULT_OPENAI_REFERENCE!r}) or pass api_key= explicitly. "
            f"Environment fallback requires {ALLOW_ENV_FLAG}=1."
        )


def openai_credential_reference() -> str:
    raw = os.environ.get(REFERENCE_ENV, "").strip()
    return raw or DEFAULT_OPENAI_REFERENCE


def env_fallback_allowed() -> bool:
    return os.environ.get(ALLOW_ENV_FLAG, "").strip() == "1"


def resolve_openai_api_key(
    *,
    api_key: str | None = None,
    credentials: Any | None = None,
    reference: str | None = None,
) -> str:
    """Return a non-empty API key string. Never logs or returns env values in errors.

    Order:
    1. Explicit ``api_key`` argument (caller-owned; not read from the environment here).
    2. ``credentials.resolve(reference)`` when a resolver is supplied.
    3. Opt-in ``OPENAI_API_KEY`` only when ``ARC_ALLOW_OPENAI_API_KEY_ENV=1``.
    """
    if isinstance(api_key, str) and api_key.strip():
        return api_key.strip()
    if api_key is not None and not (isinstance(api_key, str) and api_key.strip()):
        raise OpenAIKeyUnavailable("empty_explicit_api_key")

    name = reference or openai_credential_reference()
    if credentials is not None:
        resolve = getattr(credentials, "resolve", None)
        if not callable(resolve):
            raise OpenAIKeyUnavailable("invalid_credential_resolver")
        try:
            credential = resolve(name)
        except CredentialNotFound as exc:
            raise OpenAIKeyUnavailable("credential_not_found") from exc
        except CredentialError as exc:
            raise OpenAIKeyUnavailable(getattr(exc, "code", "credential_error") or "credential_error") from exc
        if isinstance(credential, Credential):
            value = credential.reveal()
            if isinstance(value, str) and value.strip():
                return value.strip()
            raise OpenAIKeyUnavailable("empty_credential")
        raise OpenAIKeyUnavailable("invalid_credential")

    if env_fallback_allowed():
        env_key = os.environ.get("OPENAI_API_KEY")
        if isinstance(env_key, str) and env_key.strip():
            return env_key.strip()
        raise OpenAIKeyUnavailable("env_fallback_empty")

    raise OpenAIKeyUnavailable("no_credential_source")
