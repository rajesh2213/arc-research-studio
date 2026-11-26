"""Native Google Gemini generateContent provider (``kind=gemini``).

Uses the official Gemini REST protocol via ``httpx`` — not OpenAI chat
completions. OpenRouter Gemini routes remain ``kind=openai_compatible``.

Structured output: ``generationConfig.responseMimeType=application/json`` plus
the Pydantic JSON schema in ``systemInstruction``. The adapter validates the
returned JSON with Pydantic. OpenAI ``response_format`` modes are not used.

Adapter capabilities (M2): ``text`` and ``structured_json`` only. Tools,
streaming, vision, and embeddings are not implemented and must not be claimed.
"""

from __future__ import annotations

import json
import math
from typing import Any
from urllib.parse import quote

import httpx
from pydantic import BaseModel

from credentials.errors import CredentialError, CredentialNotFound
from credentials.reference import is_reference
from credentials.secret import Credential
from providers.base import Completion, Locality, ModelIdentity, ModelProvider, ProviderError, Usage
from providers.openai_compatible import chat_messages

DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com"


class GeminiProvider(ModelProvider):
    """One model on one Gemini generateContent endpoint."""

    requires_authorization = True

    def __init__(
        self,
        *,
        provider: str,
        model: str,
        locality: Locality,
        base_url: str | None = None,
        credential: Credential | None = None,
        credential_reference: str | None = None,
        credentials: Any = None,
        timeout_seconds: float = 60.0,
        context_length: int | None = None,
        temperature: float = 0.0,
        max_output_tokens: int | None = None,
        http_client: Any = None,
        authorizer: Any = None,
        budget: Any = None,
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be non-empty text")
        if base_url is None and locality == "local":
            raise ValueError("a local gemini provider needs base_url")
        if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)) or not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be a positive number")
        if max_output_tokens is not None and (isinstance(max_output_tokens, bool) or max_output_tokens < 1):
            raise ValueError("max_output_tokens must be a positive integer or None")
        if credential is not None and not isinstance(credential, Credential):
            raise TypeError("credential must be a Credential")
        if credential_reference is not None:
            if credential is not None:
                raise ValueError("give either credential or credential_reference, not both")
            if not is_reference(credential_reference):
                raise ValueError("credential_reference must be a credential reference name")
            if not (callable(getattr(credentials, "resolve", None)) and callable(getattr(credentials, "exists", None))):
                raise TypeError("credential_reference needs credentials=, a resolver with exists() and resolve()")
            if not credentials.exists(credential_reference):
                raise CredentialNotFound(
                    f"provider {provider!r} references credential {credential_reference!r}, which is not stored",
                    reference=credential_reference,
                )
        elif credentials is not None:
            raise ValueError("credentials= is only used with credential_reference")
        super().__init__(
            ModelIdentity(
                provider=provider,
                kind="gemini",
                model=model,
                locality=locality,
                context_length=context_length,
            ),
            authorizer=authorizer,
            budget=budget,
        )
        self.base_url = (base_url or DEFAULT_GEMINI_BASE_URL).rstrip("/")
        self.timeout_seconds = float(timeout_seconds)
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.credential_reference = credential_reference
        self._credential = credential
        self._credentials = credentials
        self._http_client = http_client

    @property
    def output_token_limit(self) -> int | None:
        return self.max_output_tokens

    def __repr__(self) -> str:
        return f"GeminiProvider(provider={self.identity.provider!r}, model={self.identity.model!r}, base_url={self.base_url!r})"

    def _resolve_api_key(self) -> str | None:
        credential = self._credential
        if self.credential_reference is not None:
            code: str | None = None
            try:
                credential = self._credentials.resolve(self.credential_reference)
            except CredentialError as exc:
                code = exc.code
            if code is not None or not isinstance(credential, Credential):
                raise ProviderError(
                    "credential_unavailable",
                    f"credential {self.credential_reference!r} could not be resolved ({code or 'not a Credential'})",
                    identity=self.identity,
                )
            self._credential, self._credentials = None, None
            return credential.reveal()
        if credential is not None:
            return credential.reveal()
        return None

    def _client(self) -> httpx.Client:
        if self._http_client is not None:
            return self._http_client
        self._http_client = httpx.Client(timeout=self.timeout_seconds)
        return self._http_client

    def build_request(self, schema: type[BaseModel], value: Any) -> dict[str, Any]:
        """generateContent body. Contains no credential."""
        messages = chat_messages(value)
        system_parts: list[str] = []
        contents: list[dict[str, Any]] = []
        for item in messages:
            role = item["role"]
            content = item["content"]
            if role == "system":
                system_parts.append(content)
            elif role == "user":
                contents.append({"role": "user", "parts": [{"text": content}]})
            elif role == "assistant":
                contents.append({"role": "model", "parts": [{"text": content}]})
            else:
                raise ProviderError("invalid_input", "messages must use system, user, or assistant roles")
        if not contents:
            raise ProviderError("invalid_input", "gemini contents require at least one user or model turn")
        schema_note = (
            "Respond with one JSON object that conforms to this JSON schema. "
            "Do not wrap the object in markdown fences.\n"
            + json.dumps(schema.model_json_schema(), sort_keys=True, ensure_ascii=False)
        )
        system_parts.append(schema_note)
        generation: dict[str, Any] = {
            "temperature": self.temperature,
            "responseMimeType": "application/json",
        }
        if self.max_output_tokens is not None:
            generation["maxOutputTokens"] = self.max_output_tokens
        body: dict[str, Any] = {
            "contents": contents,
            "systemInstruction": {"parts": [{"text": "\n\n".join(system_parts)}]},
            "generationConfig": generation,
        }
        return body

    def _complete(self, schema: type[BaseModel], value: Any) -> Completion:
        try:
            body = self.build_request(schema, value)
        except ProviderError as exc:
            raise ProviderError(exc.code, exc.message, identity=self.identity) from None
        api_key = self._resolve_api_key()
        headers = {
            "content-type": "application/json",
            "accept": "application/json",
        }
        if api_key is not None:
            headers["x-goog-api-key"] = api_key
        model_path = quote(self.identity.model, safe="-._~")
        url = f"{self.base_url}/v1beta/models/{model_path}:generateContent"
        client = self._client()
        try:
            response = client.post(url, headers=headers, json=body, timeout=self.timeout_seconds)
        except httpx.TimeoutException:
            raise ProviderError(
                "timeout",
                f"no response within {self.timeout_seconds:g} seconds",
                identity=self.identity,
            ) from None
        except httpx.ConnectError:
            raise ProviderError("connection", "the endpoint could not be reached", identity=self.identity) from None
        except httpx.HTTPError:
            raise ProviderError("http_error", "the request failed", identity=self.identity) from None
        if response.status_code >= 400:
            code, message = self._status_failure(response.status_code)
            raise ProviderError(code, message, identity=self.identity, status_code=response.status_code)
        return _completion(response.content, self.identity)

    def _status_failure(self, status: int) -> tuple[str, str]:
        if status in (401, 403):
            return "authentication", f"the endpoint refused the credential (HTTP {status})"
        if status == 404:
            return "not_found", "the endpoint or model was not found (HTTP 404)"
        if status == 429:
            return "rate_limited", "the endpoint is rate limiting requests (HTTP 429)"
        if status in (400, 422):
            return "bad_request", f"the endpoint rejected the request (HTTP {status})"
        if status >= 500:
            return "server_error", f"the endpoint failed (HTTP {status})"
        return "http_error", f"unexpected HTTP status {status}"


def _completion(raw: bytes, identity: ModelIdentity) -> Completion:
    payload: Any = None
    try:
        payload = json.loads(raw)
    except (ValueError, UnicodeDecodeError):
        raise ProviderError("malformed_response", "the response body is not JSON", identity=identity) from None
    if not isinstance(payload, dict):
        raise ProviderError("malformed_response", "the response body is not a JSON object", identity=identity)
    usage_meta = payload.get("usageMetadata")
    usage = (
        Usage.from_counts(
            usage_meta.get("promptTokenCount"),
            usage_meta.get("candidatesTokenCount"),
            usage_meta.get("totalTokenCount"),
        )
        if isinstance(usage_meta, dict)
        else Usage.unavailable()
    )
    model = payload.get("modelVersion") if isinstance(payload.get("modelVersion"), str) else None

    def fail(code: str, message: str) -> ProviderError:
        return ProviderError(code, message, identity=identity, usage=usage, response_model=model)

    if isinstance(payload.get("error"), dict):
        raise fail("server_error", "the response reports an error instead of a completion")
    candidates = payload.get("candidates")
    if not isinstance(candidates, list) or not candidates or not isinstance(candidates[0], dict):
        raise fail("malformed_response", "the response has no candidates")
    candidate = candidates[0]
    finish = candidate.get("finishReason")
    if finish == "MAX_TOKENS":
        raise fail("truncated", "the output was cut off at the token limit")
    if finish in ("SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT"):
        raise fail("refused", "the model refused the request")
    content = candidate.get("content")
    if not isinstance(content, dict):
        raise fail("empty_output", "the model returned no content")
    parts = content.get("parts")
    if not isinstance(parts, list) or not parts:
        raise fail("empty_output", "the model returned no content parts")
    texts: list[str] = []
    for part in parts:
        if isinstance(part, dict) and isinstance(part.get("text"), str):
            texts.append(part["text"])
    joined = "".join(texts).strip()
    if not joined:
        raise fail("empty_output", "the model returned no text content")
    return Completion(content=joined, usage=usage, response_model=model)


def gemini_provider_from_config(
    name: str,
    config: Any,
    *,
    model: str,
    credentials: Any = None,
    **options: Any,
) -> GeminiProvider:
    """Build the provider a workspace declares under ``providers.<name>`` with ``kind=gemini``."""
    if getattr(config, "kind", None) != "gemini":
        raise ValueError(f"provider {name!r} is not gemini")
    if "credential" in options or "credential_reference" in options:
        raise TypeError("workspace providers take credentials= (a resolver); the reference comes from the workspace")
    reference = getattr(config, "credential", None)
    if reference is not None and credentials is None:
        raise ValueError(f"provider {name!r} references credential {reference!r}; pass credentials= to resolve it")
    return GeminiProvider(
        provider=name,
        model=model,
        locality=config.locality,
        base_url=config.base_url,
        credential_reference=reference,
        credentials=credentials if reference is not None else None,
        **options,
    )
