"""Chat-completions provider for OpenAI-compatible endpoints: cloud services and local servers.

The ``openai`` SDK (a core dependency) supplies the transport, the bearer
header, the timeout and HTTP status errors. The response body is read and
checked here, because servers differ in the optional fields they return and the
SDK passes some malformed bodies through unchanged.

Every call needs an ``authorizer`` (``permissions.PermissionAuthorizer``); without
one every call is refused with ``permission_denied`` before any request.

Credentials: a ``Credential`` given directly, or a ``credential_reference`` with
a ``credentials`` resolver (``credentials.CredentialResolver``). A reference is
checked to exist at construction and resolved only when the first authorised
call builds the SDK client, so a refused call never reads the store. Workspace
providers are built by ``provider_from_config``, which takes only the resolver.

Settings come only from the constructor. The API key, base URL, organisation
and project are never taken from ``OPENAI_*`` environment variables, and a set
``OPENAI_CUSTOM_HEADERS`` is refused rather than forwarded. Retries are off;
retry and fallback policy belong to routing.

Structured output modes:
  - ``json_schema`` sends ``response_format={"type": "json_schema", ...}`` with
    ``strict`` false; a server that rejects it fails with ``bad_request``.
  - ``json_object`` sends ``{"type": "json_object"}`` and states the schema in
    the system message, for servers without JSON-schema support.
Either way the reply is validated against the schema here.
"""

from __future__ import annotations

import json
import math
import os
from typing import Any, Literal

import openai
from pydantic import BaseModel

from credentials.errors import CredentialError, CredentialNotFound
from credentials.reference import is_reference
from credentials.secret import Credential
from providers.base import Completion, Locality, ModelIdentity, ModelProvider, ProviderError, Usage

DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
NO_CREDENTIAL = "not-required"
StructuredMode = Literal["json_schema", "json_object"]
_ROLES = frozenset({"system", "user", "assistant"})


def chat_messages(value: Any) -> list[dict[str, str]]:
    """Chat messages for a graph input.

    A dict becomes a system message from ``instructions`` and a user message
    holding the remaining keys as sorted JSON; a string becomes one user
    message; a list of ``{"role", "content"}`` messages is used as given.
    """
    if isinstance(value, str):
        return [{"role": "user", "content": value}]
    if isinstance(value, dict):
        rest = dict(value)
        instructions = rest.pop("instructions", None)
        if instructions is not None and not isinstance(instructions, str):
            raise ProviderError("invalid_input", "instructions must be text")
        messages = [{"role": "system", "content": instructions}] if instructions else []
        messages.append({"role": "user", "content": json.dumps(rest, sort_keys=True, ensure_ascii=False, default=_jsonable)})
        return messages
    if isinstance(value, list) and value:
        messages = []
        for item in value:
            if (
                not isinstance(item, dict)
                or set(item) != {"role", "content"}
                or item["role"] not in _ROLES
                or not isinstance(item["content"], str)
            ):
                raise ProviderError("invalid_input", "messages must be {role, content} objects with text content")
            messages.append(dict(item))
        return messages
    raise ProviderError("invalid_input", "input must be text, a dict or a list of messages")


def _jsonable(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, (set, frozenset)):
        return sorted(value, key=repr)
    return str(value)


class OpenAICompatibleProvider(ModelProvider):
    """One model on one OpenAI-compatible endpoint.

    Adapter capabilities (M2): ``text`` and ``structured_json`` only. Chat-completions
    transport here does not implement tools, streaming, vision, embeddings, or rerank;
    those are never claimed from the kind name or a successful ``/models`` probe.
    """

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
        structured_output: StructuredMode = "json_schema",
        temperature: float = 0.0,
        max_output_tokens: int | None = None,
        http_client: Any = None,
        authorizer: Any = None,
        budget: Any = None,
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be non-empty text")
        if base_url is None and locality == "local":
            raise ValueError("a local provider needs base_url")
        if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)) or not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be a positive number")
        if structured_output not in ("json_schema", "json_object"):
            raise ValueError("structured_output must be json_schema or json_object")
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
        if os.environ.get("OPENAI_CUSTOM_HEADERS") is not None:
            raise ValueError("OPENAI_CUSTOM_HEADERS is set; ARC does not forward headers from the environment")
        super().__init__(
            ModelIdentity(
                provider=provider,
                kind="openai_compatible",
                model=model,
                locality=locality,
                context_length=context_length,
            ),
            authorizer=authorizer,
            budget=budget,
        )
        self.base_url = (base_url or DEFAULT_OPENAI_BASE_URL).rstrip("/")
        self.timeout_seconds = float(timeout_seconds)
        self.structured_output = structured_output
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.credential_reference = credential_reference
        self._credential = credential
        self._credentials = credentials
        self._http_client = http_client
        self._client: openai.OpenAI | None = None

    def _openai(self) -> openai.OpenAI:
        """The SDK client, built on the first authorised call; a referenced credential is resolved here."""
        if self._client is not None:
            return self._client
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
        client = openai.OpenAI(
            api_key=credential.reveal() if credential is not None else NO_CREDENTIAL,
            base_url=self.base_url,
            timeout=self.timeout_seconds,
            max_retries=0,
            http_client=self._http_client,
        )
        client.organization = None
        client.project = None
        self._client, self._credential, self._credentials = client, None, None
        return client

    @property
    def output_token_limit(self) -> int | None:
        """Sent as ``max_tokens`` with every request, so a conforming server cannot exceed it."""
        return self.max_output_tokens

    def __repr__(self) -> str:
        return f"OpenAICompatibleProvider(provider={self.identity.provider!r}, model={self.identity.model!r}, base_url={self.base_url!r})"

    def build_request(self, schema: type[BaseModel], value: Any) -> dict[str, Any]:
        """The chat-completions body for one call. Contains no credential."""
        messages = chat_messages(value)
        json_schema = schema.model_json_schema()
        if self.structured_output == "json_schema":
            response_format: dict[str, Any] = {
                "type": "json_schema",
                "json_schema": {"name": schema.__name__, "schema": json_schema, "strict": False},
            }
        else:
            response_format = {"type": "json_object"}
            note = (
                "Respond with one JSON object that conforms to this JSON schema:\n"
                + json.dumps(json_schema, sort_keys=True, ensure_ascii=False)
            )
            if messages[0]["role"] == "system":
                messages[0] = {"role": "system", "content": messages[0]["content"] + "\n\n" + note}
            else:
                messages.insert(0, {"role": "system", "content": note})
        body: dict[str, Any] = {
            "model": self.identity.model,
            "messages": messages,
            "temperature": self.temperature,
            "response_format": response_format,
        }
        if self.max_output_tokens is not None:
            body["max_tokens"] = self.max_output_tokens
        return body

    def _complete(self, schema: type[BaseModel], value: Any) -> Completion:
        try:
            body = self.build_request(schema, value)
        except ProviderError as exc:
            raise ProviderError(exc.code, exc.message, identity=self.identity) from None
        client = self._openai()
        failure: tuple[str, str, int | None] | None = None
        raw = b""
        try:
            response = client.chat.completions.with_raw_response.create(**body)
            raw = response.http_response.content
        except openai.APITimeoutError:
            failure = ("timeout", f"no response within {self.timeout_seconds:g} seconds", None)
        except openai.APIConnectionError:
            failure = ("connection", "the endpoint could not be reached", None)
        except openai.APIStatusError as exc:
            failure = self._status_failure(exc.status_code)
        except openai.OpenAIError:
            failure = ("http_error", "the request failed", None)
        if failure is not None:
            raise ProviderError(failure[0], failure[1], identity=self.identity, status_code=failure[2])
        return _completion(raw, self.identity)

    def _status_failure(self, status: int) -> tuple[str, str, int]:
        if status in (401, 403):
            return "authentication", f"the endpoint refused the credential (HTTP {status})", status
        if status == 404:
            return "not_found", "the endpoint or model was not found (HTTP 404)", status
        if status == 429:
            return "rate_limited", "the endpoint is rate limiting requests (HTTP 429)", status
        if status in (400, 422):
            hint = "; if the server lacks JSON-schema output, use structured_output='json_object'" if self.structured_output == "json_schema" else ""
            return "bad_request", f"the endpoint rejected the request (HTTP {status}){hint}", status
        if status >= 500:
            return "server_error", f"the endpoint failed (HTTP {status})", status
        return "http_error", f"unexpected HTTP status {status}", status


def _completion(raw: bytes, identity: ModelIdentity) -> Completion:
    """Normalise one chat-completions body. Fails with a code; never returns invented content."""
    payload: Any = None
    parsed = True
    try:
        payload = json.loads(raw)
    except (ValueError, UnicodeDecodeError):
        parsed = False
    if not parsed:
        raise ProviderError("malformed_response", "the response body is not JSON", identity=identity)
    if not isinstance(payload, dict):
        raise ProviderError("malformed_response", "the response body is not a JSON object", identity=identity)
    reported = payload.get("usage")
    usage = (
        Usage.from_counts(reported.get("prompt_tokens"), reported.get("completion_tokens"), reported.get("total_tokens"))
        if isinstance(reported, dict)
        else Usage.unavailable()
    )
    model = payload.get("model") if isinstance(payload.get("model"), str) else None

    def fail(code: str, message: str) -> ProviderError:
        return ProviderError(code, message, identity=identity, usage=usage, response_model=model)

    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        if "error" in payload:
            raise fail("server_error", "the response reports an error instead of a completion")
        raise fail("malformed_response", "the response has no choices")
    choice = choices[0]
    message = choice.get("message")
    if not isinstance(message, dict):
        raise fail("malformed_response", "the first choice has no message")
    refusal = message.get("refusal")
    if isinstance(refusal, str) and refusal.strip():
        raise fail("refused", "the model refused the request")
    if choice.get("finish_reason") == "length":
        raise fail("truncated", "the output was cut off at the token limit")
    content = message.get("content")
    if isinstance(content, list):
        parts = [part.get("text") for part in content if isinstance(part, dict) and part.get("type") == "text"]
        content = "".join(part for part in parts if isinstance(part, str)) if parts else None
    if content is None or (isinstance(content, str) and not content.strip()):
        raise fail("empty_output", "the model returned no content")
    if not isinstance(content, str):
        raise fail("malformed_response", "the message content is not text")
    return Completion(content=content, usage=usage, response_model=model)


def provider_from_config(
    name: str,
    config: Any,
    *,
    model: str,
    credentials: Any = None,
    **options: Any,
) -> OpenAICompatibleProvider:
    """Build the provider a workspace declares under ``providers.<name>``.

    A declared credential reference is resolved through ``credentials`` (a
    ``credentials.CredentialResolver`` over the user's credential store) when the
    first authorised call is made; a raw credential is never accepted here. A
    provider without a reference, such as a local server, needs no resolver and
    sends no key. Holding a credential grants nothing: every call is still
    authorised by the provider's ``authorizer``.
    """
    if getattr(config, "kind", None) != "openai_compatible":
        raise ValueError(f"provider {name!r} is not openai_compatible; build scripted providers from a script")
    if "credential" in options or "credential_reference" in options:
        raise TypeError("workspace providers take credentials= (a resolver); the reference comes from the workspace")
    reference = getattr(config, "credential", None)
    if reference is not None and credentials is None:
        raise ValueError(f"provider {name!r} references credential {reference!r}; pass credentials= to resolve it")
    structured = getattr(config, "structured_output", None) or "json_schema"
    return OpenAICompatibleProvider(
        provider=name,
        model=model,
        locality=config.locality,
        base_url=config.base_url,
        credential_reference=reference,
        credentials=credentials if reference is not None else None,
        structured_output=structured,
        **options,
    )
