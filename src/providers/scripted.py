"""Deterministic provider for tests and offline runs. It never opens a connection."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel

from providers.base import Completion, ModelIdentity, ModelProvider, ProviderError, Usage

SCRIPTED_IDENTITY = ModelIdentity(provider="scripted", kind="scripted", model="scripted", locality="local")


@dataclass(frozen=True)
class ScriptedResponse:
    """One scripted answer: a schema instance, a dict or JSON text, with the usage to report."""

    output: Any
    usage: Usage = field(default_factory=Usage.unavailable)
    response_model: str | None = None


@dataclass(frozen=True)
class ScriptedFailure:
    """One scripted failed call, raised as ``ProviderError``."""

    code: str
    message: str = "scripted failure"
    usage: Usage = field(default_factory=Usage.unavailable)


@dataclass(frozen=True)
class ScriptedExchange:
    """A consumed script entry and the request that consumed it."""

    schema: type[BaseModel]
    input: Any
    entry: Any


class ScriptedModelProvider(ModelProvider):
    """Answers calls from a fixed script, in order.

    Each entry is a ``ScriptedResponse``, a ``ScriptedFailure``, an exception
    instance (raised as given, to simulate a defect), a callable returning one
    of those (so a test can wait at the call), or a bare output (a schema
    instance, dict or JSON text, reported with unavailable usage). Outputs are
    validated against the requested schema like any provider's. An exhausted
    script fails with ``script_exhausted``; there is no fallback. It runs in
    process and discloses nothing, so it needs no authorizer; one that is given
    is asked before every call, and a refusal consumes no entry. A budget
    refusal consumes no entry either. ``max_output_tokens`` stands for the
    output limit a real server would receive; scripted usage is reported as
    written, so a script can also simulate a server that exceeds it.

    Adapter capabilities (M2): ``text`` and ``structured_json`` only. Scripted
    providers do not implement tools, streaming, vision, embeddings, or rerank.
    """

    def __init__(
        self,
        entries: Iterable[Any] = (),
        *,
        identity: ModelIdentity = SCRIPTED_IDENTITY,
        authorizer: Any = None,
        budget: Any = None,
        max_output_tokens: int | None = None,
    ) -> None:
        if max_output_tokens is not None and (isinstance(max_output_tokens, bool) or not isinstance(max_output_tokens, int) or max_output_tokens < 1):
            raise ValueError("max_output_tokens must be a positive integer or None")
        super().__init__(identity, authorizer=authorizer, budget=budget)
        self.max_output_tokens = max_output_tokens
        self._entries = list(entries)
        self.consumed: list[ScriptedExchange] = []

    @property
    def output_token_limit(self) -> int | None:
        return self.max_output_tokens

    @property
    def remaining(self) -> int:
        return len(self._entries)

    def add(self, *entries: Any) -> None:
        self._entries.extend(entries)

    def _complete(self, schema: type[BaseModel], value: Any) -> Completion:
        if not self._entries:
            raise ProviderError("script_exhausted", "no scripted response is left", identity=self.identity)
        entry = self._entries.pop(0)
        self.consumed.append(ScriptedExchange(schema=schema, input=value, entry=entry))
        if callable(entry):
            entry = entry(schema, value)
        if isinstance(entry, ScriptedFailure):
            raise ProviderError(entry.code, entry.message, identity=self.identity, usage=entry.usage)
        if isinstance(entry, BaseException):
            raise entry
        if isinstance(entry, ScriptedResponse):
            return Completion(content=entry.output, usage=entry.usage, response_model=entry.response_model)
        return Completion(content=entry)
