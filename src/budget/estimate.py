"""Conservative request-size bounds for reservations and context checks.

No tokenizer is bundled, so input tokens are bounded from above by the UTF-8
size of everything the request carries: the chat messages and the structured
output instructions, serialised as JSON, plus a fixed allowance per message for
role and template tokens. Byte-level BPE and byte-fallback SentencePiece
tokenizers emit at least one byte of text per token, so the bound holds for
them; it overstates typical counts several times. The method is recorded with
every reservation as ``ESTIMATE_METHOD``.

The output bound is the limit the provider sends with the request
(``ModelProvider.output_token_limit``). Without one, the model's context window
minus the input bound is used when the window is known; otherwise the request
cannot be bounded and is refused. Context length is taken from the provider
identity or the route configuration and is never assumed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from budget.errors import BudgetRefused

ESTIMATE_METHOD = "utf8_bytes_upper_bound"
PER_MESSAGE_ALLOWANCE = 8
BASE_ALLOWANCE = 32


@dataclass(frozen=True)
class RequestEstimate:
    input_tokens: int
    output_tokens: int
    output_basis: str
    context_length: int
    method: str = ESTIMATE_METHOD

    def describe(self) -> dict[str, Any]:
        return {
            "input_tokens_bound": self.input_tokens,
            "output_tokens_bound": self.output_tokens,
            "output_basis": self.output_basis,
            "context_length": self.context_length,
            "estimate_method": self.method,
        }


def input_token_bound(provider: Any, schema: Any, value: Any) -> int:
    """Upper bound on the input tokens of one request, from its serialised size."""
    body: Any
    build = getattr(provider, "build_request", None)
    try:
        if callable(build):
            request = build(schema, value)
            body = {"messages": request.get("messages"), "response_format": request.get("response_format")}
        else:
            from providers.openai_compatible import chat_messages

            body = {"messages": chat_messages(value), "schema": schema.model_json_schema()}
    except Exception:
        body = {"input": value, "schema": schema.model_json_schema() if hasattr(schema, "model_json_schema") else None}
    encoded = json.dumps(body, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    messages = body.get("messages") if isinstance(body, dict) else None
    count = len(messages) if isinstance(messages, list) else 1
    return len(encoded) + PER_MESSAGE_ALLOWANCE * count + BASE_ALLOWANCE


def context_length_for(identity_length: int | None, configured: int | None) -> int | None:
    """The smaller of the provider-reported and configured windows; None when neither is known."""
    known = [value for value in (identity_length, configured) if isinstance(value, int) and not isinstance(value, bool)]
    return min(known) if known else None


def estimate_request(provider: Any, schema: Any, value: Any, *, configured_context: int | None = None) -> RequestEstimate:
    """Bounds for one request, or ``BudgetRefused`` when it cannot be shown to fit or be bounded."""
    identity = getattr(provider, "identity", None)
    context = context_length_for(getattr(identity, "context_length", None), configured_context)
    label = f"{getattr(identity, 'provider', '?')}/{getattr(identity, 'model', '?')}"
    if context is None:
        raise BudgetRefused(
            "context_unknown",
            f"the context length of {label} is not configured or reported; the request cannot be shown to fit",
            details={"model": label},
        )
    input_tokens = input_token_bound(provider, schema, value)
    limit = getattr(provider, "output_token_limit", None)
    if isinstance(limit, int) and not isinstance(limit, bool) and limit > 0:
        output_tokens, basis = limit, "request_limit"
    else:
        output_tokens, basis = context - input_tokens, "context_remainder"
    if output_tokens < 1 or input_tokens + output_tokens > context:
        raise BudgetRefused(
            "context_exceeded",
            f"the request needs up to {input_tokens} input and {max(output_tokens, 0)} output tokens; {label} has {context}",
            requested=input_tokens + max(output_tokens, 0),
            limit=context,
            details={"model": label, "estimate_method": ESTIMATE_METHOD},
        )
    return RequestEstimate(input_tokens=input_tokens, output_tokens=output_tokens, output_basis=basis, context_length=context)
