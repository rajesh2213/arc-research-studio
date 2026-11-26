from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Sequence


CLAIMS_ADDENDUM = """
# ADDITIONAL OUTPUT REQUIREMENT (claim-level grounding)
Also include a "claims" array (at most 4 items). Each claim must be a factual
statement grounded only in the evidence, with citations that support THAT claim
(not every citation copied onto every claim). Keep each citation "support"
field to a short quote of at most 25 words.

Use this shape:

"claims": [
  {
    "text": "factual claim",
    "citations": [
      {
        "paper_ref": "string",
        "chunk_id": "string",
        "page_start": 0,
        "page_end": 0,
        "support": "short quote <= 25 words"
      }
    ]
  }
]

If evidence is insufficient, set evidence_sufficient to false, use claims=[],
and do not invent citations. Prefer a complete valid JSON object over long quotes.
Every claim citation.chunk_id must be one of the retrieved evidence chunk_ids;
copy page_start/page_end from that evidence header. Omit a citation rather than
inventing a chunk_id or leaving chunk_id null.
"""


@dataclass
class OpenAITextGenerator:
    """OpenAI chat backend compatible with ``rag.answerer.TextGenerator``."""

    model_name: str
    api_key: str | None = None
    claims_mode: bool = True
    credentials: Any | None = None
    credential_reference: str | None = None
    last_usage: dict[str, Any] = field(default_factory=dict)
    last_latency_ms: float | None = None

    def __post_init__(self) -> None:
        from credentials.openai_key import OpenAIKeyUnavailable, resolve_openai_api_key

        try:
            key = resolve_openai_api_key(
                api_key=self.api_key,
                credentials=self.credentials,
                reference=self.credential_reference,
            )
        except OpenAIKeyUnavailable as exc:
            raise ValueError(str(exc)) from exc
        if not self.model_name:
            raise ValueError("model_name is required.")
        from openai import OpenAI

        self._client = OpenAI(api_key=key)
        self.api_key = None  # avoid retaining key on the instance for logging
        self.credentials = None

    def generate(
        self,
        prompt: str | None = None,
        *,
        messages: Sequence[dict[str, str]] | None = None,
        max_new_tokens: int = 1536,
        temperature: float = 0.0,
        **kwargs: Any,
    ) -> str:
        if messages is None:
            if prompt is None:
                raise ValueError("Provide prompt= or messages=.")
            chat_messages = [{"role": "user", "content": prompt}]
        else:
            chat_messages = [dict(m) for m in messages]
            if self.claims_mode and chat_messages and chat_messages[0].get("role") == "system":
                chat_messages[0] = {
                    "role": "system",
                    "content": (chat_messages[0].get("content") or "") + "\n" + CLAIMS_ADDENDUM,
                }

        started = time.perf_counter()
        try:
            response = self._client.chat.completions.create(
                model=self.model_name,
                messages=chat_messages,
                temperature=temperature,
                max_tokens=max_new_tokens,
                response_format={"type": "json_object"},
            )
        except Exception as exc:  # noqa: BLE001
            self.last_usage = {}
            self.last_latency_ms = (time.perf_counter() - started) * 1000.0
            raise RuntimeError(f"OpenAI generation failed: {type(exc).__name__}: {exc}") from exc

        self.last_latency_ms = (time.perf_counter() - started) * 1000.0
        usage = getattr(response, "usage", None)
        self.last_usage = {
            "prompt_tokens": getattr(usage, "prompt_tokens", None) if usage else None,
            "completion_tokens": getattr(usage, "completion_tokens", None) if usage else None,
            "total_tokens": getattr(usage, "total_tokens", None) if usage else None,
            "model": self.model_name,
        }
        content = response.choices[0].message.content
        if not content:
            raise RuntimeError("OpenAI returned an empty response.")
        return content


def load_openai_answerer(model_name: str | None = None) -> OpenAITextGenerator:
    name = model_name or os.getenv("ARC_EVAL_MODEL") or os.getenv("ARC_ANSWER_MODEL")
    if not name:
        raise ValueError("Set ARC_EVAL_MODEL or ARC_ANSWER_MODEL for the real answerer.")
    return OpenAITextGenerator(model_name=name)
