"""OpenAI-compatible LLM judge fallback when RAGAS cannot be imported.

This is NOT RAGAS. Scores produced here must be labeled
``evaluator_impl=openai_llm_judge`` and are not interchangeable with RAGAS
Faithfulness / AnswerRelevancy without noting the implementation switch.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any


class OpenAILLMJudge:
    def __init__(
        self,
        *,
        model: str | None = None,
        api_key: str | None = None,
    ) -> None:
        from credentials.openai_key import OpenAIKeyUnavailable, resolve_openai_api_key

        self.model = model or os.getenv("ARC_EVAL_MODEL")
        if not self.model:
            raise ValueError("ARC_EVAL_MODEL is not configured.")
        try:
            key = resolve_openai_api_key(api_key=api_key)
        except OpenAIKeyUnavailable as exc:
            raise ValueError(str(exc)) from exc
        from openai import OpenAI

        self._client = OpenAI(api_key=key)

    def evaluate_one(
        self,
        question: str,
        answer: str,
        retrieved_chunks: list[dict[str, Any]],
        claims: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        if not answer or not str(answer).strip():
            return {
                "status": "error",
                "error": "Answer cannot be empty",
                "evaluator_impl": "openai_llm_judge",
                "evaluator_model": self.model,
                "faithfulness": None,
                "answer_relevancy": None,
                "claim_judgments": [],
            }
        contexts = [
            {
                "chunk_id": c.get("chunk_id"),
                "paper_id": c.get("paper_id"),
                "text": (c.get("text") or "")[:1200],
            }
            for c in retrieved_chunks
            if c.get("text")
        ]
        if not contexts:
            return {
                "status": "error",
                "error": "No context provided",
                "evaluator_impl": "openai_llm_judge",
                "evaluator_model": self.model,
                "faithfulness": None,
                "answer_relevancy": None,
                "claim_judgments": [],
            }

        payload = {
            "question": question,
            "answer": answer,
            "claims": claims or [],
            "contexts": contexts,
        }
        system = """
You are a strict RAG faithfulness and relevance judge for scientific QA.
Use ONLY the supplied contexts. Do not use outside knowledge.

Return JSON with:
{
  "faithfulness": 0.0,
  "answer_relevancy": 0.0,
  "claim_judgments": [
    {
      "claim": "string",
      "label": "supported | contradicted | unsupported | uncertain",
      "evidence_chunk_ids": ["chunk_id"],
      "explanation": "brief"
    }
  ],
  "explanation": "brief overall rationale"
}

Scoring:
- faithfulness in [0,1]: fraction of answer content supported by contexts.
- answer_relevancy in [0,1]: how well the answer addresses the question.
- Prefer unsupported/uncertain over inventing support.
- Contradicted only when context directly opposes the claim.
"""
        started = time.perf_counter()
        try:
            response = self._client.chat.completions.create(
                model=self.model,
                temperature=0,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
                ],
            )
            content = response.choices[0].message.content
            if not content:
                raise ValueError("Empty judge response")
            data = json.loads(content)
        except Exception as exc:  # noqa: BLE001
            return {
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
                "evaluator_impl": "openai_llm_judge",
                "evaluator_model": self.model,
                "faithfulness": None,
                "answer_relevancy": None,
                "claim_judgments": [],
                "latency_ms": (time.perf_counter() - started) * 1000.0,
            }

        faith = data.get("faithfulness")
        rel = data.get("answer_relevancy")
        try:
            faith_f = float(faith) if faith is not None else None
            rel_f = float(rel) if rel is not None else None
        except (TypeError, ValueError):
            return {
                "status": "error",
                "error": "Judge returned non-numeric faithfulness/relevancy",
                "evaluator_impl": "openai_llm_judge",
                "evaluator_model": self.model,
                "faithfulness": None,
                "answer_relevancy": None,
                "claim_judgments": data.get("claim_judgments") or [],
                "raw": data,
                "latency_ms": (time.perf_counter() - started) * 1000.0,
            }

        return {
            "status": "ok",
            "error": None,
            "evaluator_impl": "openai_llm_judge",
            "evaluator_model": self.model,
            "faithfulness": faith_f,
            "answer_relevancy": rel_f,
            "claim_judgments": data.get("claim_judgments") or [],
            "explanation": data.get("explanation"),
            "latency_ms": (time.perf_counter() - started) * 1000.0,
        }
