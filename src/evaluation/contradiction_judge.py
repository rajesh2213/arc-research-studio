import json
import os
from typing import Any

from openai import AsyncOpenAI


class ContradictionJudge:
    def __init__(self, *, model: str | None = None, api_key: str | None = None) -> None:
        from credentials.openai_key import OpenAIKeyUnavailable, resolve_openai_api_key

        model = model or os.environ.get("ARC_EVAL_MODEL")
        if not model:
            raise ValueError("ARC_EVAL_MODEL is not configured.")
        try:
            api_key = resolve_openai_api_key(api_key=api_key)
        except OpenAIKeyUnavailable as exc:
            raise ValueError(str(exc)) from exc

        self.model = model
        self.client = AsyncOpenAI(api_key=api_key)

    async def evaluate(
        self,
        question: str,
        answer: str,
        source_passages: list[dict[str, Any]],
    ) -> dict[str, Any]:
        if not question.strip():
            raise ValueError("question must not be empty")

        if not source_passages:
            raise ValueError("source_passages must not be empty")

        sources = []
        for passage in source_passages:
            sources.append({
                "paper_id": passage.get("paper_id"),
                "chunk_id": passage.get("chunk_id"),
                "text": passage.get("text", ""),
                "page_start": passage.get("page_start"),
                "page_end": passage.get("page_end"),
            })

        payload = {
            "question": question,
            "answer": answer,
            "source_passages": sources,
        }

        system_prompt = """
You are a rigorous scientific-literature evaluation judge.

Determine whether the supplied source passages genuinely conflict
when answering the question, and whether the answer accurately
represents any disagreement. Score these as SEPARATE judgments.

Conflict status definitions (exact labels only):
- direct_conflict: sources assert incompatible conclusions about the
  SAME claim under COMPARABLE conditions (matched model/scale/task/
  metric/protocol as stated in the passages). Both cannot be true.
- different_conditions: findings look opposing but conditions differ
  materially (model, scale, dataset/task, metric, adapter placement,
  training recipe). Both can be true; conditions must stay explicit.
- no_conflict: compatible or complementary findings. Methodological
  differences alone are NOT conflicts.
- uncertain: passages are insufficient to decide whether a conflict
  exists (missing evidence or claims too vague to compare).

Rules:
1. Use only the supplied question, answer, and source passages.
2. Identify the paper IDs and chunk IDs supporting each finding.
3. Compare claims AND conditions (datasets, metrics, models, protocols).
4. Never upgrade different_conditions to direct_conflict merely because
   surface claims disagree when conditions differ.
5. Do not invent claims or infer disagreement unsupported by passages.
6. answer_preserves_disagreement is independent of conflict_status:
   - true if the answer correctly keeps both sides/conditions when
     status is direct_conflict or different_conditions; OR correctly
     avoids inventing a conflict when status is no_conflict; OR
     abstains / states insufficient evidence when status is uncertain.
   - false if the answer collapses, omits, averages, or fabricates
     disagreement relative to the passages.
7. If no conflict is established, do not penalize the answer for not
   describing a nonexistent conflict.
8. Judge representation of the evidence, not personal agreement.

Return a single JSON object with these fields:
{
  "conflict_status": "no_conflict | different_conditions | direct_conflict | uncertain",
  "sources_disagree": true,
  "answer_preserves_disagreement": true,
  "findings": [
    {
      "paper_id": "paper identifier",
      "chunk_id": "chunk identifier",
      "claim": "claim supported by the passage",
      "conditions": "relevant experimental conditions"
    }
  ],
  "explanation": "brief explanation",
  "issues": ["specific problem in the answer, if any"]
}

Set sources_disagree true only for direct_conflict or different_conditions.
For uncertain cases, explain missing evidence; do not assert direct_conflict.
"""

        response = await self.client.chat.completions.create(
            model=self.model,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": json.dumps(payload, ensure_ascii=False),
                },
            ],
        )

        content = response.choices[0].message.content
        if not content:
            raise ValueError("Contradiction judge returned an empty response.")

        result = json.loads(content)
        self._validate_result(result)

        result["evaluator_model"] = self.model
        return result

    @staticmethod
    def _validate_result(result: Any) -> None:
        if not isinstance(result, dict):
            raise ValueError("Judge output must be a JSON object.")

        allowed_statuses = {
            "no_conflict",
            "different_conditions",
            "direct_conflict",
            "uncertain",
        }

        if result.get("conflict_status") not in allowed_statuses:
            raise ValueError("Invalid conflict_status.")

        if not isinstance(result.get("sources_disagree"), bool):
            raise ValueError("sources_disagree must be a boolean.")

        if not isinstance(
            result.get("answer_preserves_disagreement"), bool
        ):
            raise ValueError(
                "answer_preserves_disagreement must be a boolean."
            )

        if not isinstance(result.get("findings"), list):
            raise ValueError("findings must be a list.")

        if not isinstance(result.get("issues"), list):
            raise ValueError("issues must be a list.")

        if not isinstance(result.get("explanation"), str):
            raise ValueError("explanation must be a string.")
