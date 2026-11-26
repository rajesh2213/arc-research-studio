from __future__ import annotations

import os
from typing import Any


class RagasAnswerEvaluator:
    """RAGAS Faithfulness + Answer Relevancy wrapper.

    Install RAGAS 0.4 with ``pip install -e ".[ragas]"``.
    ``requirements-ragas.txt`` reproduces the recorded RAGAS 0.2.6 run in an
    isolated ``.venv-ragas``. Without RAGAS, use ``OpenAILLMJudge`` and label
    scores with ``evaluator_impl=openai_llm_judge``.

    Requires ``ARC_EVAL_MODEL`` and an OpenAI key from ``resolve_openai_api_key``
    (CredentialManager / explicit ``api_key`` / opt-in ``ARC_ALLOW_OPENAI_API_KEY_ENV``).
    """

    def __init__(
        self,
        *,
        model: str | None = None,
        embedding_model: str = "text-embedding-3-small",
        api_key: str | None = None,
    ) -> None:
        from credentials.openai_key import OpenAIKeyUnavailable, resolve_openai_api_key

        model = model or os.getenv("ARC_EVAL_MODEL")
        if not model:
            raise ValueError("ARC_EVAL_MODEL is not configured.")
        try:
            api_key = resolve_openai_api_key(api_key=api_key)
        except OpenAIKeyUnavailable as exc:
            raise ValueError(str(exc)) from exc

        # Ragas/LangChain child libs still read OPENAI_API_KEY; set only the
        # already-resolved value (never invent a new env fallback path).
        os.environ.setdefault("OPENAI_API_KEY", api_key)

        self.model = model
        self.embedding_model = embedding_model
        self._mode = "evaluate_dataset"
        self._faithfulness = None
        self._answer_relevancy = None
        self._ragas_version = None

        try:
            import ragas

            self._ragas_version = getattr(ragas, "__version__", None)
        except ImportError as exc:
            raise ImportError(
                'ragas is not installed: pip install -e ".[ragas]"'
            ) from exc

        # Prefer modern collections API when present; else ragas 0.2.x metrics.
        try:
            from ragas.metrics.collections import AnswerRelevancy, Faithfulness
            from ragas.embeddings.base import embedding_factory
            from ragas.llms import llm_factory
            from openai import AsyncOpenAI

            client = AsyncOpenAI(api_key=api_key)
            llm = llm_factory(model, client=client)
            embedding = embedding_factory(
                "openai", model=embedding_model, client=client
            )
            self._faithfulness = Faithfulness(llm=llm)
            self._answer_relevancy = AnswerRelevancy(
                llm=llm, embedding=embedding
            )
            self._mode = "collections_ascore"
        except Exception:
            from ragas.metrics import AnswerRelevancy, Faithfulness
            from langchain_openai import ChatOpenAI, OpenAIEmbeddings
            from ragas.llms import LangchainLLMWrapper
            from ragas.embeddings import LangchainEmbeddingsWrapper

            llm = LangchainLLMWrapper(ChatOpenAI(model=model, temperature=0))
            embeddings = LangchainEmbeddingsWrapper(
                OpenAIEmbeddings(model=embedding_model)
            )
            self._faithfulness = Faithfulness(llm=llm)
            self._answer_relevancy = AnswerRelevancy(
                llm=llm, embeddings=embeddings
            )
            self._mode = "evaluate_dataset"

    async def evaluate_one(
        self,
        question: str,
        answer: str,
        retrieved_chunks: list[dict[str, Any]],
    ) -> dict[str, Any]:
        context = [
            chunk["text"] for chunk in retrieved_chunks if chunk.get("text")
        ]

        base_err = {
            "evaluator_impl": "ragas",
            "ragas_version": self._ragas_version,
            "ragas_mode": self._mode,
            "evaluator_model": self.model,
            "embedding_model": self.embedding_model,
            "faithfulness": None,
            "answer_relevancy": None,
        }

        if not isinstance(answer, str) or not answer.strip():
            return {"status": "error", "error": "Answer cannot be empty", **base_err}

        if not context:
            return {"status": "error", "error": "No context provided", **base_err}

        try:
            if self._mode == "collections_ascore":
                faith_val, rel_val = await self._score_collections(
                    question, answer, context
                )
            else:
                faith_val, rel_val = await self._score_evaluate_dataset(
                    question, answer, context
                )
            return {
                "status": "ok",
                "error": None,
                "evaluator_impl": "ragas",
                "ragas_version": self._ragas_version,
                "ragas_mode": self._mode,
                "faithfulness": float(faith_val) if faith_val is not None else None,
                "answer_relevancy": float(rel_val) if rel_val is not None else None,
                "evaluator_model": self.model,
                "embedding_model": self.embedding_model,
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
                **base_err,
            }

    async def _score_collections(
        self,
        question: str,
        answer: str,
        context: list[str],
    ) -> tuple[Any, Any]:
        assert self._faithfulness is not None and self._answer_relevancy is not None
        try:
            faithfulness_result = await self._faithfulness.ascore(
                user_input=question,
                response=answer,
                retrieved_contexts=context,
            )
        except TypeError:
            faithfulness_result = await self._faithfulness.ascore(
                user_input=question,
                response=answer,
                retrieved_context=context,
            )
        relevancy_result = await self._answer_relevancy.ascore(
            user_input=question,
            response=answer,
        )
        faith_val = getattr(faithfulness_result, "value", faithfulness_result)
        rel_val = getattr(relevancy_result, "value", relevancy_result)
        return faith_val, rel_val

    async def _score_evaluate_dataset(
        self,
        question: str,
        answer: str,
        context: list[str],
    ) -> tuple[Any, Any]:
        """ragas 0.2.x path using datasets.Dataset + evaluate()."""
        import asyncio

        from datasets import Dataset
        from ragas import evaluate

        assert self._faithfulness is not None and self._answer_relevancy is not None
        data = Dataset.from_dict(
            {
                "question": [question],
                "answer": [answer],
                "contexts": [context],
            }
        )

        def _run() -> Any:
            return evaluate(
                data,
                metrics=[self._faithfulness, self._answer_relevancy],
            )

        result = await asyncio.to_thread(_run)
        # Result behaves like a dict / pandas-like object.
        if hasattr(result, "to_pandas"):
            frame = result.to_pandas()
            faith = float(frame["faithfulness"].iloc[0])
            rel = float(frame["answer_relevancy"].iloc[0])
            return faith, rel
        faith = result["faithfulness"]
        rel = result["answer_relevancy"]
        if isinstance(faith, list):
            faith = faith[0]
        if isinstance(rel, list):
            rel = rel[0]
        return faith, rel
