"""Unit tests for tools.wrappers.retrieve_evidence (no model or database)."""

from __future__ import annotations

from typing import Any

import pytest

from config.settings import production_retrieval_kwargs
from tools.wrappers import retrieve_evidence


QUESTION = "How does LoRA adapt models?"


def _hit(**overrides: Any) -> dict[str, Any]:
    hit = {
        "chunk_id": "lora_2021_chunk_001",
        "paper_id": "lora_2021",
        "paper_title": "LoRA: Low-Rank Adaptation",
        "page_start": 1,
        "page_end": 2,
        "text": "We propose low-rank adaptation.",
        "score": 0.42,
        "retrieval_method": "hybrid_rrf",
    }
    hit.update(overrides)
    return hit


class FakeRetrievalFacade:
    def __init__(
        self,
        evidence: list[dict[str, Any]] | None = None,
        *,
        error: Exception | None = None,
    ) -> None:
        self._evidence = [] if evidence is None else evidence
        self._error = error
        self.calls: list[dict[str, Any]] = []

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        self.calls.append({"query": query, "top_k": top_k, **kwargs})
        if self._error is not None:
            raise self._error
        return self._evidence


def expected_retrieve_call(query: str, top_k: int) -> dict[str, Any]:
    return {"query": query, "top_k": top_k, **production_retrieval_kwargs()}


def test_valid_question_calls_retrieve_with_trimmed_query_and_hybrid_rrf() -> None:
    facade = FakeRetrievalFacade([_hit()])

    retrieve_evidence(f"  {QUESTION}\n", facade, top_k=3)

    assert facade.calls == [
        expected_retrieve_call(QUESTION, 3)
    ]


def test_returned_evidence_preserves_original_dictionaries() -> None:
    first = _hit()
    second = _hit(chunk_id="lora_2021_chunk_002", page_start=3, score=0.11)
    evidence = [first, second]
    facade = FakeRetrievalFacade(evidence)

    result = retrieve_evidence(QUESTION, facade, top_k=2)

    assert result["ok"] is True
    assert result["found"] is True
    assert result["error"] is None
    assert result["evidence"] is not evidence
    assert result["evidence"][0] is not first
    assert result["evidence"][1] is not second
    assert first == _hit()
    assert second == _hit(chunk_id="lora_2021_chunk_002", page_start=3, score=0.11)
    assert result["evidence"][0]["paper_id"] == "lora_2021"
    assert result["evidence"][0]["retrieval_method"] == "hybrid_rrf"
    assert result["evidence"][0]["evidence_span_id"]
    assert result["evidence_span_ids"] == [
        result["evidence"][0]["evidence_span_id"],
        result["evidence"][1]["evidence_span_id"],
    ]
    assert result["evidence_store"]["counts"]["spans"] == 2
    assert result["evidence_store_fingerprint"]


def test_empty_results_are_successful_with_found_false() -> None:
    facade = FakeRetrievalFacade([])

    result = retrieve_evidence(QUESTION, facade, top_k=5)

    assert result["ok"] is True
    assert result["found"] is False
    assert result["evidence"] is None
    assert result["error"] is None
    assert result["evidence_span_ids"] == []
    assert result["evidence_store"] is None
    assert result["evidence_store_fingerprint"] is None
    assert result["source_count"] == 0
    assert result["outcome"] == "no_matching_results"
    assert result["retrieval_mode_requested"] == production_retrieval_kwargs()["mode"]
    assert facade.calls == [
        expected_retrieve_call(QUESTION, 5)
    ]


@pytest.mark.parametrize("question", ["", "   ", "\t\n"])
def test_blank_question_rejected_before_facade(question: str) -> None:
    facade = FakeRetrievalFacade([_hit()])

    result = retrieve_evidence(question, facade, top_k=5)

    assert result == {
        "ok": False,
        "found": False,
        "evidence": None,
        "error": "Question is required",
    }
    assert facade.calls == []


@pytest.mark.parametrize("top_k", [0, -1, 11, 100])
def test_top_k_outside_range_rejected(top_k: int) -> None:
    facade = FakeRetrievalFacade([_hit()])

    result = retrieve_evidence(QUESTION, facade, top_k=top_k)

    assert result == {
        "ok": False,
        "found": False,
        "evidence": None,
        "error": "Top K must be a positive integer between 1 and 10",
    }
    assert facade.calls == []


@pytest.mark.parametrize("top_k", [1, 10])
def test_top_k_boundaries_are_accepted(top_k: int) -> None:
    facade = FakeRetrievalFacade([_hit()])

    result = retrieve_evidence(QUESTION, facade, top_k=top_k)

    assert result["ok"] is True
    assert result["found"] is True
    assert facade.calls == [
        expected_retrieve_call(QUESTION, top_k)
    ]


@pytest.mark.parametrize("top_k", [1.5, "5", None, True, False])
def test_non_integer_top_k_rejected(top_k: object) -> None:
    facade = FakeRetrievalFacade([_hit()])

    result = retrieve_evidence(QUESTION, facade, top_k=top_k)  # type: ignore[arg-type]

    assert result == {
        "ok": False,
        "found": False,
        "evidence": None,
        "error": "Top K must be a positive integer between 1 and 10",
    }
    assert facade.calls == []


def test_retrieval_exception_returns_safe_error(caplog: pytest.LogCaptureFixture) -> None:
    secret = "encoder failed loading sentence-transformers/all-MiniLM-L6-v2"
    facade = FakeRetrievalFacade(error=RuntimeError(secret))

    result = retrieve_evidence(QUESTION, facade, top_k=5)

    assert result["ok"] is False
    assert result["found"] is False
    assert result["evidence"] is None
    assert result["error"] == "Error retrieving evidence"
    assert result["outcome"] == "retrieval_exception"
    assert result["source_count"] == 0
    assert secret not in str(result)
    assert "RuntimeError" not in str(result)
    assert secret not in caplog.text
    assert "Traceback" not in caplog.text
    assert "Error retrieving evidence" in caplog.text
    assert facade.calls == [
        expected_retrieve_call(QUESTION, 5)
    ]
