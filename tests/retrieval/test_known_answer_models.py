"""Known-answer checks for the two cached retrieval models, offline.

``published`` expectations are copied from the model publishers'
documentation (sources and tolerances are in the fixture). They are a
reference from outside this codebase: a drift in weights, tokenizer, pooling,
or normalization moves the scores away from the printed values.

``authored`` expectations are rank-order checks written by the fixture author
before the models ran. They are not human-labelled and not a benchmark.

Neither layer measures retrieval quality on the research corpus.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

FIXTURE_PATH = Path(__file__).with_name("fixtures") / "known_answer_retrieval.json"
FIXTURE = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
PUBLISHED = FIXTURE["published"]

pytestmark = pytest.mark.local_retrieval_models


@pytest.fixture(scope="module")
def offline() -> Iterator[None]:
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("HF_HUB_OFFLINE", "1")
        patch.setenv("TRANSFORMERS_OFFLINE", "1")
        patch.setenv("HF_HUB_DISABLE_TELEMETRY", "1")
        patch.delenv("HF_TOKEN", raising=False)
        patch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
        import huggingface_hub.constants as constants

        patch.setattr(constants, "HF_HUB_OFFLINE", True)
        assert constants.is_offline_mode() is True
        yield


@pytest.fixture(scope="module")
def encoder(offline: None) -> Any:
    from embeddings.encoder import EmbeddingModel

    model = EmbeddingModel(PUBLISHED["embedding"]["model"])
    assert model.model_name == PUBLISHED["embedding"]["model"]
    return model


@pytest.fixture(scope="module")
def reranker(offline: None) -> Any:
    from retrieval.reranker import ResearchReranker

    model = ResearchReranker(PUBLISHED["rerank"]["model"], device="cpu")
    assert model.model_name == PUBLISHED["rerank"]["model"]
    return model


def _ids(hits: list[dict[str, Any]]) -> list[str]:
    return [hit["chunk_id"] for hit in hits]


def test_embedding_cosines_match_the_published_example(encoder: Any) -> None:
    spec = PUBLISHED["embedding"]
    vectors = np.asarray(encoder.encode(spec["sentences"]), dtype=np.float64)
    cosine = vectors @ vectors.T

    assert cosine == pytest.approx(np.asarray(spec["cosine"]), abs=spec["tolerance"])


@pytest.mark.parametrize(
    "query_index, expected_order",
    [(0, [1, 2]), (2, [1, 0])],
)
def test_vector_search_ranks_the_published_sentences(encoder: Any, query_index: int, expected_order: list[int]) -> None:
    from retrieval.vector_search import VectorSearch

    spec = PUBLISHED["embedding"]
    sentences = spec["sentences"]
    index = VectorSearch(encoder=encoder)
    index.add_chunks(
        [{"chunk_id": f"pub_s{i}", "text": text} for i, text in enumerate(sentences) if i != query_index]
    )

    hits = index.search(sentences[query_index], top_k=5)

    assert _ids(hits) == [f"pub_s{i}" for i in expected_order]
    for hit, i in zip(hits, expected_order):
        assert hit["score"] == pytest.approx(spec["cosine"][query_index][i], abs=spec["tolerance"])


def test_cross_encoder_scores_match_the_published_example(reranker: Any) -> None:
    spec = PUBLISHED["rerank"]
    pairs = [(spec["query"], row["text"]) for row in spec["passages"]]
    scores = np.asarray(reranker.model.predict(pairs), dtype=np.float64).reshape(-1)

    assert scores == pytest.approx([row["score"] for row in spec["passages"]], abs=spec["tolerance"])


def test_reranker_puts_the_answer_above_the_lexically_misleading_passage(reranker: Any) -> None:
    spec = PUBLISHED["rerank"]
    candidates = [{"chunk_id": row["chunk_id"], "text": row["text"]} for row in spec["passages"]]
    expected = [row["chunk_id"] for row in spec["passages"] if row["role"] == "relevant"]
    expected += [row["chunk_id"] for row in spec["passages"] if row["role"] == "lexically_misleading"]

    assert _ids(reranker.rerank(spec["query"], candidates, top_k=5)) == expected
    assert _ids(reranker.rerank(spec["query"], list(reversed(candidates)), top_k=5)) == expected


@pytest.mark.parametrize("query", FIXTURE["authored"]["queries"], ids=lambda q: q["query_id"])
def test_authored_order_for_both_models(encoder: Any, reranker: Any, query: dict[str, Any]) -> None:
    from retrieval.vector_search import VectorSearch

    candidates = [{"chunk_id": row["chunk_id"], "text": row["text"]} for row in query["candidates"]]
    index = VectorSearch(encoder=encoder)
    index.add_chunks(candidates)
    vector = _ids(index.search(query["question"], top_k=len(candidates)))
    reranked = _ids(reranker.rerank(query["question"], candidates, top_k=len(candidates)))

    for order in (vector, reranked):
        assert len(order) == len(candidates)
        assert order[0] == query["expected_first"]
        assert order[-1] == query["expected_last"]
