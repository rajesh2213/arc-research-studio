"""Contract half of the known-answer retrieval fixture, run with stubs.

Vectors and reranker grades are hand-set in
``fixtures/known_answer_retrieval.json`` and the expected orders there were
worked out by hand. These tests check that ARC's vector search, BM25, fusion,
reranker, and facade turn those inputs into exactly those orders. They do not
load a model and say nothing about how well a real model ranks text.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from evaluation.retrieval_metrics import hit_at_k, recall_at_k, reciprocal_rank
from retrieval.facade import RetrievalFacade
from retrieval.hybrid_search import HybridSearch
from retrieval.keyword_search import KeywordSearch
from retrieval.reranker import ResearchReranker
from retrieval.vector_search import VectorSearch

FIXTURE_PATH = Path(__file__).with_name("fixtures") / "known_answer_retrieval.json"


def _load() -> dict[str, Any]:
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def fixture_errors(fixture: dict[str, Any]) -> list[str]:
    """Reference checks for the fixture itself; an empty list means usable."""
    errors: list[str] = []
    if fixture.get("kind") != "correctness_fixture" or fixture.get("human_labelled_benchmark") is not False:
        errors.append("fixture must declare itself a correctness fixture, not a human-labelled benchmark")
    contract = fixture["contract"]
    papers = set(contract["papers"])
    width = len(contract["axes"])
    ids: list[str] = [row["chunk_id"] for row in contract["corpus"]]
    known = set(ids)
    if len(ids) != len(known):
        errors.append("duplicate chunk_id in corpus")
    for row in contract["corpus"]:
        if row["paper_id"] not in papers:
            errors.append(f"{row['chunk_id']}: unknown paper {row['paper_id']}")
        if len(row["embedding"]) != width:
            errors.append(f"{row['chunk_id']}: embedding width differs from axes")
    for query in contract["queries"]:
        qid = query["query_id"]
        if len(query["embedding"]) != width:
            errors.append(f"{qid}: embedding width differs from axes")
        referenced = list(query["relevant_chunk_ids"]) + list(query["lexical_decoy_chunk_ids"])
        referenced += list(query["irrelevant_chunk_ids"]) + list(query["rerank_grades"])
        for value in query["expected"].values():
            referenced += list(value) if isinstance(value, (list, dict)) else []
        missing = sorted({c for c in referenced if c not in known})
        if missing:
            errors.append(f"{qid}: unknown chunk ids {missing}")
        roles = [set(query["relevant_chunk_ids"]), set(query["lexical_decoy_chunk_ids"]), set(query["irrelevant_chunk_ids"])]
        if any(roles[i] & roles[j] for i in range(3) for j in range(i + 1, 3)):
            errors.append(f"{qid}: a chunk has two roles")
    return errors


class _QueryEncoder:
    """Returns the fixture vector for a known query text and refuses anything else."""

    def __init__(self, queries: list[dict[str, Any]]):
        self._vectors = {q["question"]: np.asarray(q["embedding"], dtype=np.float32) for q in queries}

    def encode(self, texts: str | list[str]) -> np.ndarray:
        if not isinstance(texts, str):
            raise AssertionError("documents must use their fixture embeddings")
        return self._vectors[texts]


class _GradeModel:
    """Cross-encoder stub that returns the fixture grade for each pair."""

    def __init__(self, corpus: list[dict[str, Any]], queries: list[dict[str, Any]]):
        text_to_id = {row["text"]: row["chunk_id"] for row in corpus}
        self._grades = {
            (q["question"], text): float(q["rerank_grades"][chunk_id])
            for q in queries
            for text, chunk_id in text_to_id.items()
            if chunk_id in q["rerank_grades"]
        }
        self.calls = 0

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        self.calls += 1
        return [self._grades[pair] for pair in pairs]


def _query(fixture: dict[str, Any], query_id: str) -> dict[str, Any]:
    return next(q for q in fixture["contract"]["queries"] if q["query_id"] == query_id)


def _chunks(fixture: dict[str, Any], ids: list[str] | None = None) -> list[dict[str, Any]]:
    rows = fixture["contract"]["corpus"]
    return [dict(row) for row in rows if ids is None or row["chunk_id"] in ids]


def _facade(fixture: dict[str, Any]) -> tuple[RetrievalFacade, _GradeModel]:
    contract = fixture["contract"]
    model = _GradeModel(contract["corpus"], contract["queries"])
    reranker = ResearchReranker(model=model)
    vector = VectorSearch(encoder=_QueryEncoder(contract["queries"]))
    hybrid = HybridSearch(vector=vector, keyword=KeywordSearch(), reranker=reranker)
    facade = RetrievalFacade(hybrid=hybrid, reranker=reranker)
    facade.add_chunks(_chunks(fixture))
    return facade, model


def _ids(hits: list[dict[str, Any]]) -> list[str]:
    return [hit["chunk_id"] for hit in hits]


def test_fixture_references_are_valid_and_labelled_as_correctness_only() -> None:
    fixture = _load()
    assert fixture_errors(fixture) == []
    assert "not human-labelled and not a benchmark" in fixture["authored"]["note"]


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda f: f["contract"]["queries"][0]["relevant_chunk_ids"].append("ka_missing"), "unknown chunk ids ['ka_missing']"),
        (lambda f: f["contract"]["queries"][1]["expected"]["rerank_order"].append("ghost"), "unknown chunk ids ['ghost']"),
        (lambda f: f["contract"]["corpus"][0].update(paper_id="paper_x"), "unknown paper paper_x"),
        (lambda f: f["contract"]["corpus"].append(dict(f["contract"]["corpus"][0])), "duplicate chunk_id in corpus"),
        (lambda f: f["contract"]["queries"][0]["irrelevant_chunk_ids"].append("ka_lora_update"), "a chunk has two roles"),
        (lambda f: f.update(human_labelled_benchmark=True), "not a human-labelled benchmark"),
    ],
)
def test_invalid_fixture_references_are_rejected(mutate, message) -> None:
    fixture = copy.deepcopy(_load())
    mutate(fixture)
    assert any(message in error for error in fixture_errors(fixture))


def test_vector_search_returns_the_hand_computed_order_and_scores() -> None:
    fixture = _load()
    query = _query(fixture, "ka_q_adapter")
    index = VectorSearch(encoder=_QueryEncoder(fixture["contract"]["queries"]))
    index.add_chunks(_chunks(fixture))

    hits = index.search(query["question"], top_k=10)

    assert _ids(hits) == query["expected"]["vector_order"]
    for hit in hits:
        assert hit["score"] == pytest.approx(query["expected"]["vector_scores"][hit["chunk_id"]], abs=1e-6)
    assert hits[0]["paper_id"] == "fixture_paper_lowrank"


def test_vector_ties_follow_chunk_id_regardless_of_insertion_order() -> None:
    fixture = _load()
    query = _query(fixture, "ka_q_quant")
    encoder = _QueryEncoder(fixture["contract"]["queries"])
    forward = VectorSearch(encoder=encoder)
    forward.add_chunks(_chunks(fixture))
    backward = VectorSearch(encoder=encoder)
    backward.add_chunks(list(reversed(_chunks(fixture))))

    expected = query["expected"]["vector_top3"]
    assert _ids(forward.search(query["question"], top_k=3)) == expected
    assert _ids(backward.search(query["question"], top_k=3)) == expected
    assert _ids(forward.search(query["question"], top_k=3)) == expected


def test_missing_results_return_fewer_hits_and_score_as_misses() -> None:
    fixture = _load()
    query = _query(fixture, "ka_q_quant")
    index = VectorSearch(encoder=_QueryEncoder(fixture["contract"]["queries"]))
    index.add_chunks(_chunks(fixture))

    filtered = index.search(query["question"], top_k=5, min_score=0.5)
    assert _ids(filtered) == query["expected"]["vector_min_score_0_5"]

    without_relevant = VectorSearch(encoder=_QueryEncoder(fixture["contract"]["queries"]))
    without_relevant.add_chunks([row for row in _chunks(fixture) if row["chunk_id"] != "ka_quant_nf4"])
    ranked = _ids(without_relevant.search(query["question"], top_k=5, min_score=0.5))
    assert ranked == []
    relevant = set(query["relevant_chunk_ids"])
    assert recall_at_k(ranked, relevant, 5) == 0.0
    assert hit_at_k(ranked, relevant, 5) == 0.0
    assert reciprocal_rank(ranked, relevant) == 0.0


def test_bm25_prefers_the_lexical_decoy_and_vector_search_does_not() -> None:
    fixture = _load()
    query = _query(fixture, "ka_q_adapter")
    facade, _model = _facade(fixture)

    bm25 = _ids(facade.retrieve(query["question"], top_k=7, mode="bm25"))
    vector = _ids(facade.retrieve(query["question"], top_k=7, mode="vector"))

    assert bm25 == query["expected"]["bm25_order"]
    assert set(query["relevant_chunk_ids"]).isdisjoint(bm25)
    assert vector == query["expected"]["vector_order"]
    assert vector.index("ka_lora_update") < vector.index("ka_decoy_rank")


def test_fusion_ranks_the_decoy_first_and_the_reranker_restores_the_answer() -> None:
    fixture = _load()
    query = _query(fixture, "ka_q_adapter")
    facade, model = _facade(fixture)

    fused = _ids(facade.retrieve(query["question"], top_k=7, mode="hybrid_rrf", pre_fusion_k=10, k0=60))
    reranked = facade.retrieve(
        query["question"], top_k=3, mode="hybrid_rrf_rerank", candidate_k=7, pre_fusion_k=10, k0=60
    )

    assert fused == query["expected"]["hybrid_rrf_order"]
    assert _ids(reranked) == query["expected"]["hybrid_rrf_rerank_top3"]
    assert [hit["rerank_score"] for hit in reranked] == [3.0, 1.0, 1.0]
    assert "ka_decoy_rank" not in _ids(reranked)
    assert model.calls == 1


@pytest.mark.parametrize("query_id", ["ka_q_adapter", "ka_q_quant"])
def test_reranker_orders_by_grade_then_chunk_id(query_id: str) -> None:
    fixture = _load()
    query = _query(fixture, query_id)
    contract = fixture["contract"]
    reranker = ResearchReranker(model=_GradeModel(contract["corpus"], contract["queries"]))
    candidates = _chunks(fixture, list(query["rerank_grades"]))

    forward = reranker.rerank(query["question"], candidates, top_k=10)
    backward = reranker.rerank(query["question"], list(reversed(candidates)), top_k=10)

    assert _ids(forward) == query["expected"]["rerank_order"]
    assert _ids(backward) == query["expected"]["rerank_order"]
    assert len(forward) == len(candidates)


def test_empty_candidate_sets_return_no_hits_and_skip_the_model() -> None:
    fixture = _load()
    contract = fixture["contract"]
    model = _GradeModel(contract["corpus"], contract["queries"])
    reranker = ResearchReranker(model=model)
    question = contract["queries"][0]["question"]

    assert reranker.rerank(question, [], top_k=5) == []
    empty_vector = VectorSearch(encoder=_QueryEncoder(contract["queries"]))
    assert empty_vector.search(question, top_k=5) == []
    empty = RetrievalFacade(
        hybrid=HybridSearch(vector=empty_vector, keyword=KeywordSearch(), reranker=reranker),
        reranker=reranker,
    )
    for mode in ("bm25", "vector", "hybrid_rrf", "hybrid_rrf_rerank"):
        assert empty.retrieve(question, top_k=5, mode=mode, candidate_k=5, pre_fusion_k=5) == []
    assert model.calls == 0


def test_invalid_candidate_references_are_refused() -> None:
    fixture = _load()
    contract = fixture["contract"]
    reranker = ResearchReranker(model=_GradeModel(contract["corpus"], contract["queries"]))
    question = contract["queries"][0]["question"]
    first = _chunks(fixture)[0]

    with pytest.raises(ValueError, match="unique chunk_ids"):
        reranker.rerank(question, [first, dict(first)], top_k=2)
    with pytest.raises(ValueError, match="unique chunk_ids"):
        reranker.rerank(question, [{"text": first["text"]}], top_k=1)
    with pytest.raises(ValueError, match="chunk_id is required"):
        VectorSearch(encoder=_QueryEncoder(contract["queries"])).add_chunks([{"text": "x", "embedding": [1, 0, 0, 0]}])
    facade, _model = _facade(fixture)
    with pytest.raises(ValueError, match="chunk id already exists"):
        facade.add_chunks([first])
