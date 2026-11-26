from __future__ import annotations

from evaluation.rag_evaluator import RagEvaluator


def test_rag_evaluator_excludes_empty_labels_and_aggregates():
    def fake_retriever(question: str, top_k: int):
        return [{"chunk_id": "c1"}, {"chunk_id": "c2"}][:top_k]

    evaluator = RagEvaluator({"fake": fake_retriever}, ks=(2,))
    dataset = [
        {
            "query_id": "q1",
            "question": "q?",
            "relevant_chunk_ids": ["c1", "c9"],
            "answerable": True,
        },
        {
            "query_id": "q2",
            "question": "unanswerable?",
            "relevant_chunk_ids": [],
            "answerable": False,
        },
    ]
    report = evaluator.evaluate(dataset, top_k=2)
    assert report["excluded_query_count"] == 1
    assert report["eligible_query_count"] == 1
    assert report["summary"]["fake"]["mean_recall@2"] == 0.5
    assert report["summary"]["fake"]["mean_precision@2"] == 0.5
    assert report["summary"]["fake"]["mrr"] == 1.0


def test_rag_evaluator_rejects_duplicate_query_ids():
    evaluator = RagEvaluator({"fake": lambda q, k: []}, ks=(5,))
    with __import__("pytest").raises(ValueError, match="Duplicate"):
        evaluator.evaluate(
            [
                {"query_id": "q1", "question": "a", "relevant_chunk_ids": ["c"]},
                {"query_id": "q1", "question": "b", "relevant_chunk_ids": ["c"]},
            ]
        )
