from __future__ import annotations

import pytest

from evaluation.retrieval_metrics import (
    hit_at_k,
    mean_precision_at_k,
    mean_recall_at_k,
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    recall_ceiling_at_k,
    reciprocal_rank,
    summarize_retrieval_metrics,
)


def test_retrieval_metrics():
    retrieved = ["A", "X", "B", "Y", "Z"]
    relevant = {"A", "B", "C", "D"}
    assert recall_at_k(retrieved, relevant, 5) == 0.5
    assert precision_at_k(retrieved, relevant, 5) == 0.4
    assert reciprocal_rank(retrieved, relevant) == 1.0


def test_sanity_check_abcd():
    retrieved = ["a", "b", "c", "d", "e"]
    relevant = {"b", "d", "f", "g"}
    assert recall_at_k(retrieved, relevant, 5) == 0.5
    assert precision_at_k(retrieved, relevant, 5) == 0.4
    assert reciprocal_rank(retrieved, relevant) == 0.5


def test_reciprocal_rank():
    retrieved = ["X", "Y", "B", "A"]
    relevant = {"A", "B"}
    assert reciprocal_rank(retrieved, relevant) == 1 / 3


def test_no_relevant_results():
    retrieved = ["X", "Y", "Z"]
    relevant = {"A", "B"}
    assert recall_at_k(retrieved, relevant, 3) == 0.0
    assert precision_at_k(retrieved, relevant, 3) == 0.0
    assert reciprocal_rank(retrieved, relevant) == 0.0


def test_invalid_k():
    retrieved = ["A"]
    relevant = {"A"}
    with pytest.raises(ValueError, match="k must be greater than 0"):
        recall_at_k(retrieved, relevant, 0)
    with pytest.raises(ValueError, match="k must be greater than 0"):
        precision_at_k(retrieved, relevant, -1)


def test_empty_retrieved():
    relevant = {"A", "B"}
    assert recall_at_k([], relevant, 5) == 0.0
    assert precision_at_k([], relevant, 5) == 0.0
    assert reciprocal_rank([], relevant) == 0.0


def test_empty_relevant_ids_unscored():
    retrieved = ["A", "B", "C"]
    assert recall_at_k(retrieved, set(), 3) is None
    assert precision_at_k(retrieved, set(), 3) is None
    assert reciprocal_rank(retrieved, set()) is None


def test_relevant_ids_list_is_accepted():
    retrieved = ["A", "X", "B"]
    relevant_list = ["A", "B", "C"]
    assert recall_at_k(retrieved, relevant_list, 3) == pytest.approx(2 / 3)
    assert precision_at_k(retrieved, relevant_list, 3) == pytest.approx(2 / 3)
    assert reciprocal_rank(retrieved, relevant_list) == 1.0


def test_duplicate_chunk_ids_in_retrieved():
    retrieved = ["A", "A", "B", "B", "X"]
    relevant = {"A", "B", "C"}
    assert recall_at_k(retrieved, relevant, 5) == pytest.approx(2 / 3)
    assert precision_at_k(retrieved, relevant, 5) == pytest.approx(2 / 5)
    assert reciprocal_rank(retrieved, relevant) == 1.0


def test_mean_metrics_exclude_empty_labels():
    results = [
        (["A", "X"], {"A"}),
        (["X", "B"], {"A", "B"}),
        (["X", "Y"], set()),            
    ]
    assert mean_recall_at_k(results, k=2) == pytest.approx((1.0 + 0.5) / 2)
    assert mean_precision_at_k(results, k=2) == pytest.approx((0.5 + 0.5) / 2)
    assert mean_reciprocal_rank(results) == pytest.approx((1.0 + 0.5) / 2)
    summary = summarize_retrieval_metrics(results, k=2)
    assert summary["n_scored"] == 2
    assert summary["n_excluded"] == 1


def test_mean_reciprocal_rank_empty():
    assert mean_reciprocal_rank([]) is None


def test_k_truncates_retrieved():
    retrieved = ["X", "Y", "A", "B"]
    relevant = {"A", "B"}
    assert recall_at_k(retrieved, relevant, 2) == 0.0
    assert precision_at_k(retrieved, relevant, 2) == 0.0
    assert reciprocal_rank(retrieved, relevant) == pytest.approx(1 / 3)


def test_precision_denominator_remains_k_when_short():
    retrieved = ["A"]              
    relevant = {"A", "B"}
                                        
    assert precision_at_k(retrieved, relevant, 5) == pytest.approx(0.2)


def test_hit_at_k_and_ndcg_binary():
    retrieved = ["a", "b", "c", "d", "e"]
    relevant = {"b", "d", "f", "g"}
    assert hit_at_k(retrieved, relevant, 5) == 1.0
    assert hit_at_k(["x", "y", "z"], relevant, 3) == 0.0
                                                                                  
    import math

    dcg = 1 / math.log2(3) + 1 / math.log2(5)
    idcg = sum(1 / math.log2(i + 1) for i in range(1, 5))
    assert ndcg_at_k(retrieved, relevant, 5) == pytest.approx(dcg / idcg)


def test_recall_ceiling_at_k():
    assert recall_ceiling_at_k(20, 5) == 0.25
    assert recall_ceiling_at_k(3, 5) == 1.0
    assert recall_ceiling_at_k(0, 5) is None


def test_hit_and_ndcg_hand_examples():
    assert hit_at_k([], {"A"}, 5) == 0.0
    assert hit_at_k(["A", "A"], {"A"}, 1) == 1.0
    assert ndcg_at_k(["A", "B", "A"], {"A"}, 3) == 1.0
                                                                                     
                                                    
    import math

    dcg = 1 / math.log2(3)
    idcg = 1 / math.log2(2) + 1 / math.log2(3)
    assert ndcg_at_k(["B", "A"], {"A", "C"}, 2) == pytest.approx(dcg / idcg)
    assert ndcg_at_k(["X"], set(), 5) is None
    assert hit_at_k(["X"], set(), 5) is None


def test_summarize_includes_hit_and_ndcg():
    results = [(["A", "X"], {"A"}), (["X", "Y"], {"A"})]
    summary = summarize_retrieval_metrics(results, k=2)
    assert summary["mean_hit@2"] == pytest.approx(0.5)
    assert summary["mean_ndcg@2"] is not None
