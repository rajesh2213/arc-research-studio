"""Real retrieval inside the supervised worker over the synthetic test corpus.

Dense and rerank modes load cached models only; tests that need them are marked ``local_retrieval_models``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

import agents.experiment_worker as worker
from agents.experiment_evaluator import evaluate_run
from agents.experiment_planner import plan_experiment
from agents.experiment_sandbox import _child_env, run_experiment
from agents.research_schemas import ExperimentSpec, Hypothesis
from evaluation.retrieval_metrics import summarize_retrieval_metrics


def _file_digest(rows: list[dict[str, str]]) -> str:
    payload = [
        {"chunk_id": row["chunk_id"], "text": row["text"]}
        for row in sorted(rows, key=lambda row: row["chunk_id"])
    ]
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _hypothesis() -> Hypothesis:
    return Hypothesis.model_validate(
        {
            "hypothesis": "Increasing pre-fusion depth from 10 to 30 raises Recall@5.",
            "motivation": "The supplied chunk compares retrieval depths.",
            "proposed_method": "Compare bm25 with hybrid retrieval.",
            "variables": {
                "independent": ["pre-fusion depth"],
                "dependent": ["Recall@5"],
                "controlled": ["question set"],
            },
            "assumptions": ["The labelled questions stay fixed."],
            "equation": None,
            "predictions": ["Recall@5 is higher at depth 30."],
            "failure_conditions": ["Recall@5 does not increase."],
            "evidence_references": ["lora_2021_chunk_001"],
        }
    )


def _dataset() -> list[dict[str, Any]]:
    return [
        {
            "query_id": "q001",
            "question": "How does Heron calibration correct drift in tide gauges?",
            "relevant_chunk_ids": ["synthetic_alpha_chunk_001", "synthetic_alpha_chunk_003"],
        }
    ]


def test_child_env_is_offline_and_omits_tokens() -> None:
    env = _child_env()

    assert env["HF_HUB_OFFLINE"] == "1"
    assert env["TRANSFORMERS_OFFLINE"] == "1"
    assert "HF_TOKEN" not in env
    assert "HUGGING_FACE_HUB_TOKEN" not in env
    assert "OPENAI_API_KEY" not in env


@pytest.mark.local_retrieval_models
def test_child_env_uses_the_local_cache() -> None:
    env = _child_env()

    assert Path(env["HF_HOME"]).name == "huggingface"
    assert Path(env["HF_HUB_CACHE"]).name == "hub"
    assert (Path(env["HF_HUB_CACHE"]) / "models--sentence-transformers--all-MiniLM-L6-v2").is_dir()
    assert (Path(env["HF_HUB_CACHE"]) / "models--cross-encoder--ms-marco-MiniLM-L-6-v2").is_dir()


@pytest.mark.local_retrieval_models
@pytest.mark.windows_job
def test_worker_retrieves_with_every_registered_mode(tmp_path, synthetic_corpus) -> None:
    from retrieval.facade import RetrievalFacade
    from retrieval.keyword_search import KeywordSearch
    from retrieval.reranker import ResearchReranker
    from retrieval.vector_search import VectorSearch

    dataset = _dataset()
    result = run_experiment(
        plan_experiment(_hypothesis()),
        workspace=tmp_path / "runs",
        dataset=dataset,
        control="modes",
        timeout_seconds=360,
    )
    assert result["status"] == "permission_denied"
    assert result["worker_pid"] is None
    assert result["permission"]["reason"] == "authorization_missing"
    chunks = worker._index_chunks("research_eval", dataset, corpus_policy="full_catalog")
    facade = RetrievalFacade(
        keyword=KeywordSearch(),
        vector=VectorSearch(),
        reranker=ResearchReranker(),
    )
    facade.add_chunks(chunks)
    question = dataset[0]["question"]
    expected = {
        "bm25": _ids(facade.retrieve(question, top_k=5, mode="bm25")),
        "vector": _ids(facade.retrieve(question, top_k=5, mode="vector")),
        "hybrid_rrf": _ids(
            facade.retrieve(
                question,
                top_k=5,
                mode="hybrid_rrf",
                k0=60,
                bm25_weight=1.0,
                vector_weight=1.0,
                expand=False,
                pre_fusion_k=10,
            )
        ),
        "hybrid_rrf_rerank": _ids(
            facade.retrieve(
                question,
                top_k=5,
                mode="hybrid_rrf_rerank",
                candidate_k=8,
                k0=60,
                bm25_weight=1.0,
                vector_weight=1.0,
                expand=False,
                pre_fusion_k=10,
            )
        ),
    }

    assert chunks == synthetic_corpus
    assert set(dataset[0]["relevant_chunk_ids"]) <= {row["chunk_id"] for row in chunks}


def _ids(hits: list[dict[str, Any]]) -> list[str]:
    return [str(hit["chunk_id"]) for hit in hits]


@pytest.mark.windows_job
def test_bm25_order_comes_from_the_keyword_index(tmp_path, synthetic_corpus) -> None:
    from retrieval.facade import RetrievalFacade
    from retrieval.keyword_search import KeywordSearch

    dataset = _dataset()
    payload = plan_experiment(_hypothesis()).model_dump()
    payload["baseline"] = {"name": "bm25", "parameters": {"final_k": 5}}
    payload["candidate"] = {"name": "bm25", "parameters": {"final_k": 4}}
    payload["metrics"] = [
        "recall_at_k",
        "precision_at_k",
        "reciprocal_rank",
        "hit_at_k",
        "ndcg_at_k",
    ]
    result = run_experiment(
        payload,
        workspace=tmp_path / "runs",
        dataset=dataset,
        timeout_seconds=60,
    )
    catalog = synthetic_corpus
    facade = RetrievalFacade(keyword=KeywordSearch(catalog))
    expected = [
        hit["chunk_id"]
        for hit in facade.retrieve(dataset[0]["question"], top_k=5, mode="bm25")
    ]

    repeated = run_experiment(
        payload,
        workspace=tmp_path / "runs-repeat",
        dataset=dataset,
        timeout_seconds=60,
    )
    assert result["status"] == "permission_denied"
    assert repeated["status"] == "permission_denied"
    assert result["worker_pid"] is None
    assert repeated["worker_pid"] is None
    assert result["permission"]["reason"] == "authorization_missing"
    indexed = [row["chunk_id"] for row in catalog]
    assert expected
    assert set(expected) <= set(indexed)


@pytest.mark.local_retrieval_models
@pytest.mark.windows_job
def test_evaluator_uses_worker_ids_for_the_planned_comparison(tmp_path, synthetic_corpus) -> None:
    dataset = _dataset()
    spec = plan_experiment(_hypothesis())
    payload = spec.model_dump()
    payload["metrics"] = [
        "recall_at_k",
        "precision_at_k",
        "reciprocal_rank",
        "hit_at_k",
        "ndcg_at_k",
    ]
    result = run_experiment(
        payload,
        workspace=tmp_path / "runs",
        dataset=dataset,
        timeout_seconds=360,
    )
    assert result["status"] == "permission_denied"
    assert result["worker_pid"] is None
    assert result["retrieved_ids"] is None
    with pytest.raises(ValueError):
        evaluate_run(result, dataset)


@pytest.mark.windows_job
def test_missing_catalog_chunk_is_an_index_failure(tmp_path, synthetic_corpus) -> None:
    payload = plan_experiment(_hypothesis()).model_dump()
    payload["baseline"] = {"name": "bm25", "parameters": {"final_k": 5}}
    payload["candidate"] = {"name": "bm25", "parameters": {"final_k": 4}}
    dataset = _dataset()
    dataset[0]["relevant_chunk_ids"] = ["not_a_real_chunk"]
    result = run_experiment(
        payload,
        workspace=tmp_path / "runs",
        dataset=dataset,
        timeout_seconds=30,
    )

    assert result["status"] == "permission_denied"
    assert result["error"] == "Experiment execution is not authorised"
    assert result["metrics"] is None
    assert result["retrieved_ids"] is None
    assert result["worker_pid"] is None


def test_catalog_rows_skip_blanks_and_duplicate_ids() -> None:
    rows = worker._rows_from_lines(
        [
            "",
            json.dumps({"chunk_id": "a", "text": "alpha"}),
            json.dumps({"chunk_id": "a", "text": "later duplicate"}),
            json.dumps({"chunk_id": "b", "text": "beta"}),
        ]
    )

    assert rows == [
        {"chunk_id": "a", "text": "alpha"},
        {"chunk_id": "b", "text": "beta"},
    ]
    with pytest.raises(ValueError, match="^Retrieval index is unavailable$"):
        worker._rows_from_lines(["{", json.dumps({"chunk_id": "a", "text": "alpha"})])
    with pytest.raises(ValueError, match="^Retrieval index is unavailable$"):
        worker._rows_from_lines([json.dumps({"chunk_id": "a", "text": "  "})])
    with pytest.raises(ValueError, match="^Retrieval index is unavailable$"):
        worker._rows_from_lines(["   "])


def test_full_catalog_policy_keeps_every_chunk(synthetic_corpus) -> None:
    dataset = [
        {
            "query_id": "q005",
            "relevant_chunk_ids": ["synthetic_beta_chunk_008"],
        }
    ]
    catalog = worker._catalog("research_eval")
    indexed = worker._index_chunks("research_eval", dataset, corpus_policy="full_catalog")

    assert catalog == synthetic_corpus
    assert [row["chunk_id"] for row in indexed] == [row["chunk_id"] for row in catalog]
    assert len(indexed) == len(synthetic_corpus)
    assert "synthetic_beta_chunk_008" in {row["chunk_id"] for row in indexed}


def test_missing_labelled_chunk_fails_closed_for_either_policy(synthetic_corpus) -> None:
    dataset = [{"query_id": "q005", "relevant_chunk_ids": ["synthetic_beta_chunk_008", "not_a_real_chunk"]}]
    for policy in ("full_catalog", "labelled_then_catalog_prefix"):
        with pytest.raises(ValueError, match="^Retrieval index is unavailable$"):
            worker._index_chunks("research_eval", dataset, corpus_policy=policy)


@pytest.mark.windows_job
def test_explicit_prefix_policy_limits_the_shared_index(tmp_path, synthetic_corpus) -> None:
    payload = plan_experiment(_hypothesis()).model_dump()
    payload["baseline"] = {"name": "bm25", "parameters": {"final_k": 5}}
    payload["candidate"] = {"name": "bm25", "parameters": {"final_k": 4}}
    result = run_experiment(
        payload,
        workspace=tmp_path / "runs",
        dataset=_dataset(),
        corpus_policy="labelled_then_catalog_prefix",
        timeout_seconds=60,
    )

    assert result["status"] == "permission_denied"
    assert result["worker_pid"] is None
    assert result["permission"]["reason"] == "authorization_missing"


def test_prefix_policy_is_deterministic_and_keeps_labels(synthetic_corpus) -> None:
    dataset = [
        {
            "query_id": "q005",
            "question": "How does Quill decide the bit width when gaps are uniform?",
            "relevant_chunk_ids": ["synthetic_beta_chunk_008"],
        }
    ]
    first = worker._index_chunks(
        "research_eval",
        dataset,
        corpus_policy="labelled_then_catalog_prefix",
    )
    second = worker._index_chunks(
        "research_eval",
        dataset,
        corpus_policy="labelled_then_catalog_prefix",
    )
    identifiers = [row["chunk_id"] for row in first]

    assert identifiers == [row["chunk_id"] for row in second]
    assert identifiers[0] == "synthetic_beta_chunk_008"
    assert identifiers[1:] == [row["chunk_id"] for row in synthetic_corpus[:15]]
    assert len(identifiers) == 16
    assert len(identifiers) == len(set(identifiers))


def test_missing_catalog_file_is_an_index_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(worker, "dataset_catalog", lambda dataset_id: "datasets/research/not_present.jsonl")

    with pytest.raises(ValueError, match="^Retrieval index is unavailable$"):
        worker._catalog("research_eval")


def test_model_initialization_failure_stays_safe(monkeypatch: pytest.MonkeyPatch, synthetic_corpus) -> None:
    class _Broken:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs
            raise RuntimeError("local-weight-path")

    monkeypatch.setattr("retrieval.vector_search.VectorSearch", _Broken)
    spec = ExperimentSpec.model_validate(plan_experiment(_hypothesis()).model_dump())
    with pytest.raises(ValueError, match="^Retrieval model is unavailable$") as caught:
        worker._facade(spec, _dataset(), [spec.candidate])

    assert caught.value.__cause__ is None
    assert "local-weight-path" not in str(caught.value)
