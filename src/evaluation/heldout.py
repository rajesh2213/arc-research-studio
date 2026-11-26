"""Held-out retrieval evaluation protocol (``heldout-v1``).

The development file ``research_eval.json`` selected the production retrieval
settings, so it is scored here only as development data. A held-out file is a
separate, newly written question set over the same chunk catalog. This module
validates that file, checks it for leakage against the development set,
locks the configuration in a preregistration before any held-out run, and
refuses a second run on the same labels.

Labels must come from human annotators. Model-drafted labels are rejected.
Agreement is computed from the second annotator's labels stored in the file;
a self-reported agreement number is not accepted.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from evaluation.retrieval_metrics import (
    hit_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    summarize_retrieval_metrics,
)

PROTOCOL_VERSION = "heldout-v1"
MODES = ("bm25", "vector", "hybrid_rrf", "hybrid_rrf_rerank")
KS = (5, 10)
RETRIEVE_TOP_K = max(KS)
AGGREGATION = "macro mean over labelled queries; every query has weight 1"
NEAR_DUPLICATE_JACCARD = 0.6
SAME_LABELS_JACCARD = 0.4
MIN_QUESTIONS = 30
MIN_QUESTIONS_PER_PAPER = 5
MIN_DOUBLE_LABEL_FRACTION = 0.2
MIN_DOUBLE_LABELLED = 6

_QUERY_ID = re.compile(r"^h[0-9]{3,}$")
_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    "a an and are as at be by does do for from how in is it of on or that the this to "
    "what when which who why with".split()
)


class Annotator(BaseModel):
    model_config = ConfigDict(extra="forbid")

    annotator_id: str = Field(min_length=1)
    role: Literal["primary", "second"]


class Provenance(BaseModel):
    model_config = ConfigDict(extra="forbid")

    annotators: list[Annotator] = Field(min_length=1)
    label_source: Literal["human"]
    labelled_at: str = Field(min_length=10)
    labelled_before_any_retrieval_run: Literal[True]
    used_arc_retrieval_while_labelling: Literal[False]
    saw_development_questions: bool
    method: str = Field(min_length=20)
    guideline_version: Literal["heldout-v1"]


class HeldOutQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query_id: str
    question: str = Field(min_length=10)
    relevant_chunk_ids: list[str] = Field(min_length=1)
    source_paper_ids: list[str] = Field(min_length=1)
    annotator_id: str = Field(min_length=1)
    relevance_note: str = Field(min_length=10)

    @field_validator("query_id")
    @classmethod
    def _query_id(cls, value: str) -> str:
        if _QUERY_ID.fullmatch(value) is None:
            raise ValueError("held-out query ids look like h001")
        return value

    @field_validator("relevant_chunk_ids")
    @classmethod
    def _unique_labels(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("relevant_chunk_ids repeats an id")
        return value


class SecondLabels(BaseModel):
    model_config = ConfigDict(extra="forbid")

    annotator_id: str = Field(min_length=1)
    labels: dict[str, list[str]]
    adjudicated: bool
    adjudication_note: str = ""


class HeldOutDataset(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_id: str = Field(pattern=r"^research_heldout_v[0-9]+$")
    split: Literal["held_out"]
    protocol_version: Literal["heldout-v1"]
    catalog_path: str
    catalog_corpus_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    development_dataset_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    provenance: Provenance
    second_labels: SecondLabels
    questions: list[HeldOutQuestion] = Field(min_length=1)


def _tokens(text: str) -> frozenset[str]:
    return frozenset(t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS)


def question_similarity(left: str, right: str) -> float:
    """Token Jaccard after lowercasing and removing a short stopword list."""
    a, b = _tokens(left), _tokens(right)
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def labels_sha256(questions: Sequence[Mapping[str, Any]]) -> str:
    """Fingerprint of query ids, question text, and sorted labels."""
    rows = sorted(
        (
            {
                "query_id": str(q["query_id"]),
                "question": str(q["question"]),
                "relevant_chunk_ids": sorted(str(c) for c in q["relevant_chunk_ids"]),
            }
            for q in questions
        ),
        key=lambda row: row["query_id"],
    )
    encoded = json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def label_agreement(primary: Mapping[str, Sequence[str]], second: Mapping[str, Sequence[str]]) -> dict[str, Any]:
    """Per-query Jaccard and exact-set agreement between two annotators."""
    per_query = {}
    for qid in sorted(second):
        a, b = set(primary.get(qid, [])), set(second[qid])
        union = a | b
        per_query[qid] = {
            "jaccard": (len(a & b) / len(union)) if union else 1.0,
            "exact": a == b,
        }
    values = [row["jaccard"] for row in per_query.values()]
    return {
        "double_labelled": len(per_query),
        "mean_jaccard": (sum(values) / len(values)) if values else None,
        "exact_set_agreement": (sum(row["exact"] for row in per_query.values()) / len(per_query)) if per_query else None,
        "per_query": per_query,
    }


def validate_heldout(
    payload: Mapping[str, Any],
    *,
    catalog: Sequence[Mapping[str, Any]],
    catalog_corpus_sha256: str,
    development: Sequence[Mapping[str, Any]],
    development_sha256: str,
) -> dict[str, Any]:
    """Return ``{"ok", "errors", "dataset", "agreement", "labels_sha256"}``.

    ``ok`` is true only when every protocol rule passes. Errors name the rule
    and the query id; they never repair the file.
    """
    errors: list[str] = []
    try:
        dataset = HeldOutDataset.model_validate(payload)
    except Exception as exc:
        return {"ok": False, "errors": [f"schema: {exc}"], "dataset": None, "agreement": None, "labels_sha256": None}

    if dataset.catalog_corpus_sha256 != catalog_corpus_sha256:
        errors.append("catalog: corpus fingerprint differs from the frozen catalog")
    if dataset.development_dataset_sha256 != development_sha256:
        errors.append("development: development file changed or was not the recorded version")

    chunk_paper = {str(row["chunk_id"]): str(row.get("paper_id", "")) for row in catalog}
    papers = set(chunk_paper.values())
    dev_ids = {str(row["query_id"]) for row in development}
    dev_questions = [(str(row["query_id"]), str(row.get("question", "")), set(row.get("relevant_chunk_ids") or [])) for row in development]
    annotators = {a.annotator_id: a.role for a in dataset.provenance.annotators}

    seen: dict[str, str] = {}
    per_paper: dict[str, int] = {}
    for q in dataset.questions:
        if q.query_id in seen:
            errors.append(f"{q.query_id}: duplicate query id")
        if q.query_id in dev_ids:
            errors.append(f"{q.query_id}: query id is used by the development set")
        if annotators.get(q.annotator_id) != "primary":
            errors.append(f"{q.query_id}: annotator is not a listed primary annotator")
        missing = [c for c in q.relevant_chunk_ids if c not in chunk_paper]
        if missing:
            errors.append(f"{q.query_id}: labels not in catalog {missing}")
        unknown_papers = [p for p in q.source_paper_ids if p not in papers]
        if unknown_papers:
            errors.append(f"{q.query_id}: unknown source papers {unknown_papers}")
        label_papers = {chunk_paper[c] for c in q.relevant_chunk_ids if c in chunk_paper}
        if label_papers - set(q.source_paper_ids):
            errors.append(f"{q.query_id}: labelled chunks come from papers outside source_paper_ids")
        for paper in set(q.source_paper_ids):
            per_paper[paper] = per_paper.get(paper, 0) + 1
        labels = set(q.relevant_chunk_ids)
        for dev_id, dev_text, dev_labels in dev_questions:
            similarity = question_similarity(q.question, dev_text)
            if similarity >= NEAR_DUPLICATE_JACCARD:
                errors.append(f"{q.query_id}: near-duplicate of development {dev_id} ({similarity:.2f})")
            elif labels == dev_labels and similarity >= SAME_LABELS_JACCARD:
                errors.append(f"{q.query_id}: same labels and similar wording as development {dev_id}")
        for other_id, other_text in seen.items():
            similarity = question_similarity(q.question, other_text)
            if similarity >= NEAR_DUPLICATE_JACCARD:
                errors.append(f"{q.query_id}: near-duplicate of held-out {other_id} ({similarity:.2f})")
        seen[q.query_id] = q.question

    if len(dataset.questions) < MIN_QUESTIONS:
        errors.append(f"size: {len(dataset.questions)} questions, protocol needs at least {MIN_QUESTIONS}")
    for paper in sorted(papers):
        if per_paper.get(paper, 0) < MIN_QUESTIONS_PER_PAPER:
            errors.append(f"coverage: {paper} has {per_paper.get(paper, 0)} questions, needs {MIN_QUESTIONS_PER_PAPER}")

    second = dataset.second_labels
    if annotators.get(second.annotator_id) != "second":
        errors.append("agreement: second annotator is not listed with role second")
    if second.annotator_id in {q.annotator_id for q in dataset.questions}:
        errors.append("agreement: second annotator also wrote primary labels")
    unknown = sorted(set(second.labels) - set(seen))
    if unknown:
        errors.append(f"agreement: second labels for unknown queries {unknown}")
    for qid, ids in second.labels.items():
        missing = [c for c in ids if c not in chunk_paper]
        if missing:
            errors.append(f"agreement: {qid} second labels not in catalog {missing}")
    needed = max(MIN_DOUBLE_LABELLED, int(round(MIN_DOUBLE_LABEL_FRACTION * len(dataset.questions) + 0.4999)))
    if len(second.labels) < needed:
        errors.append(f"agreement: {len(second.labels)} double-labelled queries, protocol needs {needed}")
    if not second.adjudicated:
        errors.append("agreement: disagreements were not adjudicated before evaluation")

    primary = {q.query_id: q.relevant_chunk_ids for q in dataset.questions}
    agreement = label_agreement(primary, second.labels)
    fingerprint = labels_sha256([q.model_dump() for q in dataset.questions])
    return {
        "ok": not errors,
        "errors": errors,
        "dataset": dataset,
        "agreement": agreement,
        "labels_sha256": fingerprint,
    }


def mode_configurations(production_kwargs: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Frozen retrieval arguments for each mode, taken from the production settings."""
    fusion = {key: production_kwargs[key] for key in ("pre_fusion_k", "k0", "bm25_weight", "vector_weight", "expand")}
    return {
        "bm25": {},
        "vector": {},
        "hybrid_rrf": dict(fusion),
        "hybrid_rrf_rerank": {**fusion, "candidate_k": production_kwargs["candidate_k"]},
    }


def configuration_sha256(configurations: Mapping[str, Mapping[str, Any]]) -> str:
    encoded = json.dumps(configurations, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def build_preregistration(
    *,
    dataset_id: str,
    labels_fingerprint: str,
    catalog_corpus_sha256: str,
    configurations: Mapping[str, Mapping[str, Any]],
    created_at: str,
) -> dict[str, Any]:
    return {
        "protocol_version": PROTOCOL_VERSION,
        "dataset_id": dataset_id,
        "labels_sha256": labels_fingerprint,
        "catalog_corpus_sha256": catalog_corpus_sha256,
        "modes": list(MODES),
        "ks": list(KS),
        "retrieve_top_k": RETRIEVE_TOP_K,
        "aggregation": AGGREGATION,
        "configurations": {mode: dict(configurations[mode]) for mode in MODES},
        "configuration_sha256": configuration_sha256(configurations),
        "statistical_analysis": None,
        "created_at": created_at,
    }


def check_preregistration(
    prereg: Mapping[str, Any],
    *,
    dataset_id: str,
    labels_fingerprint: str,
    catalog_corpus_sha256: str,
    configurations: Mapping[str, Mapping[str, Any]],
) -> list[str]:
    """Return mismatches between a preregistration and the run about to start."""
    expected = {
        "protocol_version": PROTOCOL_VERSION,
        "dataset_id": dataset_id,
        "labels_sha256": labels_fingerprint,
        "catalog_corpus_sha256": catalog_corpus_sha256,
        "modes": list(MODES),
        "ks": list(KS),
        "retrieve_top_k": RETRIEVE_TOP_K,
        "aggregation": AGGREGATION,
        "configuration_sha256": configuration_sha256(configurations),
        "statistical_analysis": None,
    }
    return [key for key, value in expected.items() if prereg.get(key) != value]


def consumed_result_path(results_dir: Path, dataset_id: str, labels_fingerprint: str) -> Path:
    return results_dir / f"heldout_{dataset_id}_{labels_fingerprint[:12]}.json"


Retriever = Callable[[str, int], list[dict[str, Any]]]


def evaluate_modes(
    questions: Sequence[Mapping[str, Any]],
    retrievers: Mapping[str, Retriever],
    *,
    split: Literal["development", "held_out"],
) -> dict[str, Any]:
    """Score every mode on the same labelled queries with the same K values.

    Queries with empty labels are excluded before retrieval and listed.
    A retrieval error is recorded for that query and mode and scored as an
    empty ranking, so a failing mode cannot drop hard queries.
    """
    if set(retrievers) != set(MODES):
        raise ValueError("every registered mode must be evaluated")
    labelled = [q for q in questions if q.get("relevant_chunk_ids")]
    excluded = [str(q["query_id"]) for q in questions if not q.get("relevant_chunk_ids")]
    per_mode: dict[str, Any] = {}
    for mode in MODES:
        retrieve = retrievers[mode]
        pairs: list[tuple[list[str], set[str]]] = []
        rows = []
        failures = 0
        for q in labelled:
            relevant = {str(c) for c in q["relevant_chunk_ids"]}
            error = None
            try:
                hits = retrieve(str(q["question"]), RETRIEVE_TOP_K)
                ids = [str(hit["chunk_id"]) for hit in hits][:RETRIEVE_TOP_K]
            except Exception as exc:
                ids = []
                error = type(exc).__name__
                failures += 1
            pairs.append((ids, relevant))
            metrics: dict[str, Any] = {"reciprocal_rank": reciprocal_rank(ids, relevant)}
            for k in KS:
                metrics[f"recall@{k}"] = recall_at_k(ids, relevant, k)
                metrics[f"precision@{k}"] = precision_at_k(ids, relevant, k)
                metrics[f"hit@{k}"] = hit_at_k(ids, relevant, k)
                metrics[f"ndcg@{k}"] = ndcg_at_k(ids, relevant, k)
            rows.append({"query_id": str(q["query_id"]), "retrieved_ids": ids, "metrics": metrics, "error": error})
        per_mode[mode] = {
            "summary": {f"k{k}": summarize_retrieval_metrics(pairs, k=k) for k in KS},
            "failures": failures,
            "per_query": rows,
        }
    return {
        "split": split,
        "held_out": split == "held_out",
        "generalization": False,
        "statistical_significance": None,
        "semantic_correctness": None,
        "ks": list(KS),
        "retrieve_top_k": RETRIEVE_TOP_K,
        "aggregation": AGGREGATION,
        "labelled_query_ids": [str(q["query_id"]) for q in labelled],
        "excluded_query_ids": excluded,
        "modes": per_mode,
    }
