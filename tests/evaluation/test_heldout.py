from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from agents.corpus_identity import corpus_sha256
from evaluation.heldout import (
    KS,
    MODES,
    RETRIEVE_TOP_K,
    build_preregistration,
    check_preregistration,
    consumed_result_path,
    evaluate_modes,
    labels_sha256,
    mode_configurations,
    question_similarity,
    validate_heldout,
)

ROOT = Path(__file__).resolve().parents[2]
DEV_PATH = ROOT / "datasets" / "research" / "research_eval.json"
                                                                                          
DEV_SHA256 = "1dd237e66743201c50a055d263499bd10c2c80dca19162772beee993e466f70f"
PAPERS = ("paper_a", "paper_b", "paper_c", "paper_d")
PRODUCTION = {
    "mode": "hybrid_rrf_rerank",
    "candidate_k": 20,
    "pre_fusion_k": 30,
    "k0": 60,
    "bm25_weight": 1.0,
    "vector_weight": 1.0,
    "expand": False,
}


def _catalog() -> list[dict]:
    return [
        {"chunk_id": f"{paper}_c{i:02d}", "paper_id": paper, "text": f"{paper} passage {i} body"}
        for paper in PAPERS
        for i in range(10)
    ]


def _development() -> list[dict]:
    return [
        {
            "query_id": "q001",
            "question": "Which rank does the adapter use for attention projections?",
            "relevant_chunk_ids": ["paper_a_c00"],
        },
        {"query_id": "q002", "question": "Unanswerable placeholder question here", "relevant_chunk_ids": []},
    ]


def _payload(catalog: list[dict], development_sha: str) -> dict:
    questions = []
    for i in range(32):
        paper = PAPERS[i % 4]
        questions.append(
            {
                "query_id": f"h{i + 1:03d}",
                "question": f"word{i}x word{i}y word{i}z word{i}w concept",
                "relevant_chunk_ids": [f"{paper}_c{i % 10:02d}"],
                "source_paper_ids": [paper],
                "annotator_id": "ann_1",
                "relevance_note": "Passage states the answer directly.",
            }
        )
    second = {q["query_id"]: list(q["relevant_chunk_ids"]) for q in questions[:7]}
    second["h001"] = ["paper_a_c00", "paper_a_c01"]
    return {
        "dataset_id": "research_heldout_v1",
        "split": "held_out",
        "protocol_version": "heldout-v1",
        "catalog_path": "datasets/research/chunk_catalog.jsonl",
        "catalog_corpus_sha256": corpus_sha256(catalog),
        "development_dataset_sha256": development_sha,
        "provenance": {
            "annotators": [
                {"annotator_id": "ann_1", "role": "primary"},
                {"annotator_id": "ann_2", "role": "second"},
            ],
            "label_source": "human",
            "labelled_at": "2026-10-21",
            "labelled_before_any_retrieval_run": True,
            "used_arc_retrieval_while_labelling": False,
            "saw_development_questions": False,
            "method": "Read each paper in full and wrote questions from the text.",
            "guideline_version": "heldout-v1",
        },
        "second_labels": {
            "annotator_id": "ann_2",
            "labels": second,
            "adjudicated": True,
            "adjudication_note": "h001 kept the primary label after discussion.",
        },
        "questions": questions,
    }


def _validate(payload: dict, catalog=None, development=None, dev_sha="0" * 64):
    catalog = catalog or _catalog()
    return validate_heldout(
        payload,
        catalog=catalog,
        catalog_corpus_sha256=corpus_sha256(catalog),
        development=development if development is not None else _development(),
        development_sha256=dev_sha,
    )


def _valid() -> dict:
    return _payload(_catalog(), "0" * 64)


def test_valid_heldout_file_passes_and_agreement_is_computed():
    outcome = _validate(_valid())
    assert outcome["ok"], outcome["errors"]
    agreement = outcome["agreement"]
    assert agreement["double_labelled"] == 7
    assert agreement["per_query"]["h001"] == {"jaccard": 0.5, "exact": False}
    assert agreement["mean_jaccard"] == pytest.approx((6 + 0.5) / 7)
    assert agreement["exact_set_agreement"] == pytest.approx(6 / 7)


@pytest.mark.parametrize(
    "path, value",
    [
        (("provenance", "label_source"), "model"),
        (("provenance", "labelled_before_any_retrieval_run"), False),
        (("provenance", "used_arc_retrieval_while_labelling"), True),
        (("split",), "development"),
        (("dataset_id",), "research_eval"),
    ],
)
def test_schema_rejects_model_labels_tuning_contact_and_wrong_split(path, value):
    payload = _valid()
    target = payload
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    outcome = _validate(payload)
    assert not outcome["ok"]
    assert outcome["errors"][0].startswith("schema:")


def test_labels_outside_the_catalog_are_rejected():
    payload = _valid()
    payload["questions"][3]["relevant_chunk_ids"] = ["paper_d_c99"]
    payload["second_labels"]["labels"]["h002"] = ["missing_chunk"]
    errors = _validate(payload)["errors"]
    assert any(e.startswith("h004: labels not in catalog") for e in errors)
    assert any(e.startswith("agreement: h002 second labels not in catalog") for e in errors)


def test_labels_must_come_from_the_declared_source_papers():
    payload = _valid()
    payload["questions"][0]["relevant_chunk_ids"] = ["paper_b_c00"]
    errors = _validate(payload)["errors"]
    assert "h001: labelled chunks come from papers outside source_paper_ids" in errors


def test_development_id_and_near_duplicate_leakage_are_rejected():
    payload = _valid()
    payload["questions"][0]["query_id"] = "q001"
    errors = _validate(payload)["errors"]
    assert errors and errors[0].startswith("schema:")

    payload = _valid()
    payload["questions"][1]["question"] = "Which rank does the adapter use for its attention projections?"
    errors = _validate(payload)["errors"]
    assert any(e.startswith("h002: near-duplicate of development q001") for e in errors)


def test_same_labels_with_similar_wording_is_rejected():
    payload = _valid()
    payload["questions"][0]["question"] = "What adapter rank is chosen for the attention layers?"
    payload["questions"][0]["relevant_chunk_ids"] = ["paper_a_c00"]
    errors = _validate(payload)["errors"]
    assert any(e.startswith("h001: same labels and similar wording as development q001") for e in errors)


def test_duplicates_inside_the_heldout_set_are_rejected():
    payload = _valid()
    payload["questions"][5]["question"] = payload["questions"][4]["question"]
    payload["questions"][6]["query_id"] = "h001"
    errors = _validate(payload)["errors"]
    assert any(e.startswith("h006: near-duplicate of held-out h005") for e in errors)
    assert "h001: duplicate query id" in errors


def test_changed_catalog_or_development_file_is_rejected():
    payload = _valid()
    catalog = _catalog()
    catalog[0] = {**catalog[0], "text": "edited"}
    errors = _validate(payload, catalog=catalog)["errors"]
    assert "catalog: corpus fingerprint differs from the frozen catalog" in errors
    errors = _validate(payload, dev_sha="1" * 64)["errors"]
    assert "development: development file changed or was not the recorded version" in errors


def test_size_coverage_and_double_labelling_minimums():
    payload = _valid()
    payload["questions"] = [q for q in payload["questions"] if q["source_paper_ids"] != ["paper_d"]]
    payload["second_labels"]["labels"] = {"h001": ["paper_a_c00"]}
    payload["second_labels"]["adjudicated"] = False
    errors = _validate(payload)["errors"]
    assert "size: 24 questions, protocol needs at least 30" in errors
    assert "coverage: paper_d has 0 questions, needs 5" in errors
    assert "agreement: 1 double-labelled queries, protocol needs 6" in errors
    assert "agreement: disagreements were not adjudicated before evaluation" in errors


def test_second_annotator_must_be_independent_of_primary():
    payload = _valid()
    payload["second_labels"]["annotator_id"] = "ann_1"
    errors = _validate(payload)["errors"]
    assert "agreement: second annotator is not listed with role second" in errors
    assert "agreement: second annotator also wrote primary labels" in errors


def test_labels_fingerprint_changes_with_any_label_or_question_edit():
    questions = _valid()["questions"]
    base = labels_sha256(questions)
    assert labels_sha256(list(reversed(questions))) == base
    edited = copy.deepcopy(questions)
    edited[0]["relevant_chunk_ids"] = ["paper_a_c01"]
    assert labels_sha256(edited) != base
    edited = copy.deepcopy(questions)
    edited[0]["question"] += "?"
    assert labels_sha256(edited) != base


def test_preregistration_locks_configuration_ks_and_labels(tmp_path):
    configurations = mode_configurations(PRODUCTION)
    assert configurations["hybrid_rrf_rerank"] == {
        "pre_fusion_k": 30,
        "k0": 60,
        "bm25_weight": 1.0,
        "vector_weight": 1.0,
        "expand": False,
        "candidate_k": 20,
    }
    fingerprint = labels_sha256(_valid()["questions"])
    prereg = build_preregistration(
        dataset_id="research_heldout_v1",
        labels_fingerprint=fingerprint,
        catalog_corpus_sha256="c" * 64,
        configurations=configurations,
        created_at="2026-10-21T00:00:00+00:00",
    )
    kwargs = dict(
        dataset_id="research_heldout_v1",
        labels_fingerprint=fingerprint,
        catalog_corpus_sha256="c" * 64,
        configurations=configurations,
    )
    assert check_preregistration(prereg, **kwargs) == []

    tuned = mode_configurations({**PRODUCTION, "k0": 10})
    assert check_preregistration(prereg, **{**kwargs, "configurations": tuned}) == ["configuration_sha256"]
    assert check_preregistration(prereg, **{**kwargs, "labels_fingerprint": "d" * 64}) == ["labels_sha256"]
    assert check_preregistration({**prereg, "ks": [5, 20]}, **kwargs) == ["ks"]

    first = consumed_result_path(tmp_path, "research_heldout_v1", fingerprint)
    assert first == consumed_result_path(tmp_path, "research_heldout_v1", fingerprint)
    assert first.name == f"heldout_research_heldout_v1_{fingerprint[:12]}.json"


def _stub(order: dict[str, list[str]]):
    calls: list[tuple[str, int]] = []

    def retrieve(question: str, top_k: int):
        calls.append((question, top_k))
        return [{"chunk_id": c} for c in order[question]]

    return retrieve, calls


def test_all_four_modes_use_the_same_queries_ks_and_aggregation():
    questions = [
        {"query_id": "h001", "question": "one", "relevant_chunk_ids": ["a"]},
        {"query_id": "h002", "question": "two", "relevant_chunk_ids": ["b", "c"]},
        {"query_id": "h003", "question": "three", "relevant_chunk_ids": []},
    ]
    stubs = {}
    calls = {}
    for mode in MODES:
        stubs[mode], calls[mode] = _stub({"one": ["x", "a"], "two": ["b", "y", "z", "w", "v", "c"]})

    def failing(question: str, top_k: int):
        raise RuntimeError("index offline")

    stubs["vector"] = failing
    report = evaluate_modes(questions, stubs, split="held_out")

    assert report["held_out"] is True
    assert report["generalization"] is False
    assert report["statistical_significance"] is None
    assert report["ks"] == list(KS)
    assert report["labelled_query_ids"] == ["h001", "h002"]
    assert report["excluded_query_ids"] == ["h003"]
    for mode in ("bm25", "hybrid_rrf", "hybrid_rrf_rerank"):
        assert calls[mode] == [("one", RETRIEVE_TOP_K), ("two", RETRIEVE_TOP_K)]
        k5 = report["modes"][mode]["summary"]["k5"]
        assert k5["n_scored"] == 2
        assert k5["mean_recall@5"] == pytest.approx((1.0 + 0.5) / 2)
        assert k5["mrr"] == pytest.approx((0.5 + 1.0) / 2)
        assert report["modes"][mode]["summary"]["k10"]["mean_recall@10"] == pytest.approx(1.0)
    vector = report["modes"]["vector"]
    assert vector["failures"] == 2
    assert vector["summary"]["k5"]["n_scored"] == 2
    assert vector["summary"]["k5"]["mean_recall@5"] == 0.0
    assert [row["error"] for row in vector["per_query"]] == ["RuntimeError", "RuntimeError"]


def test_missing_mode_is_refused():
    stubs = {mode: (lambda q, k: []) for mode in MODES if mode != "vector"}
    with pytest.raises(ValueError):
        evaluate_modes([], stubs, split="development")


def test_development_report_is_never_labelled_held_out():
    stubs = {mode: (lambda q, k: [{"chunk_id": "a"}]) for mode in MODES}
    report = evaluate_modes(
        [{"query_id": "q001", "question": "x", "relevant_chunk_ids": ["a"]}], stubs, split="development"
    )
    assert report["split"] == "development"
    assert report["held_out"] is False


def test_real_development_file_is_unchanged_and_cannot_pass_as_heldout():
    assert hashlib.sha256(DEV_PATH.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == DEV_SHA256
    development = json.loads(DEV_PATH.read_text(encoding="utf-8-sig"))
    catalog = _catalog()

    paraphrase = _payload(catalog, DEV_SHA256)
    labelled = [row for row in development if row.get("relevant_chunk_ids")]
    copied = labelled[0]
    paraphrase["questions"][0]["question"] = copied["question"]
    errors = _validate(paraphrase, catalog=catalog, development=development, dev_sha=DEV_SHA256)["errors"]
    assert any(e.startswith(f"h001: near-duplicate of development {copied['query_id']}") for e in errors)


def test_similarity_ignores_case_punctuation_and_stopwords():
    assert question_similarity("What is LoRA's rank?", "what IS lora s rank") == 1.0
    assert question_similarity("alpha beta", "gamma delta") == 0.0
