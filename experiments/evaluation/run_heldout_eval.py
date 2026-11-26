"""Held-out retrieval protocol runner (``heldout-v1``).

Subcommands:

- ``development``: scores the four modes on ``research_eval.json``. That file
  selected the production settings, so the report says ``held_out: false``.
- ``validate --dataset PATH``: schema, provenance, agreement, and leakage
  checks only. No retrieval runs.
- ``preregister --dataset PATH``: writes the locked configuration for a valid
  held-out file. No retrieval runs.
- ``heldout --dataset PATH --prereg PATH``: one locked run. It refuses when the
  file is invalid, the preregistration differs, or a result already exists for
  these labels.

Models load from the local cache with the Hugging Face hub offline.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from agents.corpus_identity import corpus_sha256
from config.settings import production_retrieval_kwargs
from evaluation.heldout import (
    MODES,
    build_preregistration,
    check_preregistration,
    consumed_result_path,
    evaluate_modes,
    mode_configurations,
    validate_heldout,
)

EVAL_PATH = ROOT / "datasets" / "research" / "research_eval.json"
CATALOG_PATH = ROOT / "datasets" / "research" / "chunk_catalog.jsonl"
RESULTS_DIR = ROOT / "experiments" / "evaluation" / "results"
DEV_OUT = RESULTS_DIR / "heldout_protocol_development.json"


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_catalog() -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in CATALOG_PATH.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    for row in rows:
        row.pop("embedding", None)
    return rows


def build_retrievers(chunks: list[dict[str, Any]], configurations: dict[str, dict[str, Any]]):
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ[key] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    from config.settings import RetrievalSettings
    from embeddings.encoder import EmbeddingModel
    from retrieval.facade import RetrievalFacade
    from retrieval.hybrid_search import HybridSearch
    from retrieval.keyword_search import KeywordSearch
    from retrieval.reranker import ResearchReranker
    from retrieval.vector_search import MODEL_NAME, VectorSearch

    settings = RetrievalSettings()
    encoder = EmbeddingModel(MODEL_NAME)
    encoder._model.to(settings.reranker_device)
    vector = VectorSearch(encoder=encoder)
    vector.add_chunks(chunks)
    keyword = KeywordSearch(chunks)
    reranker = ResearchReranker(model_name=settings.reranker_model, device=settings.reranker_device)
    hybrid = HybridSearch(vector=vector, keyword=keyword, reranker=reranker)
    facade = RetrievalFacade(hybrid=hybrid, reranker=reranker, model_name=settings.embedding_model)
    models = {
        "embedding_model": settings.embedding_model,
        "reranker_model": settings.reranker_model,
        "device": settings.reranker_device,
    }
    return {mode: facade.as_retriever(mode, **configurations[mode]) for mode in MODES}, models


def identity(chunks: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "development_dataset_sha256": file_sha256(EVAL_PATH),
        "catalog_file_sha256": file_sha256(CATALOG_PATH),
        "catalog_corpus_sha256": corpus_sha256(chunks),
        "catalog_chunks": len(chunks),
    }


def validated(dataset_path: Path, chunks: list[dict[str, Any]]) -> dict[str, Any]:
    ids = identity(chunks)
    outcome = validate_heldout(
        load_json(dataset_path),
        catalog=chunks,
        catalog_corpus_sha256=ids["catalog_corpus_sha256"],
        development=load_json(EVAL_PATH),
        development_sha256=ids["development_dataset_sha256"],
    )
    if not outcome["ok"]:
        for error in outcome["errors"]:
            print(f"invalid: {error}")
        raise SystemExit(1)
    return outcome


def write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def print_summary(report: dict[str, Any]) -> None:
    for mode in MODES:
        row = report["modes"][mode]
        k5, k10 = row["summary"]["k5"], row["summary"]["k10"]
        print(
            f"{report['split']} {mode}: recall@5={k5['mean_recall@5']:.4f} ndcg@5={k5['mean_ndcg@5']:.4f} "
            f"recall@10={k10['mean_recall@10']:.4f} ndcg@10={k10['mean_ndcg@10']:.4f} "
            f"mrr={k10['mrr']:.4f} scored={k10['n_scored']} failures={row['failures']}"
        )


def run_development() -> None:
    chunks = load_catalog()
    configurations = mode_configurations(production_retrieval_kwargs())
    retrievers, models = build_retrievers(chunks, configurations)
    report = evaluate_modes(load_json(EVAL_PATH), retrievers, split="development")
    report.update(
        {
            "protocol_version": "heldout-v1",
            "measurement": "development_set_four_mode_comparison",
            "note": "research_eval.json selected the production settings; these numbers are development results.",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "configurations": configurations,
            "models": models,
            **identity(chunks),
        }
    )
    write(DEV_OUT, report)
    print_summary(report)


def run_validate(dataset_path: Path) -> None:
    outcome = validated(dataset_path, load_catalog())
    agreement = outcome["agreement"]
    print(
        f"valid labels_sha256={outcome['labels_sha256']} double_labelled={agreement['double_labelled']} "
        f"mean_jaccard={agreement['mean_jaccard']:.4f} exact={agreement['exact_set_agreement']:.4f}"
    )


def run_preregister(dataset_path: Path, out: Path) -> None:
    chunks = load_catalog()
    outcome = validated(dataset_path, chunks)
    if out.exists():
        raise SystemExit("preregistration already exists; it is not overwritten")
    prereg = build_preregistration(
        dataset_id=outcome["dataset"].dataset_id,
        labels_fingerprint=outcome["labels_sha256"],
        catalog_corpus_sha256=corpus_sha256(chunks),
        configurations=mode_configurations(production_retrieval_kwargs()),
        created_at=datetime.now(timezone.utc).isoformat(),
    )
    write(out, prereg)
    print(f"preregistered {out}")


def run_heldout(dataset_path: Path, prereg_path: Path) -> None:
    chunks = load_catalog()
    outcome = validated(dataset_path, chunks)
    dataset = outcome["dataset"]
    configurations = mode_configurations(production_retrieval_kwargs())
    mismatches = check_preregistration(
        load_json(prereg_path),
        dataset_id=dataset.dataset_id,
        labels_fingerprint=outcome["labels_sha256"],
        catalog_corpus_sha256=corpus_sha256(chunks),
        configurations=configurations,
    )
    if mismatches:
        raise SystemExit(f"preregistration mismatch: {mismatches}")
    out = consumed_result_path(RESULTS_DIR, dataset.dataset_id, outcome["labels_sha256"])
    if out.exists():
        raise SystemExit("held-out set already consumed; write and label a new set for another run")
    retrievers, models = build_retrievers(chunks, configurations)
    questions = [q.model_dump() for q in dataset.questions]
    report = evaluate_modes(questions, retrievers, split="held_out")
    report.update(
        {
            "protocol_version": "heldout-v1",
            "dataset_id": dataset.dataset_id,
            "labels_sha256": outcome["labels_sha256"],
            "preregistration_sha256": file_sha256(prereg_path),
            "provenance": dataset.provenance.model_dump(),
            "agreement": outcome["agreement"],
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "configurations": configurations,
            "models": models,
            **identity(chunks),
        }
    )
    write(out, report)
    print_summary(report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("development")
    for name in ("validate", "preregister", "heldout"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--dataset", type=Path, required=True)
        if name == "preregister":
            cmd.add_argument("--out", type=Path, required=True)
        if name == "heldout":
            cmd.add_argument("--prereg", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "development":
        run_development()
    elif args.command == "validate":
        run_validate(args.dataset)
    elif args.command == "preregister":
        run_preregister(args.dataset, args.out)
    else:
        run_heldout(args.dataset, args.prereg)


if __name__ == "__main__":
    main()
