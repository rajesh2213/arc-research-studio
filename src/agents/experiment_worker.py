"""Fixed experiment worker.

The supervisor starts this module in a child process. The request is JSON.
This module does not accept callables, shell commands, or dynamic imports.
It loads the registered chunk catalog and retrieves with ``RetrievalFacade``.
Model files are read from the local cache. This process does not download them.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from agents.corpus_identity import (
    CORPUS_POLICIES,
    DEFAULT_CORPUS_POLICY,
    canonical_records,
    corpus_sha256,
)
from agents.experiment_registry import METHODS, dataset_catalog
from agents.research_schemas import ExperimentSpec, MethodConfig
from evaluation.retrieval_metrics import summarize_retrieval_metrics

_PROTOCOL = "arc.experiment.worker"
_VERSION = "1"
_CONTROLS = {"run", "sleep", "crash", "malformed", "spawn", "escape", "environment", "modes"}
_DENSE_INDEX_LIMIT = 16
_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
_SAFE_ERRORS = frozenset(
    {
        "Experiment execution failed",
        "Retrieval index is unavailable",
        "Retrieval model is unavailable",
        "Corpus policy is invalid",
    }
)
_STDERR_TOKEN = "worker-stderr-token"
_NO_WINDOW = 0x08000000


class WorkerOutput(BaseModel):
    """What the worker may write. The supervisor rebuilds the public result."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["completed", "validation_failed", "execution_failed", "incomplete"]
    failure_category: Literal["validation", "execution", "incomplete"] | None = None
    error: str | None = None
    metrics: dict[str, Any] | None = None
    retrieved_ids: dict[str, list[dict[str, Any]]] | None = None
    environment_names: list[str] | None = None
    child_pids: list[int] = Field(default_factory=list)
    spawn_accepted: int | None = None
    retrieval_configuration: dict[str, Any] | None = None


def main(argv: list[str] | None = None) -> int:
    """Read one request from the workspace and write one result file."""
    args = list(sys.argv if argv is None else argv)
    if len(args) != 4:
        return 2
    workspace = Path(args[1])
    try:
        request_path = _contained(workspace, args[2])
        result_path = _contained(workspace, args[3])
        payload = json.loads(request_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or payload.get("protocol") != _PROTOCOL:
            raise ValueError("Experiment specification is invalid")
        if payload.get("version") != _VERSION:
            raise ValueError("Experiment specification is invalid")
        control = payload.get("control")
        if control not in _CONTROLS:
            raise ValueError("Experiment specification is invalid")
        if control == "crash":
            sys.stderr.write(_STDERR_TOKEN + "\n")
            raise RuntimeError(_STDERR_TOKEN)
        if control == "malformed":
            result_path.write_text("{", encoding="utf-8")
            return 0
        if control == "environment":
            _place(result_path, _output(
                status="execution_failed",
                failure_category="execution",
                error="Experiment execution failed",
                environment_names=sorted(os.environ),
            ))
            return 0
        if control == "escape":
            _contained(workspace, str(payload.get("escape_path") or ""))
            _place(result_path, _output(
                status="execution_failed",
                failure_category="execution",
                error="Experiment execution failed",
            ))
            return 0
        if control in {"sleep", "spawn"}:
            attempts = _attempts(payload.get("spawn_attempts"))
            pids = _spawn_sleepers(attempts)
            marker = _contained(workspace, "child.pid")
            marker.write_text(" ".join(str(pid) for pid in pids), encoding="utf-8")
            if control == "sleep":
                time.sleep(_delay(payload.get("delay_seconds")))
            _place(result_path, _output(
                status="execution_failed",
                failure_category="execution",
                error="Experiment execution failed",
                child_pids=pids,
                spawn_accepted=len(pids),
            ))
            return 0
        spec = ExperimentSpec.model_validate(payload.get("spec"))
        dataset = _dataset(payload.get("dataset"))
        corpus_policy = _corpus_policy(payload.get("corpus_policy", DEFAULT_CORPUS_POLICY))
        if control == "modes":
            body = _score_modes(spec, dataset, corpus_policy=corpus_policy)
        else:
            body = _score(spec, dataset, corpus_policy=corpus_policy)
        _place(result_path, body)
        return 0
    except Exception as exc:
        message = exc.args[0] if exc.args and isinstance(exc.args[0], str) else ""
        if message not in _SAFE_ERRORS:
            message = "Experiment execution failed"
        try:
            result_path = _contained(workspace, args[3])
            _place(result_path, _output(
                status="execution_failed",
                failure_category="execution",
                error=message,
            ))
        except (OSError, UnicodeError, TypeError, ValueError):
            return 2
        return 0


def _corpus_policy(value: Any) -> str:
    if value not in CORPUS_POLICIES:
        raise ValueError("Corpus policy is invalid")
    return str(value)


def _score(
    spec: ExperimentSpec,
    dataset: list[dict[str, Any]],
    *,
    corpus_policy: str,
) -> WorkerOutput:
    roles = (("baseline", spec.baseline), ("candidate", spec.candidate))
    labelled = [
        item
        for item in dataset
        if {str(chunk_id) for chunk_id in item.get("relevant_chunk_ids") or []}
    ]
    if not labelled:
        return _output(
            status="incomplete",
            failure_category="incomplete",
            error="Experiment did not score every query",
        )
    facade, configuration = _facade(
        spec,
        labelled,
        [method for _, method in roles],
        corpus_policy=corpus_policy,
    )
    pairs: dict[str, list[tuple[list[str], set[str]]]] = {role: [] for role, _ in roles}
    retrieved: dict[str, list[dict[str, list[str]]]] = {role: [] for role, _ in roles}
    for item in dataset:
        relevant = {str(chunk_id) for chunk_id in item.get("relevant_chunk_ids") or []}
        if not relevant:
            continue
        query_id = str(item["query_id"])
        question = str(item["question"])
        for role, method in roles:
            ids = _hit_ids(facade, method, question)
            pairs[role].append((ids, relevant))
            retrieved[role].append({"query_id": query_id, "chunk_ids": ids})
    if not all(pairs[role] for role, _ in roles):
        return _output(
            status="incomplete",
            failure_category="incomplete",
            error="Experiment did not score every query",
            retrieval_configuration=configuration,
        )
    metrics: dict[str, Any] = {}
    for role, method in roles:
        k = int(method.parameters["final_k"])
        summary = summarize_retrieval_metrics(pairs[role], k=k)
        metrics[role] = {name: _metric_value(name, summary, k) for name in spec.metrics}
    return _output(
        status="completed",
        metrics=metrics,
        retrieved_ids=retrieved,
        retrieval_configuration=configuration,
    )


def _score_modes(
    spec: ExperimentSpec,
    dataset: list[dict[str, Any]],
    *,
    corpus_policy: str,
) -> WorkerOutput:
    """Retrieve once with every registered method. One query keeps the run bounded."""
    labelled = [
        item
        for item in dataset
        if {str(chunk_id) for chunk_id in item.get("relevant_chunk_ids") or []}
    ]
    if not labelled:
        raise ValueError("Experiment execution failed")
    item = labelled[0]
    methods = [_mode_config(name) for name in ("bm25", "vector", "hybrid_rrf", "hybrid_rrf_rerank")]
    facade, configuration = _facade(spec, [item], methods, corpus_policy=corpus_policy)
    retrieved = {
        method.name: [
            {
                "query_id": str(item["query_id"]),
                "chunk_ids": _hit_ids(facade, method, str(item["question"])),
            }
        ]
        for method in methods
    }
    configuration["modes"] = [method.name for method in methods]
    return _output(
        status="completed",
        retrieved_ids=retrieved,
        retrieval_configuration=configuration,
    )


def _mode_config(name: str) -> MethodConfig:
    parameters: dict[str, Any] = {"final_k": 5}
    if name != "bm25":
        parameters.update(
            {
                "pre_fusion_k": 10,
                "k0": 60,
                "bm25_weight": 1.0,
                "vector_weight": 1.0,
                "expand": False,
            }
        )
    if name == "hybrid_rrf_rerank":
        parameters["rerank_pool"] = 8
    return MethodConfig.model_validate({"name": name, "parameters": parameters})


def _facade(
    spec: ExperimentSpec,
    dataset: list[dict[str, Any]],
    methods: list[MethodConfig],
    *,
    corpus_policy: str = DEFAULT_CORPUS_POLICY,
) -> tuple[Any, dict[str, Any]]:
    from retrieval.facade import RetrievalFacade
    from retrieval.keyword_search import KeywordSearch

    needs_model = any(method.name != "bm25" for method in methods)
    chunks = _index_chunks(spec.dataset_id, dataset, corpus_policy=corpus_policy)
    configuration: dict[str, Any] = {
        "dataset_id": spec.dataset_id,
        "split": spec.split,
        "catalog": dataset_catalog(spec.dataset_id),
        "indexed_chunks": len(chunks),
        "embedding_model": _EMBEDDING_MODEL if needs_model else None,
        "reranker_model": _RERANKER_MODEL if any(method.name == "hybrid_rrf_rerank" for method in methods) else None,
        "model_cache": "local-default" if needs_model and os.environ.get("HF_HOME") else None,
        "offline": True,
        "dense_index_limit": (
            _DENSE_INDEX_LIMIT if corpus_policy == "labelled_then_catalog_prefix" else None
        ),
        **_corpus_record(chunks, corpus_policy=corpus_policy),
    }
    try:
        if needs_model:
            from retrieval.reranker import ResearchReranker
            from retrieval.vector_search import VectorSearch

            facade = RetrievalFacade(
                keyword=KeywordSearch(),
                vector=VectorSearch(),
                reranker=ResearchReranker() if configuration["reranker_model"] else None,
            )
            facade.add_chunks(chunks)
        else:
            facade = RetrievalFacade(keyword=KeywordSearch(chunks))
    except Exception:
        raise ValueError("Retrieval model is unavailable") from None
    return facade, configuration


def _index_chunks(
    dataset_id: str,
    dataset: list[dict[str, Any]],
    *,
    corpus_policy: str,
) -> list[dict[str, str]]:
    """Select the one chunk list every method in the run searches.

    ``full_catalog`` is the catalog after blank lines and duplicate ids are
    removed. ``labelled_then_catalog_prefix`` keeps labelled ids, then catalog
    order, and stops at 16 chunks. A labelled id missing from the catalog fails
    closed for either policy.
    """
    if corpus_policy not in CORPUS_POLICIES:
        raise ValueError("Corpus policy is invalid")
    catalog = _catalog(dataset_id)
    by_id = {row["chunk_id"]: row for row in catalog}
    required: list[str] = []
    for item in dataset:
        for chunk_id in item.get("relevant_chunk_ids") or []:
            text = str(chunk_id)
            if text not in by_id:
                raise ValueError("Retrieval index is unavailable")
            if text not in required:
                required.append(text)
    if corpus_policy == DEFAULT_CORPUS_POLICY:
        return catalog
    chosen = list(required)
    for row in catalog:
        if len(chosen) >= _DENSE_INDEX_LIMIT:
            break
        if row["chunk_id"] not in chosen:
            chosen.append(row["chunk_id"])
    if len(required) > _DENSE_INDEX_LIMIT:
        chosen = required
    return [by_id[chunk_id] for chunk_id in chosen]


def _dataset_root() -> Path:
    """Use the repository root unless the container supplies a dataset mount."""
    override = os.environ.get("ARC_DATASET_ROOT")
    if not override:
        return Path(__file__).resolve().parents[2]
    root = Path(override)
    if not root.is_absolute() or root.is_symlink():
        raise ValueError("Retrieval index is unavailable")
    try:
        resolved = root.resolve()
    except OSError as exc:
        raise ValueError("Retrieval index is unavailable") from exc
    if not resolved.is_dir() or resolved.is_symlink():
        raise ValueError("Retrieval index is unavailable")
    return resolved


def _catalog(dataset_id: str) -> list[dict[str, str]]:
    relative = dataset_catalog(dataset_id)
    path = _contained(_dataset_root(), relative)
    if not path.is_file() or path.is_symlink():
        raise ValueError("Retrieval index is unavailable")
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError):
        raise ValueError("Retrieval index is unavailable") from None
    return _rows_from_lines(lines)


def _rows_from_lines(lines: list[str]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    seen: set[str] = set()
    for line in lines:
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            raise ValueError("Retrieval index is unavailable") from None
        chunk_id = item.get("chunk_id") if isinstance(item, dict) else None
        text = item.get("text") if isinstance(item, dict) else None
        if not isinstance(chunk_id, str) or not isinstance(text, str) or not text.strip():
            raise ValueError("Retrieval index is unavailable")
        if chunk_id in seen:
            continue
        seen.add(chunk_id)
        rows.append({"chunk_id": chunk_id, "text": text})
    if not rows:
        raise ValueError("Retrieval index is unavailable")
    return rows


def _corpus_record(chunks: list[dict[str, str]], *, corpus_policy: str) -> dict[str, Any]:
    """Describe the one chunk set every method in this run searches.

    ``corpus_sha256`` is the order-independent digest of chunk id and text.
    ``indexed_chunk_ids`` stays in index order.
    """
    records = canonical_records(
        [{"chunk_id": row["chunk_id"], "text": row["text"]} for row in chunks]
    )
    return {
        "corpus_policy": corpus_policy,
        "indexed_chunk_ids": [row["chunk_id"] for row in chunks],
        "corpus_records": records,
        "corpus_sha256": corpus_sha256(records),
    }


def _hit_ids(facade: Any, method: MethodConfig, question: str) -> list[str]:
    if method.name not in METHODS:
        raise ValueError("Experiment execution failed")
    parameters = method.parameters
    final_k = int(parameters["final_k"])
    try:
        if method.name == "bm25":
            hits = facade.retrieve(question, top_k=final_k, mode="bm25")
        else:
            shared = {
                "k0": int(parameters["k0"]),
                "bm25_weight": float(parameters["bm25_weight"]),
                "vector_weight": float(parameters["vector_weight"]),
                "expand": bool(parameters["expand"]),
                "pre_fusion_k": int(parameters["pre_fusion_k"]),
            }
            if method.name == "vector":
                hits = facade.retrieve(question, top_k=final_k, mode="vector")
            elif method.name == "hybrid_rrf":
                hits = facade.retrieve(question, top_k=final_k, mode="hybrid_rrf", **shared)
            else:
                hits = facade.retrieve(
                    question,
                    top_k=final_k,
                    mode="hybrid_rrf_rerank",
                    candidate_k=int(parameters["rerank_pool"]),
                    **shared,
                )
    except Exception:
        raise ValueError("Experiment execution failed") from None
    if not isinstance(hits, list):
        raise ValueError("Experiment execution failed")
    return [
        str(hit.get("chunk_id"))
        for hit in hits
        if isinstance(hit, dict) and hit.get("chunk_id")
    ]


def _dataset(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list) or not value:
        raise ValueError("Dataset is empty")
    for item in value:
        if not isinstance(item, dict) or "query_id" not in item or "question" not in item:
            raise ValueError("Dataset row is invalid")
    return value


def _spawn_sleepers(attempts: int) -> list[int]:
    pids: list[int] = []
    for _ in range(attempts):
        try:
            launched: dict[str, Any] = {
                "stdin": subprocess.DEVNULL,
                "stdout": subprocess.DEVNULL,
                "stderr": subprocess.DEVNULL,
            }
            if os.name == "nt":
                launched["creationflags"] = _NO_WINDOW
            proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], **launched)
        except OSError:
            break
        pids.append(proc.pid)
    return pids


def _attempts(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 8:
        raise ValueError("Experiment limit is invalid")
    return value


def _delay(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= float(value) <= 60:
        raise ValueError("Experiment limit is invalid")
    return float(value)


def _output(**kwargs: Any) -> WorkerOutput:
    return WorkerOutput.model_validate(kwargs)


def _place(path: Path, body: WorkerOutput) -> None:
    encoded = json.dumps(body.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"
    temporary = _contained(path.parent, ".result.json.tmp")
    temporary.write_text(encoded, encoding="utf-8")
    os.replace(temporary, path)


def _contained(root: Path, relative: str) -> Path:
    if not isinstance(relative, str) or not relative.strip():
        raise ValueError("Invalid output path")
    parts = Path(relative).parts
    if Path(relative).is_absolute() or ".." in parts or relative.startswith(("/", "\\")):
        raise ValueError("Invalid output path")
    base = Path(root).resolve()
    if base.is_symlink():
        raise ValueError("Invalid output path")
    candidate = base.joinpath(*parts)
    if candidate.is_symlink():
        raise ValueError("Invalid output path")
    resolved = candidate.resolve()
    if not resolved.is_relative_to(base):
        raise ValueError("Invalid output path")
    return resolved


def _metric_value(name: str, summary: dict[str, Any], k: int) -> Any:
    if name == "recall_at_k":
        return summary[f"mean_recall@{k}"]
    if name == "precision_at_k":
        return summary[f"mean_precision@{k}"]
    if name == "hit_at_k":
        return summary[f"mean_hit@{k}"]
    if name == "ndcg_at_k":
        return summary[f"mean_ndcg@{k}"]
    if name == "reciprocal_rank":
        return summary["mrr"]
    raise ValueError("Unsupported metric")


if __name__ == "__main__":
    sys.exit(main())
