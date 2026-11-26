"""Prepare the W9 PEFT paper corpus inside a local workspace.

Copies the four primary PEFT PDFs into ``corpus/peft/``, indexes them through
``LocalCorpus``, and refreshes ``corpus/chunk_catalog.jsonl`` so
``retrieve_evidence`` can return attributable passages.

Source PDFs remain under ``datasets/research/pdfs/``. Workspace copies are for
local indexing only and must not be redistributed in public release artifacts.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from config.workspace import (
    Workspace,
    config_record,
    init_workspace,
    load_workspace,
    validate_config,
)
from ingestion.local_corpus import LocalCorpus
from permissions.policy import PermissionAuthorizer, PermissionPolicy

REPO_PAPERS_JSON = Path(__file__).resolve().parents[2] / "datasets" / "research" / "papers.json"
REPO_PDF_DIR = Path(__file__).resolve().parents[2] / "datasets" / "research" / "pdfs"
PEFT_REL_DIR = "corpus/peft"
CATALOG_REL = "corpus/chunk_catalog.jsonl"

# Stable catalog paper_ids used by the W9 benchmark and papers.json.
PEFT_PAPER_IDS = ("lora_2021", "QLoRA_2023", "AdaLoRA_2023", "DoRA_2024")


def load_paper_catalog(path: Path | None = None) -> list[dict[str, Any]]:
    catalog_path = path or REPO_PAPERS_JSON
    rows = json.loads(catalog_path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError("papers.json must be a list")
    return [row for row in rows if isinstance(row, dict)]


def peft_papers(catalog: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    rows = catalog if catalog is not None else load_paper_catalog()
    by_id = {str(row.get("id")): row for row in rows}
    missing = [paper_id for paper_id in PEFT_PAPER_IDS if paper_id not in by_id]
    if missing:
        raise ValueError(f"papers.json missing PEFT ids: {missing}")
    return [by_id[paper_id] for paper_id in PEFT_PAPER_IDS]


def verify_pdf_matches_catalog(paper: dict[str, Any], *, repo_root: Path | None = None) -> Path:
    """Return the repo PDF path after checking the catalog entry points at a real file."""
    root = repo_root or REPO_PAPERS_JSON.parents[2]
    rel = str(paper.get("pdf_path") or "")
    if not rel:
        raise ValueError(f"paper {paper.get('id')} has no pdf_path")
    path = (root / rel).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"PDF missing for {paper.get('id')}: {path}")
    # Basic identity: filename stem should match the paper family name.
    stem = path.stem.lower()
    paper_id = str(paper.get("id") or "").lower()
    title = str(paper.get("title") or "").lower()
    if "lora" in paper_id and "lora" not in stem and "lora" not in title:
        raise ValueError(f"PDF/catalog mismatch for {paper.get('id')}")
    return path


def _workspace_pdf_rel(paper: dict[str, Any]) -> str:
    src = Path(str(paper.get("pdf_path") or "")).name
    if not src:
        raise ValueError(f"paper {paper.get('id')} has no pdf filename")
    return f"{PEFT_REL_DIR}/{src}"


def stage_peft_pdfs(
    workspace: Workspace,
    papers: list[dict[str, Any]] | None = None,
    *,
    repo_root: Path | None = None,
) -> list[dict[str, Any]]:
    """Copy catalog PDFs into the workspace peft directory. Idempotent by content."""
    selected = papers if papers is not None else peft_papers()
    staged: list[dict[str, Any]] = []
    dest_dir = workspace.resolve(PEFT_REL_DIR)
    dest_dir.mkdir(parents=True, exist_ok=True)
    for paper in selected:
        source = verify_pdf_matches_catalog(paper, repo_root=repo_root)
        rel = _workspace_pdf_rel(paper)
        dest = workspace.resolve(rel)
        if not dest.is_file() or dest.read_bytes() != source.read_bytes():
            shutil.copy2(source, dest)
        staged.append(
            {
                "paper_id": paper["id"],
                "title": paper.get("title"),
                "arxiv_id": paper.get("arxiv_id"),
                "doi": paper.get("doi"),
                "source_pdf": str(source),
                "workspace_path": rel,
                "bytes": dest.stat().st_size,
            }
        )
    return staged


def ensure_peft_dataset_grants(workspace: Workspace) -> tuple[Workspace, list[str]]:
    """Add peft PDF dataset grants without altering budgets or credentials.

    Returns the (possibly reloaded) workspace and the merged dataset grant list.
    """
    config = workspace.config
    current = list(config.permissions.datasets)
    papers = peft_papers()
    needed = [_workspace_pdf_rel(paper) for paper in papers]
    # Keep existing grants; add peft paths.
    merged = list(dict.fromkeys([*current, *needed]))
    if merged == current:
        return workspace, merged
    payload = config_record(config)
    permissions = dict(payload.get("permissions") or {})
    permissions["datasets"] = merged
    payload["permissions"] = permissions
    # Preserve corpus catalog pointer used by retrieve_evidence.
    corpus = dict(payload.get("corpus") or {})
    corpus.setdefault("catalog", CATALOG_REL)
    payload["corpus"] = corpus
    validated = validate_config(payload)
    init_workspace(workspace.root, validated, overwrite=True)
    return load_workspace(workspace.root), merged


def index_peft_papers(
    workspace: Workspace,
    *,
    papers: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Register staged PEFT PDFs through LocalCorpus with catalog attribution."""
    selected = papers if papers is not None else peft_papers()
    workspace, _grants = ensure_peft_dataset_grants(workspace)
    authorizer = PermissionAuthorizer(PermissionPolicy(workspace.config))
    corpus = LocalCorpus(workspace, authorizer)
    results: list[dict[str, Any]] = []
    for paper in selected:
        rel = _workspace_pdf_rel(paper)
        authors = paper.get("authors") if isinstance(paper.get("authors"), list) else None
        recorded = corpus.register_document(
            rel,
            title=str(paper.get("title") or paper["id"]),
            authors=[str(a) for a in authors] if authors else None,
            published_at=str(paper["published_at"]) if isinstance(paper.get("published_at"), str) else None,
            licence={
                "name": "arXiv.org perpetual non-exclusive license",
                "terms": (
                    f"Local index of {paper.get('arxiv_id')} for workspace research only. "
                    "Do not redistribute PDF bytes in public release artifacts."
                ),
                "redistribution": "unknown",
            },
        )
        results.append(
            {
                "paper_id": paper["id"],
                "document_id": recorded.document_id,
                "workspace_path": rel,
                "outcome": recorded.outcome,
                "status": recorded.status,
                "chunk_count": recorded.chunk_count,
                "source_sha256": recorded.source_sha256,
                "error": recorded.error,
                "arxiv_id": paper.get("arxiv_id"),
                "doi": paper.get("doi"),
            }
        )
    return results


def _catalog_rows_from_corpus(
    corpus: LocalCorpus,
    *,
    paper_by_path: dict[str, dict[str, Any]],
    retain_existing: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen_chunk_ids: set[str] = set()
    for existing in retain_existing or []:
        chunk_id = existing.get("chunk_id")
        if isinstance(chunk_id, str) and chunk_id and chunk_id not in seen_chunk_ids:
            # Drop prior peft rows; keep unrelated notes.
            paper_id = str(existing.get("paper_id") or "")
            if paper_id in PEFT_PAPER_IDS:
                continue
            rows.append(existing)
            seen_chunk_ids.add(chunk_id)

    for prepared in corpus._prepared_chunks():
        source_path = str(prepared.get("source_path") or "")
        paper = paper_by_path.get(source_path)
        if paper is None:
            continue
        chunk_id = str(prepared["chunk_id"])
        if chunk_id in seen_chunk_ids:
            continue
        seen_chunk_ids.add(chunk_id)
        attribution = prepared.get("attribution") if isinstance(prepared.get("attribution"), dict) else {}
        rows.append(
            {
                "paper_id": paper["id"],
                "paper_title": paper.get("title") or attribution.get("title"),
                "chunk_id": chunk_id,
                "document_id": prepared.get("document_id"),
                "section": prepared.get("section"),
                "page_start": prepared.get("page_start"),
                "page_end": prepared.get("page_end"),
                "text": prepared.get("text"),
                "text_sha256": prepared.get("text_sha256"),
                "source_path": source_path,
                "source_sha256": prepared.get("source_sha256"),
                "arxiv_id": paper.get("arxiv_id"),
                "doi": paper.get("doi"),
                "authors": paper.get("authors"),
                "published_at": paper.get("published_at"),
                "source_url": paper.get("source_url"),
                "content_kind": "full_text",
                "origin": "peft_workspace_corpus",
                "token_count": len(str(prepared.get("text") or "").split()),
            }
        )
    return rows


def refresh_chunk_catalog(
    workspace: Workspace,
    *,
    papers: list[dict[str, Any]] | None = None,
    retain_non_peft: bool = True,
) -> dict[str, Any]:
    """Rewrite the workspace retrieval catalog from LocalCorpus PEFT chunks."""
    selected = papers if papers is not None else peft_papers()
    authorizer = PermissionAuthorizer(PermissionPolicy(workspace.config))
    corpus = LocalCorpus(workspace, authorizer)
    paper_by_path = {_workspace_pdf_rel(paper): paper for paper in selected}

    existing_rows: list[dict[str, Any]] = []
    catalog_path = workspace.resolve(CATALOG_REL)
    if retain_non_peft and catalog_path.is_file():
        for line in catalog_path.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if isinstance(row, dict):
                existing_rows.append(row)

    rows = _catalog_rows_from_corpus(
        corpus,
        paper_by_path=paper_by_path,
        retain_existing=existing_rows if retain_non_peft else None,
    )
    catalog_path.parent.mkdir(parents=True, exist_ok=True)
    with catalog_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    peft_chunks = [row for row in rows if row.get("paper_id") in PEFT_PAPER_IDS]
    return {
        "catalog_path": CATALOG_REL,
        "total_rows": len(rows),
        "peft_rows": len(peft_chunks),
        "papers_indexed": sorted({str(row.get("paper_id")) for row in peft_chunks}),
    }


def prepare_peft_workspace_corpus(
    workspace_root: Path | str,
    *,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """End-to-end PEFT corpus preparation for one workspace. Safe to re-run."""
    workspace = load_workspace(Path(workspace_root))
    papers = peft_papers()
    staged = stage_peft_pdfs(workspace, papers, repo_root=repo_root)
    workspace, grants = ensure_peft_dataset_grants(workspace)
    indexed = index_peft_papers(workspace, papers=papers)
    catalog = refresh_chunk_catalog(workspace, papers=papers, retain_non_peft=True)
    return {
        "workspace": str(Path(workspace_root)),
        "staged": staged,
        "dataset_grants": grants,
        "indexed": indexed,
        "catalog": catalog,
        "ok": all(item.get("status") == "indexed" for item in indexed)
        and catalog.get("peft_rows", 0) > 0
        and set(catalog.get("papers_indexed") or []) >= set(PEFT_PAPER_IDS),
    }
