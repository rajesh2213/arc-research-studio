"""File-backed local corpus for one workspace.

Users can register UTF-8 ``.txt`` and ``.md`` files and ``.pdf`` files that the
existing ``pypdf`` extractor can read. The index lives under
``<workspace>/.arc/corpus/documents/``. It does not open PostgreSQL and it does
not add a table to the workspace SQLite store: that store is schema version 2
and has no corpus or licence columns. Adding them would be a schema migration,
which stays blocked until ``ST-02`` is authorised.

Raw source bytes stay in the granted file. The index stores the source hash and
the extracted chunks it needs for lexical search. It does not copy the source
into the artifact store, because that store addresses bytes by run and this
registration is not a run.

Chunking is a deterministic character window. The transformer tokenizer in
``ingestion.chunker`` is not used, so indexing does not load or download a
model. Lexical search is the existing ``RetrievalFacade`` BM25 path
(``KeywordSearch``). Vector search is not started from here.

Licence and attribution are stored only when the caller supplies them. Missing
values stay unknown. This module does not decide that a document is public
domain. ``export_document`` includes chunk text only when redistribution is
``permitted``. When redistribution is ``restricted``, chunk text is not retained
in the private index either (hashes and identifiers remain). When redistribution
is ``unknown``, chunk text may be retained privately for local search only and
is never exported. Policy: ``docs/LT03_SOURCE_LICENSING_POLICY.md``. SQLite still
has no licence columns (``ST-02``). External scholarly search is ``LT-02``.
Every document this module registers has origin ``user_supplied``.

The fixed evaluation catalog used by experiment runs is unchanged.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from agents.corpus_identity import corpus_sha256
from config.workspace import Workspace, dataset_identifier
from permissions.policy import PermissionAuthorizer, PermissionDenied

INDEXING_VERSION = 1
SUPPORTED_SUFFIXES = (".txt", ".md", ".pdf")
MAX_SOURCE_BYTES = 32 * 1024 * 1024
_STRATEGY = "character_window"
_ORIGIN = "user_supplied"
_ID = re.compile(r"^doc-[0-9a-f]{64}\Z")
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}\Z")
_REDISTRIBUTION = frozenset({"unknown", "permitted", "restricted"})
_HEADINGS = frozenset(
    {
        "abstract",
        "introduction",
        "background",
        "related work",
        "related works",
        "method",
        "methods",
        "methodology",
        "experiments",
        "experimental setup",
        "results",
        "discussion",
        "limitations",
        "conclusion",
        "conclusions",
        "references",
    }
)
_MEDIA = {".txt": "text/plain", ".md": "text/markdown", ".pdf": "application/pdf"}
_NO_TEXT = "the document has no extractable text"
_EXTRACT_FAILED = "the document could not be extracted"
_NOT_UTF8 = "the file is not valid UTF-8"
_UNSUPPORTED = "supported documents are .txt, .md and .pdf"
_UNREADABLE = "the index record is unreadable"

ExtractPdf = Callable[[str | Path], dict[str, Any]]


class CorpusError(Exception):
    """The corpus operation did not complete. The message does not include source text."""


class CorpusPathError(CorpusError):
    """The path is not a regular file or directory inside the workspace."""


@dataclass(frozen=True)
class CorpusRecord:
    """One registration, re-index, or removal. ``status`` is the stored state after the call."""

    document_id: str
    source_path: str
    outcome: str
    status: str
    chunk_count: int
    source_sha256: str | None
    error: str | None


def document_id_for(canonical_path: str) -> str:
    """Stable id of a workspace-relative path. Content changes do not change it."""
    digest = hashlib.sha256(canonical_path.encode("utf-8")).hexdigest()
    return f"doc-{digest}"


def citation(hit: dict[str, Any]) -> dict[str, Any]:
    """Provenance for one lexical hit. Unknown location and licence fields stay null."""
    if not isinstance(hit, dict):
        raise CorpusError("a citation needs a retrieval hit")
    required = ("document_id", "chunk_id", "source_path", "source_sha256", "text", "text_sha256")
    if any(not isinstance(hit.get(key), str) or not hit[key].strip() for key in required):
        raise CorpusError("a citation needs document, chunk, source and text fingerprints")
    return {
        "document_id": hit["document_id"],
        "paper_id": hit.get("paper_id") or hit["document_id"],
        "chunk_id": hit["chunk_id"],
        "source_path": hit["source_path"],
        "source_sha256": hit["source_sha256"],
        "text_sha256": hit["text_sha256"],
        "page_start": hit.get("page_start"),
        "page_end": hit.get("page_end"),
        "section": hit.get("section"),
        "origin": hit.get("origin") or _ORIGIN,
        "licence": hit.get("licence"),
        "attribution": hit.get("attribution"),
        "quote": hit["text"],
    }


class LocalCorpus:
    """Register, index, search and remove workspace documents. Indexing is not experiment execution."""

    def __init__(
        self,
        workspace: Workspace,
        authorizer: PermissionAuthorizer,
        *,
        chunk_size: int = 1200,
        overlap: int = 200,
        extract_pdf: ExtractPdf | None = None,
    ) -> None:
        if not isinstance(workspace, Workspace):
            raise TypeError("workspace must be a Workspace")
        if not isinstance(authorizer, PermissionAuthorizer):
            raise TypeError("authorizer must be a PermissionAuthorizer")
        if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
            raise CorpusError("chunk_size must be a positive integer")
        if isinstance(overlap, bool) or not isinstance(overlap, int) or overlap < 0 or overlap >= chunk_size:
            raise CorpusError("overlap must be >= 0 and < chunk_size")
        self.workspace = workspace
        self.authorizer = authorizer
        self.chunk_size = chunk_size
        self.overlap = overlap
        self._extract_pdf = extract_pdf

    def register_document(
        self,
        relative: str,
        *,
        title: str | None = None,
        authors: list[str] | None = None,
        published_at: str | None = None,
        licence: dict[str, Any] | None = None,
    ) -> CorpusRecord:
        """Index one granted file. An unchanged indexed file is not extracted again."""
        canonical = self._canonical(relative)
        attribution = _attribution(title, authors, published_at)
        licence_record = _licence(licence)
        self.authorizer.require(self.authorizer.check_dataset(canonical))
        path = self._contained_file(canonical)
        suffix = path.suffix.lower()
        if suffix not in SUPPORTED_SUFFIXES:
            return self._result(canonical, "unsupported", "unsupported", None, _UNSUPPORTED)
        if path.stat().st_size > MAX_SOURCE_BYTES:
            return self._result(canonical, "failed", "failed", None, "the document is larger than the indexing limit")
        try:
            raw = path.read_bytes()
        except OSError:
            return self._persist_failure(canonical, None, "the source file is not available inside the workspace", attribution, licence_record)
        digest = hashlib.sha256(raw).hexdigest()
        existing = self._read_record(self._record_path(document_id_for(canonical), create=False))
        if _same_index(existing, digest, self._chunking(), attribution, licence_record):
            return self._from_record(existing, "unchanged")
        if existing is not None and _same_content(existing, digest, self._chunking()):
            refreshed = dict(existing)
            refreshed["attribution"] = attribution
            refreshed["licence"] = licence_record
            self._store(refreshed)
            return self._from_record(refreshed, "indexed")
        document_id = document_id_for(canonical)
        self._store(_shell(document_id, canonical, suffix, digest, "indexing", attribution, licence_record, self._chunking(), [], None))
        try:
            pages = self._pages(path, suffix, raw)
            chunks = _chunks(document_id, pages, self.chunk_size, self.overlap)
        except CorpusError as exc:
            return self._persist_failure(canonical, digest, str(exc), attribution, licence_record)
        except Exception:
            return self._persist_failure(canonical, digest, _EXTRACT_FAILED, attribution, licence_record)
        if not chunks:
            return self._persist_failure(canonical, digest, _NO_TEXT, attribution, licence_record)
        # LT-03: full text is stored only where redistribution is permitted or still
        # unknown (unknown stays private-index-only). Restricted keeps hashes only.
        stored_chunks = _chunks_for_licence(chunks, licence_record)
        record = _shell(
            document_id,
            canonical,
            suffix,
            digest,
            "indexed",
            attribution,
            licence_record,
            self._chunking(),
            stored_chunks,
            None,
        )
        self._store(record)
        return self._from_record(record, "indexed")

    def register_directory(self, relative: str) -> list[CorpusRecord]:
        """Index supported files in one granted directory. Nested directories are not entered."""
        canonical = self._canonical(relative)
        self.authorizer.require(self.authorizer.check_dataset(canonical))
        directory = self._contained(canonical)
        if not directory.is_dir():
            raise CorpusPathError("the path is not a directory inside the workspace")
        results: list[CorpusRecord] = []
        for child in sorted(directory.iterdir(), key=lambda item: item.name):
            child_path = f"{canonical}/{child.name}"
            if _is_link(child):
                results.append(self._result(child_path, "failed", "failed", None, "symbolic links are not indexed"))
                continue
            if child.is_dir():
                results.append(self._result(child_path, "unsupported", "unsupported", None, "nested directories are not indexed"))
                continue
            try:
                results.append(self.register_document(child_path))
            except PermissionDenied:
                results.append(self._result(child_path, "refused", "refused", None, "dataset_read was not granted"))
            except CorpusPathError:
                results.append(self._result(child_path, "failed", "failed", None, "the path is not available inside the workspace"))
        return results

    def reindex(self, document_id: str) -> CorpusRecord:
        """Index the stored path again. A missing source is marked failed and is not left indexed."""
        record = self._require(document_id)
        attribution = record.get("attribution") if isinstance(record.get("attribution"), dict) else {}
        licence = record.get("licence") if isinstance(record.get("licence"), dict) else None
        try:
            return self.register_document(
                str(record.get("source_path") or ""),
                title=attribution.get("title"),
                authors=attribution.get("authors"),
                published_at=attribution.get("published_at"),
                licence=licence,
            )
        except CorpusPathError:
            digest = record.get("source_sha256") if isinstance(record.get("source_sha256"), str) else None
            return self._persist_failure(
                str(record.get("source_path") or ""),
                digest,
                "the source file is not available inside the workspace",
                _attribution(attribution.get("title"), attribution.get("authors"), attribution.get("published_at")),
                _licence(licence),
            )

    def list_documents(self) -> list[dict[str, Any]]:
        """Indexed, failed and incomplete documents. Chunk text is not included."""
        rows: list[dict[str, Any]] = []
        directory = self._documents_dir(create=False)
        if not directory.is_dir():
            return rows
        for path in sorted(directory.iterdir(), key=lambda item: item.name):
            if not _ID.fullmatch(path.stem) or not path.is_file() or _is_link(path):
                continue
            record = self._read_record(path)
            if record is None:
                rows.append(
                    {
                        "document_id": path.stem,
                        "source_path": None,
                        "status": "unreadable",
                        "chunk_count": 0,
                        "source_sha256": None,
                        "origin": None,
                        "licence": None,
                        "error": _UNREADABLE,
                    }
                )
                continue
            rows.append(_summary(record))
        return rows

    def inspect(self, document_id: str) -> dict[str, Any]:
        """Metadata, chunks and the indexing error. Unknown metadata is null."""
        return json.loads(json.dumps(self._require(document_id)))

    def remove(self, document_id: str) -> CorpusRecord:
        """Drop one document from the active index. The source file and other workspace files stay."""
        record = self._require(document_id)
        path = self._record_path(document_id, create=False)
        if _is_link(path) or not path.is_file():
            raise CorpusError("unknown document")
        path.unlink()
        digest = record.get("source_sha256") if isinstance(record.get("source_sha256"), str) else None
        return CorpusRecord(
            document_id=document_id,
            source_path=str(record.get("source_path") or ""),
            outcome="removed",
            status="removed",
            chunk_count=0,
            source_sha256=digest,
            error=None,
        )

    def search(self, query: str, *, top_k: int = 5) -> dict[str, Any]:
        """Lexical search over indexed chunks. An empty corpus and a miss are different results."""
        if not isinstance(query, str) or not query.strip():
            raise CorpusError("a query is required")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise CorpusError("top_k must be a positive integer")
        prepared = self._prepared_chunks()
        if not prepared:
            return {"status": "empty", "retrieval": "bm25", "results": []}
        from retrieval.facade import RetrievalFacade
        from retrieval.keyword_search import KeywordSearch

        hits = RetrievalFacade(keyword=KeywordSearch(prepared)).retrieve(query, top_k=top_k, mode="bm25")
        if not hits:
            return {"status": "no_results", "retrieval": "bm25", "results": []}
        return {"status": "matched", "retrieval": "bm25", "results": hits}

    def export_document(self, document_id: str) -> dict[str, Any]:
        """A bundle fragment. Chunk text is included only when redistribution is permitted.

        Source bytes are never included. A later exporter must not copy the source
        file unless ``source_copy_allowed`` is true. The workspace SQLite store
        still has no field for this record.
        """
        record = self._require(document_id)
        licence = record.get("licence") if isinstance(record.get("licence"), dict) else _licence(None)
        allowed = licence.get("redistribution") == "permitted"
        chunks: list[dict[str, Any]] = []
        for chunk in record.get("chunks") or []:
            if not isinstance(chunk, dict):
                continue
            exported = {
                "chunk_id": chunk.get("chunk_id"),
                "ordinal": chunk.get("ordinal"),
                "text_sha256": chunk.get("text_sha256"),
                "page_start": chunk.get("page_start"),
                "page_end": chunk.get("page_end"),
                "section": chunk.get("section"),
            }
            if allowed:
                exported["text"] = chunk.get("text")
            chunks.append(exported)
        return {
            "document_id": record.get("document_id"),
            "source_path": record.get("source_path"),
            "source_sha256": record.get("source_sha256"),
            "origin": _ORIGIN,
            "media_type": record.get("media_type"),
            "indexing_version": record.get("indexing_version"),
            "chunking": record.get("chunking"),
            "attribution": record.get("attribution"),
            "licence": licence,
            "status": record.get("status"),
            "chunks": chunks,
            "full_text_included": allowed,
            "source_bytes_included": False,
            "source_copy_allowed": allowed,
        }

    def corpus_fingerprint(self) -> str | None:
        """``corpus_sha256`` of the active chunks, or None when nothing is indexed."""
        records = [{"chunk_id": chunk["chunk_id"], "text": chunk["text"]} for chunk in self._prepared_chunks()]
        if not records:
            return None
        return corpus_sha256(records)

    def _pages(self, path: Path, suffix: str, raw: bytes) -> list[dict[str, Any]]:
        if suffix == ".pdf":
            extractor = self._extract_pdf
            if extractor is None:
                from ingestion.pdf_extractor import extract_pdf as extractor
            extracted = extractor(path)
            pages = extracted.get("pages") if isinstance(extracted, dict) else None
            if not isinstance(pages, list) or not pages:
                raise CorpusError(_EXTRACT_FAILED)
            normalized: list[dict[str, Any]] = []
            for page in pages:
                if not isinstance(page, dict):
                    raise CorpusError(_EXTRACT_FAILED)
                number = page.get("page_number")
                if isinstance(number, bool) or not isinstance(number, int) or number < 1:
                    number = None
                text = page.get("text")
                normalized.append({"page_number": number, "text": text if isinstance(text, str) else ""})
            return normalized
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeError:
            raise CorpusError(_NOT_UTF8) from None
        return [{"page_number": None, "text": text}]

    def _chunking(self) -> dict[str, Any]:
        return {
            "strategy": _STRATEGY,
            "chunk_size": self.chunk_size,
            "overlap": self.overlap,
            "indexing_version": INDEXING_VERSION,
        }

    def _canonical(self, relative: str) -> str:
        try:
            canonical = dataset_identifier(relative)
        except ValueError:
            raise CorpusPathError("the path is not a workspace-relative path") from None
        if canonical == ".arc" or canonical.startswith(".arc/"):
            raise CorpusPathError("the corpus index is not a source document")
        return canonical

    def _contained(self, canonical: str) -> Path:
        root = self.workspace.root
        if _is_link(root):
            raise CorpusPathError("the workspace root is a symbolic link")
        current = root
        for part in canonical.split("/"):
            current = current / part
            if _is_link(current):
                raise CorpusPathError("the path contains a symbolic link")
        if current.exists() and not current.resolve().is_relative_to(root.resolve()):
            raise CorpusPathError("the path resolves outside the workspace")
        return current

    def _contained_file(self, canonical: str) -> Path:
        path = self._contained(canonical)
        if _is_link(path) or not path.is_file():
            raise CorpusPathError("the path is not a regular file inside the workspace")
        return path

    def _documents_dir(self, *, create: bool) -> Path:
        root = self.workspace.root
        documents = root / ".arc" / "corpus" / "documents"
        if create:
            for path in (root / ".arc", root / ".arc" / "corpus", documents):
                if _is_link(path):
                    raise CorpusPathError("the corpus index path is a symbolic link")
            documents.mkdir(parents=True, exist_ok=True)
        for path in (root / ".arc", root / ".arc" / "corpus", documents):
            if path.exists() and (_is_link(path) or not path.is_dir()):
                raise CorpusPathError("the corpus index path is a symbolic link")
            if path.exists() and not path.resolve().is_relative_to(root.resolve()):
                raise CorpusPathError("the corpus index resolves outside the workspace")
        return documents

    def _record_path(self, document_id: str, *, create: bool) -> Path:
        self._validate_id(document_id)
        return self._documents_dir(create=create) / f"{document_id}.json"

    def _store(self, record: dict[str, Any]) -> None:
        target = self._record_path(str(record["document_id"]), create=True)
        if _is_link(target):
            raise CorpusPathError("the index record is a symbolic link")
        payload = json.dumps(record, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
        directory = target.parent
        fd, name = tempfile.mkstemp(prefix=".tmp-", suffix=".json", dir=directory)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(name, target)
        except Exception:
            if os.path.exists(name):
                os.unlink(name)
            raise

    def _read_record(self, path: Path) -> dict[str, Any] | None:
        if not path.is_file() or _is_link(path):
            return None
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            return None
        if not isinstance(loaded, dict) or loaded.get("document_id") != path.stem:
            return None
        return loaded

    def _require(self, document_id: str) -> dict[str, Any]:
        record = self._read_record(self._record_path(self._validate_id(document_id), create=False))
        if record is None:
            raise CorpusError("unknown document")
        return record

    def _prepared_chunks(self) -> list[dict[str, Any]]:
        prepared: list[dict[str, Any]] = []
        for summary_path in self._indexed_records():
            record = summary_path
            if record.get("status") != "indexed" or not isinstance(record.get("chunks"), list) or not record["chunks"]:
                continue
            shared = {
                "document_id": record["document_id"],
                "paper_id": record["document_id"],
                "source_path": record.get("source_path"),
                "source_sha256": record.get("source_sha256"),
                "indexing_version": record.get("indexing_version"),
                "origin": _ORIGIN,
                "licence": record.get("licence"),
                "attribution": record.get("attribution"),
                "chunking": record.get("chunking"),
                "media_type": record.get("media_type"),
            }
            for chunk in record["chunks"]:
                if not isinstance(chunk, dict):
                    continue
                text = chunk.get("text")
                chunk_id = chunk.get("chunk_id")
                if not isinstance(text, str) or not text.strip() or not isinstance(chunk_id, str):
                    continue
                prepared.append({**shared, **chunk})
        prepared.sort(key=lambda item: str(item["chunk_id"]))
        return prepared

    def _indexed_records(self) -> list[dict[str, Any]]:
        directory = self._documents_dir(create=False)
        if not directory.is_dir():
            return []
        records: list[dict[str, Any]] = []
        for path in sorted(directory.iterdir(), key=lambda item: item.name):
            if not _ID.fullmatch(path.stem):
                continue
            record = self._read_record(path)
            if record is not None:
                records.append(record)
        return records

    def _persist_failure(
        self,
        canonical: str,
        digest: str | None,
        error: str,
        attribution: dict[str, Any],
        licence_record: dict[str, Any],
    ) -> CorpusRecord:
        suffix = Path(canonical).suffix.lower()
        record = _shell(
            document_id_for(canonical),
            canonical,
            suffix if suffix in _MEDIA else ".txt",
            digest,
            "failed",
            attribution,
            licence_record,
            self._chunking(),
            [],
            error,
        )
        self._store(record)
        return self._from_record(record, "failed")

    def _result(self, canonical: str, outcome: str, status: str, digest: str | None, error: str | None) -> CorpusRecord:
        try:
            document_id = document_id_for(dataset_identifier(canonical))
            source = dataset_identifier(canonical)
        except ValueError:
            document_id = document_id_for(canonical)
            source = canonical
        return CorpusRecord(document_id, source, outcome, status, 0, digest, error)

    @staticmethod
    def _from_record(record: dict[str, Any] | None, outcome: str) -> CorpusRecord:
        if not isinstance(record, dict):
            raise CorpusError("unknown document")
        chunks = record.get("chunks")
        return CorpusRecord(
            document_id=str(record.get("document_id")),
            source_path=str(record.get("source_path") or ""),
            outcome=outcome,
            status=str(record.get("status") or ""),
            chunk_count=len(chunks) if isinstance(chunks, list) else 0,
            source_sha256=record.get("source_sha256") if isinstance(record.get("source_sha256"), str) else None,
            error=record.get("error") if isinstance(record.get("error"), str) else None,
        )

    @staticmethod
    def _validate_id(document_id: str) -> str:
        if not isinstance(document_id, str) or _ID.fullmatch(document_id) is None:
            raise CorpusError("unknown document")
        return document_id


def _shell(
    document_id: str,
    source_path: str,
    suffix: str,
    digest: str | None,
    status: str,
    attribution: dict[str, Any],
    licence: dict[str, Any],
    chunking: dict[str, Any],
    chunks: list[dict[str, Any]],
    error: str | None,
) -> dict[str, Any]:
    return {
        "document_id": document_id,
        "source_path": source_path,
        "origin": _ORIGIN,
        "media_type": _MEDIA.get(suffix),
        "source_sha256": digest,
        "indexing_version": INDEXING_VERSION,
        "chunking": chunking,
        "status": status,
        "error": error,
        "attribution": attribution,
        "licence": licence,
        "chunk_count": len(chunks),
        "chunks": chunks,
    }


def _summary(record: dict[str, Any]) -> dict[str, Any]:
    chunks = record.get("chunks")
    return {
        "document_id": record.get("document_id"),
        "source_path": record.get("source_path"),
        "status": record.get("status"),
        "chunk_count": len(chunks) if isinstance(chunks, list) else 0,
        "source_sha256": record.get("source_sha256"),
        "origin": record.get("origin"),
        "licence": record.get("licence"),
        "error": record.get("error"),
    }


def _same_content(existing: dict[str, Any] | None, digest: str, chunking: dict[str, Any]) -> bool:
    return bool(
        isinstance(existing, dict)
        and existing.get("status") == "indexed"
        and existing.get("source_sha256") == digest
        and existing.get("chunking") == chunking
        and existing.get("origin") == _ORIGIN
        and isinstance(existing.get("chunks"), list)
        and existing["chunks"]
    )


def _same_index(existing: dict[str, Any] | None, digest: str, chunking: dict[str, Any], attribution: dict[str, Any], licence: dict[str, Any]) -> bool:
    return _same_content(existing, digest, chunking) and existing.get("attribution") == attribution and existing.get("licence") == licence


def _attribution(title: str | None, authors: list[str] | None, published_at: str | None) -> dict[str, Any]:
    if title is not None and (not isinstance(title, str) or not title.strip() or len(title.strip()) > 300):
        raise CorpusError("title must be a short string when supplied")
    if authors is not None and (
        not isinstance(authors, list)
        or not authors
        or any(not isinstance(author, str) or not author.strip() or len(author.strip()) > 200 for author in authors)
    ):
        raise CorpusError("authors must be a list of short strings when supplied")
    if published_at is not None and (not isinstance(published_at, str) or _DATE.fullmatch(published_at) is None):
        raise CorpusError("published_at must be YYYY-MM-DD when supplied")
    return {
        "title": None if title is None else title.strip(),
        "authors": None if authors is None else [author.strip() for author in authors],
        "published_at": published_at,
    }


def _licence(value: dict[str, Any] | None) -> dict[str, Any]:
    if value is None:
        return {"name": None, "terms": None, "redistribution": "unknown"}
    if not isinstance(value, dict) or set(value) - {"name", "terms", "redistribution"}:
        raise CorpusError("licence must name only name, terms and redistribution")
    name = value.get("name")
    terms = value.get("terms")
    redistribution = value.get("redistribution", "unknown")
    if name is not None and (not isinstance(name, str) or not name.strip() or len(name.strip()) > 200):
        raise CorpusError("licence name must be a short string when supplied")
    if terms is not None and (not isinstance(terms, str) or not terms.strip() or len(terms.strip()) > 500):
        raise CorpusError("licence terms must be a short string when supplied")
    if redistribution not in _REDISTRIBUTION:
        raise CorpusError("redistribution must be unknown, permitted or restricted")
    return {
        "name": None if name is None else name.strip(),
        "terms": None if terms is None else terms.strip(),
        "redistribution": redistribution,
    }


def _heading(line: str) -> str | None:
    candidate = line.strip()
    if not candidate:
        return None
    candidate = re.sub(r"^\d+(?:\.\d+)*\.?\s+", "", candidate).strip().rstrip(":").strip()
    if candidate.lower() in _HEADINGS:
        return candidate
    return None


def _chunks_for_licence(chunks: list[dict[str, Any]], licence: dict[str, Any]) -> list[dict[str, Any]]:
    """Drop chunk text when redistribution is restricted; keep identifiers and hashes."""
    if licence.get("redistribution") != "restricted":
        return chunks
    redacted: list[dict[str, Any]] = []
    for chunk in chunks:
        if not isinstance(chunk, dict):
            continue
        row = {key: value for key, value in chunk.items() if key != "text"}
        row["text_omitted"] = True
        row["omission_reason"] = "redistribution_restricted"
        redacted.append(row)
    return redacted


def _chunks(document_id: str, pages: list[dict[str, Any]], chunk_size: int, overlap: int) -> list[dict[str, Any]]:
    pieces: list[str] = []
    spans: list[tuple[int, int, int | None]] = []
    cursor = 0
    for index, page in enumerate(pages):
        if index:
            pieces.append("\n")
            cursor += 1
        text = page["text"]
        start = cursor
        pieces.append(text)
        cursor += len(text)
        if text:
            spans.append((start, cursor, page["page_number"]))
    full = "".join(pieces)
    headings: list[tuple[int, str]] = []
    offset = 0
    for line in full.splitlines(keepends=True):
        heading = _heading(line)
        if heading is not None:
            headings.append((offset, heading))
        offset += len(line)
    step = chunk_size - overlap
    chunks: list[dict[str, Any]] = []
    start = 0
    while start < len(full):
        end = min(start + chunk_size, len(full))
        window = full[start:end]
        if window.strip():
            ordinal = len(chunks) + 1
            text_hash = hashlib.sha256(window.encode("utf-8")).hexdigest()
            numbers = [page for span_start, span_end, page in spans if page is not None and span_start < end and span_end > start]
            section = None
            for heading_at, heading in headings:
                if heading_at <= start:
                    section = heading
                else:
                    break
            chunks.append(
                {
                    "chunk_id": f"{document_id}:{ordinal:04d}:{text_hash[:16]}",
                    "ordinal": ordinal,
                    "text": window,
                    "text_sha256": text_hash,
                    "page_start": min(numbers) if numbers else None,
                    "page_end": max(numbers) if numbers else None,
                    "section": section,
                    "char_start": start,
                    "char_end": end,
                }
            )
        if end >= len(full):
            break
        start += step
    return chunks


def _is_link(path: Path) -> bool:
    """True for a symlink or a Windows junction. Matches the artifact store's refusal."""
    if path.is_symlink():
        return True
    checker = getattr(os.path, "isjunction", None)
    if checker is not None:
        return bool(checker(path))
    try:
        attributes = os.lstat(path).st_file_attributes  # type: ignore[attr-defined]
    except (OSError, AttributeError):
        return False
    return bool(attributes & 0x400)


_UPLOAD_SEGMENT = "ingest/uploads"
_UPLOAD_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._ -]{0,180}[A-Za-z0-9._ -]?$")


class UploadValidationError(CorpusError):
    """Uploaded bytes did not pass content or name checks."""


def sanitize_upload_basename(name: str) -> str:
    """Return a single path segment safe for staging. Rejects traversal and odd names."""
    raw = (name or "").strip().replace("\\", "/")
    base = Path(raw).name.strip()
    if not base or base in {".", ".."}:
        raise UploadValidationError("a file name is required")
    if len(base) > 200:
        raise UploadValidationError("the file name is too long")
    if "/" in base or ".." in base:
        raise UploadValidationError("the file name is not allowed")
    if not _UPLOAD_SAFE_NAME.fullmatch(base):
        sanitized = re.sub(r"[^\w.\- ()]+", "_", base).strip("._ ")
        if not sanitized or sanitized in {".", ".."}:
            raise UploadValidationError("the file name is not allowed")
        base = sanitized[:200]
    suffix = Path(base).suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise UploadValidationError("supported uploads are PDF, TXT, and MD")
    return base


def validate_upload_content(data: bytes, *, suffix: str) -> str:
    """Validate bytes match the declared suffix. Returns normalized media_type."""
    if not isinstance(data, (bytes, bytearray)):
        raise UploadValidationError("upload payload must be bytes")
    if len(data) > MAX_SOURCE_BYTES:
        raise UploadValidationError("the document is larger than the indexing limit")
    if not data:
        raise UploadValidationError("the upload is empty")
    lowered = suffix.lower()
    if lowered == ".pdf":
        if not data.startswith(b"%PDF"):
            raise UploadValidationError("the file is not a valid PDF")
        return "application/pdf"
    if lowered in {".txt", ".md"}:
        try:
            data.decode("utf-8-sig")
        except UnicodeError as exc:
            raise UploadValidationError("the file is not valid UTF-8") from exc
        return "text/markdown" if lowered == ".md" else "text/plain"
    raise UploadValidationError("supported uploads are PDF, TXT, and MD")


def stage_upload_path(staging_dir: str, basename: str) -> str:
    """Return a workspace-relative staging path, deduplicating by content hash prefix."""
    safe = sanitize_upload_basename(basename)
    stem = Path(safe).stem
    suffix = Path(safe).suffix.lower()
    token = uuid.uuid4().hex[:12]
    relative = f"{staging_dir}/{token}-{stem}{suffix}"
    try:
        return dataset_identifier(relative)
    except ValueError as exc:
        raise UploadValidationError("the staging path is invalid") from exc


def write_staged_upload(workspace_root: Path, relative: str, data: bytes) -> Path:
    """Write bytes under the workspace root without traversing outside it."""
    try:
        canonical = dataset_identifier(relative)
    except ValueError as exc:
        raise CorpusPathError("the staging path is not workspace-relative") from exc
    root = workspace_root.resolve()
    target = root
    for part in canonical.split("/"):
        target = target / part
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        digest = hashlib.sha256(data).hexdigest()[:16]
        stem = target.stem
        suffix = target.suffix
        parent = target.parent
        target = parent / f"{stem}-{digest}{suffix}"
    target.write_bytes(data)
    if not target.resolve().is_relative_to(root):
        target.unlink(missing_ok=True)
        raise CorpusPathError("the staging path resolves outside the workspace")
    return target


def upload_and_register(
    corpus: LocalCorpus,
    *,
    filename: str,
    data: bytes,
    title: str | None = None,
    staging_dir: str = _UPLOAD_SEGMENT,
) -> tuple[CorpusRecord, dict[str, Any]]:
    """Validate, stage, and index one upload. Does not start research."""
    suffix = Path(sanitize_upload_basename(filename)).suffix.lower()
    media_type = validate_upload_content(data, suffix=suffix)
    relative = stage_upload_path(staging_dir, filename)
    write_staged_upload(corpus.workspace.root, relative, data)
    record = corpus.register_document(relative, title=title or Path(filename).stem[:300] or None)
    attachment = {
        "attachment_id": f"upl-{hashlib.sha256(relative.encode()).hexdigest()[:16]}",
        "document_id": record.document_id,
        "name": Path(filename).name,
        "media_type": media_type,
        "size_bytes": len(data),
        "status": record.status,
        "source_path": record.source_path,
        "outcome": record.outcome,
        "error": record.error,
    }
    return record, attachment


__all__ = [
    "INDEXING_VERSION",
    "SUPPORTED_SUFFIXES",
    "CorpusError",
    "CorpusPathError",
    "CorpusRecord",
    "LocalCorpus",
    "citation",
    "document_id_for",
    "UploadValidationError",
    "sanitize_upload_basename",
    "stage_upload_path",
    "upload_and_register",
    "validate_upload_content",
    "write_staged_upload",
]
