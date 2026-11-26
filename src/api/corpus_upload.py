"""Multipart corpus upload handler (W3).

Integration lead wires ``POST /projects/{name}/corpus/upload`` in ``http.py`` and
delegates here. This module does not start research runs.
"""

from __future__ import annotations

from typing import Any, Callable

from api.errors import ApiError
from ingestion.local_corpus import CorpusError, UploadValidationError, upload_and_register
from ingestion.multipart_parse import MultipartParseError, parse_multipart_upload


def parse_multipart(body: bytes, content_type: str | None):
    """Backward-compatible alias for tests and integrators."""
    return parse_multipart_upload(body, content_type)


def handle_corpus_upload(
    *,
    project: str,
    body: bytes,
    content_type: str | None,
    corpus_factory: Callable[[str], Any],
) -> dict[str, Any]:
    try:
        parsed = parse_multipart_upload(body, content_type)
    except MultipartParseError as exc:
        status = 413 if exc.code == "payload_too_large" else 400
        if exc.code == "unsupported_media_type":
            status = 415
        raise ApiError(status, exc.code, str(exc) or "the upload is invalid") from exc
    corpus = corpus_factory(project)
    try:
        record, attachment = upload_and_register(
            corpus,
            filename=parsed.filename,
            data=parsed.data,
            title=parsed.title,
        )
    except UploadValidationError as exc:
        raise ApiError(400, "invalid_upload", str(exc) or "the upload is invalid") from exc
    except CorpusError as exc:
        raise ApiError(400, "corpus_error", str(exc) or "the corpus could not index the upload") from exc
    return {
        "project": project,
        "document": _public_record(record),
        "attachment": attachment,
    }


def _public_record(record: Any) -> dict[str, Any]:
    return {
        "document_id": record.document_id,
        "source_path": record.source_path,
        "outcome": record.outcome,
        "status": record.status,
        "chunk_count": record.chunk_count,
        "source_sha256": record.source_sha256,
        "error": record.error,
    }


__all__ = ["handle_corpus_upload", "parse_multipart"]