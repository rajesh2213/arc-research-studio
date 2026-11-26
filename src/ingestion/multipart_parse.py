"""Minimal multipart/form-data parser for single-file corpus uploads (W3)."""

from __future__ import annotations

import re

_BOUNDARY_RE = re.compile(r"boundary=([^;\s]+)", re.IGNORECASE)
_MAX_MULTIPART_BYTES = 33 * 1024 * 1024


class MultipartParseError(ValueError):
    def __init__(self, message: str, *, code: str = "invalid_request") -> None:
        super().__init__(message)
        self.code = code


class ParsedMultipartUpload:
    def __init__(self, *, filename: str, data: bytes, title: str | None) -> None:
        self.filename = filename
        self.data = data
        self.title = title


def parse_multipart_upload(body: bytes, content_type: str | None) -> ParsedMultipartUpload:
    if not isinstance(body, (bytes, bytearray)):
        raise MultipartParseError("upload body must be bytes")
    if len(body) > _MAX_MULTIPART_BYTES:
        raise MultipartParseError("upload exceeds the size limit", code="payload_too_large")
    ctype = (content_type or "").strip()
    if not ctype.lower().startswith("multipart/form-data"):
        raise MultipartParseError("multipart form data is required", code="unsupported_media_type")
    match = _BOUNDARY_RE.search(ctype)
    if not match:
        raise MultipartParseError("multipart boundary is missing")
    boundary = match.group(1).strip().strip('"')
    delimiter = b"--" + boundary.encode("ascii", errors="ignore")
    parts = body.split(delimiter)
    file_name: str | None = None
    file_data: bytes | None = None
    title: str | None = None
    for part in parts:
        chunk = part.strip(b"\r\n")
        if not chunk or chunk == b"--":
            continue
        if chunk.endswith(b"--"):
            chunk = chunk[:-2]
        header_blob, _, payload = chunk.partition(b"\r\n\r\n")
        if not header_blob:
            continue
        headers = header_blob.decode("utf-8", errors="replace").split("\r\n")
        disposition = next((h for h in headers if h.lower().startswith("content-disposition:")), "")
        name_match = re.search(r'name="([^"]+)"', disposition, flags=re.IGNORECASE)
        if not name_match:
            continue
        field = name_match.group(1)
        if field == "title":
            title = payload.rstrip(b"\r\n").decode("utf-8", errors="replace").strip() or None
            continue
        if field != "file":
            continue
        filename_match = re.search(r'filename="([^"]*)"', disposition, flags=re.IGNORECASE)
        if not filename_match:
            raise MultipartParseError("upload file name is missing")
        file_name = filename_match.group(1)
        file_data = payload.rstrip(b"\r\n")
    if not file_name or file_data is None:
        raise MultipartParseError("an upload file is required")
    return ParsedMultipartUpload(filename=file_name, data=bytes(file_data), title=title)


__all__ = ["MultipartParseError", "ParsedMultipartUpload", "parse_multipart_upload"]