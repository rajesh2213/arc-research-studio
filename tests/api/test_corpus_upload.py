from __future__ import annotations

import pytest

from ingestion.multipart_parse import MultipartParseError, parse_multipart_upload


def _multipart(filename: str, data: bytes, *, title: str = "") -> tuple[bytes, str]:
    boundary = "arcBoundary123"
    parts = [
        f'--{boundary}\r\nContent-Disposition: form-data; name="title"\r\n\r\n{title}\r\n',
        (
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\n'
            f"Content-Type: application/octet-stream\r\n\r\n"
        ).encode()
        + data
        + b"\r\n",
        f"--{boundary}--\r\n",
    ]
    body = b"".join(part if isinstance(part, bytes) else part.encode() for part in parts)
    return body, f'multipart/form-data; boundary="{boundary}"'


def test_parse_multipart_extracts_file() -> None:
    body, ctype = _multipart("note.txt", b"hello corpus")
    parsed = parse_multipart_upload(body, ctype)
    assert parsed.filename == "note.txt"
    assert parsed.data == b"hello corpus"


def test_parse_multipart_rejects_missing_file() -> None:
    boundary = "arcBoundary123"
    body = f'--{boundary}\r\nContent-Disposition: form-data; name="title"\r\n\r\ntest\r\n--{boundary}--\r\n'.encode()
    ctype = f'multipart/form-data; boundary="{boundary}"'
    with pytest.raises(MultipartParseError) as exc:
        parse_multipart_upload(body, ctype)
    assert exc.value.code == "invalid_request"