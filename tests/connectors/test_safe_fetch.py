from __future__ import annotations

import pytest

from connectors.safe_fetch import SafeUrlError, build_source_ref_doi, validate_http_url


def test_blocks_localhost_urls() -> None:
    with pytest.raises(SafeUrlError):
        validate_http_url("http://localhost/evil")


def test_allows_public_https() -> None:
    assert validate_http_url("https://example.org/paper") == "https://example.org/paper"


def test_normalizes_doi_ref() -> None:
    ref = build_source_ref_doi("https://doi.org/10.1234/ABC.DEF")
    assert ref["kind"] == "doi"
    assert ref["value"].startswith("10.1234/")