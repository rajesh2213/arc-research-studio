"""External scholarly discovery → fetch → extract → assess bridge (W9 )."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from agents.evidence_refinement import assess_required_evidence, extract_evidence_records
from connectors.fabric import ConnectorFabric
from connectors.rate_limit import MinIntervalLimiter
from connectors.safe_fetch import SafeUrlError
from evidence.scholarly_materialize import (
    materialize_hit,
    materialize_hits,
    validate_scholarly_content_url,
)
from retrieval.facade import RetrievalFacade
from retrieval.keyword_search import KeywordSearch


@dataclass
class _Decision:
    allowed: bool
    reason: str = "granted"


class _Auth:
    def __init__(self, allowed: set[str] | bool = True, *, actions: set[str] | None = None) -> None:
        if isinstance(allowed, bool):
            self.allowed_sources = {"arxiv", "openalex", "crossref"} if allowed else set()
        else:
            self.allowed_sources = set(allowed)
        self.actions = actions
        self.calls: list[tuple[str, str]] = []

    def check_literature_source(self, source: str, action: str) -> _Decision:
        self.calls.append((source, action))
        if source not in self.allowed_sources:
            return _Decision(False, "no_grant")
        if self.actions is not None and action not in self.actions:
            return _Decision(False, "action_denied")
        return _Decision(True, "granted")


def _pdf(text: str) -> bytes:
    safe = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    content = f"BT /F1 12 Tf 72 72 Td ({safe}) Tj ET\n".encode("ascii")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(content) + content + b"endstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for index, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out.extend(f"{index} 0 obj\n".encode("ascii"))
        out.extend(body)
        out.extend(b"\nendobj\n")
    xref = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        out.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode("ascii")
    )
    return bytes(out)


def _fabric(auth: _Auth | None = None) -> ConnectorFabric:
    return ConnectorFabric(authorizer=auth or _Auth(True), limiter=MinIntervalLimiter(0.0))


def test_scholarly_url_safety_rejects_localhost_and_unknown_hosts() -> None:
    with pytest.raises(SafeUrlError):
        validate_scholarly_content_url("http://127.0.0.1/secret")
    with pytest.raises(SafeUrlError):
        validate_scholarly_content_url("https://evil.example/paper.pdf")
    assert validate_scholarly_content_url("https://arxiv.org/abs/2106.09685").startswith("https://")


def test_federated_search_materializes_abstract_passages() -> None:
    fabric = _fabric()
                                                                                    
    result = fabric.federated_search("LoRA", limit_per_connector=2)
    assert result["found"] is True
    assert isinstance(result.get("passages"), list)
    assert result["passages"], "fixture abstracts should become assessable passages"
    for passage in result["passages"]:
        assert passage.get("content_kind") == "abstract"
        assert passage.get("chunk_id")
        assert passage.get("paper_id")
        assert isinstance(passage.get("text"), str) and len(passage["text"]) > 20
        assert passage.get("evidence_span_id")
    assert result["materialize"]["abstract_passage_count"] >= 1
    assert result["materialize"]["full_text_passage_count"] == 0


def test_metadata_only_hit_is_not_assessable_evidence() -> None:
    fabric = _fabric()
    hit = {
        "id": "meta-only",
        "title": "A paper title about LoRA adapters",
        "connector_id": "arxiv",
        "url": "https://arxiv.org/abs/0000.00000",
    }
                                                                    
    out = materialize_hit(hit, fabric=fabric, query="LoRA", want_full_text=False)
    assert out["found"] is False
    assert out["passages"] == []
    assert "metadata_only_not_evidence" in out["limitations"]
    assert out["stages"]["discovered"] is True
    assert out["stages"]["evidence_assessable"] is False


def test_full_text_passages_are_capped_per_hit() -> None:
    from evidence.scholarly_materialize import MAX_FULL_TEXT_PASSAGES_PER_HIT, materialize_hit

    fabric = _fabric()
                                                              
    long_pdf = _pdf("low-rank adaptation of frozen weights. " * 40)
    hit = {
        "arxiv_id": "2106.09685",
        "title": "LoRA",
        "abstract": "Abstract about LoRA.",
        "connector_id": "arxiv",
        "url": "https://arxiv.org/abs/2106.09685",
    }
                                                                                       
                                                                                
    out = materialize_hit(
        hit,
        fabric=fabric,
        query="LoRA",
        want_full_text=True,
        pdf_bytes=long_pdf,
    )
    full = [p for p in out["passages"] if p.get("content_kind") == "full_text"]
    assert len(full) <= MAX_FULL_TEXT_PASSAGES_PER_HIT


def test_full_text_materialization_indexes_and_assesses() -> None:
    fabric = _fabric()
    pdf = _pdf(
        "LoRA freezes pretrained weights and injects trainable low-rank update matrices BA."
    )
    hit = {
        "id": "2106.09685",
        "arxiv_id": "2106.09685",
        "title": "LoRA: Low-Rank Adaptation of Large Language Models",
        "abstract": "We propose Low-Rank Adaptation which freezes pretrained weights.",
        "connector_id": "arxiv",
        "url": "https://arxiv.org/abs/2106.09685",
        "authors": ["Edward J. Hu"],
    }
    facade = RetrievalFacade(keyword=KeywordSearch())
    out = materialize_hit(
        hit,
        fabric=fabric,
        query="low-rank adaptation",
        want_full_text=True,
        pdf_bytes=pdf,
        retrieval_facade=facade,
    )
    assert out["stages"]["abstract_fetched"] is True
    assert out["stages"]["full_text_fetched"] is True
    assert out["stages"]["evidence_assessable"] is True
    assert out["stages"]["evidence_indexed"] is True
    kinds = set(out.get("content_kinds") or [])
    assert "abstract" in kinds
    assert "full_text" in kinds
    full = [p for p in out["passages"] if p.get("content_kind") == "full_text"]
    assert full
    assert full[0].get("page_start") == 1
    assert "low-rank" in full[0]["text"].lower() or "pretrained" in full[0]["text"].lower()

    hits = facade.retrieve("low-rank update matrices frozen weights", top_k=3, mode="hybrid_rrf_rerank")
    assert hits
    assert facade.last_selection["selected"] == "bm25"

    envelope = {
        "tool": "federated_scholarly_search",
        "ok": True,
        "result": {
            "ok": True,
            "found": True,
            "passages": out["passages"],
            "papers": [{"id": hit["id"], "title": hit["title"]}],
        },
    }
    extracted = extract_evidence_records([envelope], [{"query": "low-rank", "round": 1}])
    assert extracted["chunks"]
                                                   
    assert all(c.get("text") != hit["title"] for c in extracted["chunks"])
    assessment = assess_required_evidence(
        ["low-rank update matrices and frozen pretrained weights"],
        extracted["chunks"],
        rounds_completed=1,
    )
    assert assessment["sufficient"] is True


def test_fetch_failure_and_unsupported_domain_are_honest() -> None:
    fabric = _fabric(_Auth(True, actions={"search", "fetch_metadata"}))
    hit = {
        "arxiv_id": "2106.09685",
        "title": "LoRA",
        "abstract": "Low-rank adaptation freezes weights.",
        "connector_id": "arxiv",
        "url": "https://evil.example/x.pdf",
    }
    out = materialize_hit(hit, fabric=fabric, query="LoRA", want_full_text=True)
    assert any(item.startswith("source_url_rejected:") for item in out["limitations"])
    assert any(item.startswith("full_text_refused:") for item in out["limitations"])
    assert out["stages"]["abstract_fetched"] is True
    assert out["stages"]["full_text_fetched"] is False


def test_missing_source_remains_unresolved() -> None:
    fabric = _fabric()
    result = materialize_hits(
        [],
        fabric=fabric,
        query="nonexistent topic xyzzy",
    )
    assert result["found"] is False
    assert result["passages"] == []
    assessment = assess_required_evidence(
        ["experimental measurements of xylophone resonance"],
        [],
        rounds_completed=1,
    )
    assert assessment["sufficient"] is False
    assert assessment["missing"]


def test_end_to_end_fixture_chain_to_assessment() -> None:
    fabric = _fabric()
    facade = RetrievalFacade(keyword=KeywordSearch())
    pdf = _pdf(
        "QLoRA enables quantized fine-tuning of large language models with reduced memory footprint."
    )
    federated = fabric.federated_search(
        "LoRA",
        limit_per_connector=2,
        want_full_text=True,
        pdf_bytes_by_id={"arxiv:2106.09685": pdf, "2106.09685": pdf},
        retrieval_facade=facade,
        max_materialize_hits=2,
    )
    assert federated["found"] is True
    assert federated["passages"]
    envelope = {
        "tool": "federated_scholarly_search",
        "ok": True,
        "result": federated,
    }
    extracted = extract_evidence_records(
        [envelope],
        [{"query": "LoRA", "round": 1}],
    )
    assert extracted["chunks"]
    assessment = assess_required_evidence(
        ["freezes the pre-trained model weights"],
        extracted["chunks"],
        rounds_completed=1,
    )
                                                                                     
    assert assessment["sufficient"] is True
    assert assessment["covered"]
