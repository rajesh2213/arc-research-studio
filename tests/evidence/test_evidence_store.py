""" — EvidenceStore provenance round-trip and claim honesty."""

from __future__ import annotations

import pytest

from contracts.evidence import (
    Claim,
    ContradictionSet,
    EvidenceSpan,
    Inference,
    ParsedDocument,
    SourceDocument,
    SourceHit,
)
from evidence import (
    ClaimGraphError,
    EvidenceStore,
    annotate_research_claims,
    assert_claim_honesty,
    ingest_paper_catalog_hits,
    ingest_retrieval_passages,
    published_evidence_violations,
    refuse_inference_as_published,
)


def test_store_round_trip_fingerprint_stable() -> None:
    store = EvidenceStore()
    store.add_hit(SourceHit(hit_id="h1", connector_id="local", query="LoRA", cached=True, network_used=False))
    store.add_document(
        SourceDocument(
            document_id="d1",
            hit_id="h1",
            connector_id="local",
            content_digest="abc",
            from_cache=True,
            network_used=False,
        )
    )
    store.add_parsed(
        ParsedDocument(parsed_id="p1", document_id="d1", title="LoRA", abstract="freezes weights", from_cache=True)
    )
    store.add_span(
        EvidenceSpan(
            span_id="s1",
            document_id="d1",
            text="freezes weights",
            locator={"section": "abstract"},
            start_offset=0,
            end_offset=15,
        )
    )
    store.add_claim(
        Claim(
            claim_id="c1",
            statement="LoRA freezes base weights.",
            evidence_span_ids=["s1"],
            evidence_classes=["published_extraction"],
            support_status="partially_supported",
        )
    )
    store.add_claim(
        Claim(
            claim_id="c2",
            statement="This may be novel.",
            is_inference=True,
            evidence_classes=["inference"],
            support_status="insufficient_evidence",
        )
    )
    store.add_contradiction(ContradictionSet(set_id="x1", claim_ids=["c1", "c2"], summary="kept"))
    store.add_inference(Inference(inference_id="i1", statement="ARC-only inference.", based_on_claim_ids=["c2"]))

    snap = store.snapshot()
    assert snap["counts"]["spans"] == 1
    assert snap["counts"]["claims"] == 2
    assert snap["fingerprint"]
    restored = EvidenceStore.from_snapshot(snap)
    assert restored.fingerprint() == store.fingerprint()
    assert restored.summary()["counts"]["inferences"] == 1
    assert restored.hits["h1"].cached is True
    assert restored.hits["h1"].network_used is False


def test_claim_without_spans_or_inference_rejected() -> None:
    store = EvidenceStore()
    store.add_hit(SourceHit(hit_id="h1", connector_id="local", query="q"))
    store.add_document(SourceDocument(document_id="d1", hit_id="h1", connector_id="local"))
    store.add_span(EvidenceSpan(span_id="s1", document_id="d1", text="passage"))
    with pytest.raises(ValueError, match="not traceable"):
        store.add_claim(Claim(claim_id="bare", statement="unsupported novelty"))


def test_catalog_and_retrieval_ingest_emit_spans() -> None:
    store, catalog_spans = ingest_paper_catalog_hits(
        [{"id": "lora_2021", "title": "LoRA", "authors": ["Hu"], "abstract": "low-rank adaptation"}],
        query="lora",
    )
    assert len(catalog_spans) == 1
    assert catalog_spans[0] in store.spans
    assert store.hits[next(iter(store.hits))].network_used is False

    passages = [
        {
            "paper_id": "lora_2021",
            "chunk_id": "chunk-1",
            "paper_title": "LoRA",
            "text": "We propose low-rank adaptation.",
        }
    ]
    store2, retrieve_spans = ingest_retrieval_passages(passages, query="How does LoRA adapt?")
    assert retrieve_spans
    assert passages[0]["evidence_span_id"] == retrieve_spans[0]
    assert store2.summary()["counts"]["parsed"] == 1


def test_refuse_inference_as_published_and_detect_mislabels() -> None:
    rows = refuse_inference_as_published(
        [
            {
                "claim_id": "c1",
                "text": "Invented finding",
                "category": "supported",
                "presented_as": "published_evidence",
                "evidence_classes": ["published_extraction"],
                "is_inference": True,
            },
            {
                "claim_id": "c2",
                "text": "Linked claim",
                "category": "supported",
                "evidence_span_ids": ["span-1"],
                "evidence_classes": ["published_extraction"],
            },
        ]
    )
    by_id = {item["claim_id"]: item for item in rows}
    assert by_id["c1"]["presented_as"] == "inference"
    assert by_id["c1"]["category"] == "insufficient"
    assert by_id["c1"]["evidence_classes"] == ["inference"]
    assert by_id["c2"]["presented_as"] == "evidence_backed_claim"
    assert by_id["c2"]["is_inference"] is False

    bad = [
        {
            "claim_id": "bad",
            "is_inference": True,
            "presented_as": "published_evidence",
            "evidence_classes": ["published_extraction"],
        }
    ]
    assert published_evidence_violations(bad)
    with pytest.raises(ClaimGraphError):
        assert_claim_honesty(bad)


def test_annotate_research_claims_labels_unlinked_as_inference() -> None:
    rows = annotate_research_claims(
        [
            {
                "claim_id": "claim-001",
                "text": "Something without spans",
                "support_status": "supported",
                "cited_references": ["paper-1"],
            }
        ]
    )
    assert rows[0]["is_inference"] is True
    assert rows[0]["presented_as"] == "inference"
    assert rows[0]["traceable"] is True
