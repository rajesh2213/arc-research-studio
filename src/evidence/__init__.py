"""EvidenceStore and claim-graph helpers ."""

from __future__ import annotations

from evidence.claim_graph import (
    ClaimGraphError,
    annotate_research_claims,
    assert_claim_honesty,
    published_evidence_violations,
    refuse_inference_as_published,
)
from evidence.literature_bridge import (
    attach_store_provenance,
    ingest_paper_catalog_hits,
    ingest_retrieval_passages,
)
from evidence.store import EvidenceStore, content_digest

__all__ = [
    "ClaimGraphError",
    "EvidenceStore",
    "annotate_research_claims",
    "assert_claim_honesty",
    "attach_store_provenance",
    "content_digest",
    "ingest_paper_catalog_hits",
    "ingest_retrieval_passages",
    "published_evidence_violations",
    "refuse_inference_as_published",
]
