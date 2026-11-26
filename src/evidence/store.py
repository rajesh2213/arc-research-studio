"""In-memory EvidenceStore with digests and cache/live provenance . Persistence is a JSON snapshot suitable for run artifacts. The store does not
call the network and does not enable live scholarly connectors."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from contracts.evidence import (
    Claim,
    ContradictionSet,
    EvidenceSpan,
    Inference,
    ParsedDocument,
    SourceDocument,
    SourceHit,
    claim_is_traceable,
)

STORE_KIND = "arc.evidence_store"
STORE_VERSION = 1


def content_digest(payload: Any) -> str:
    """SHA-256 of canonical JSON for stable content addressing."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def canonical_fingerprint(payload: Any) -> str:
    """Stable fingerprint compatible with science.independent_validation.canonical_fingerprint."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class EvidenceStore:
    """Distinguishes discovered → retrieved → parsed → span → claim/inference."""

    def __init__(self) -> None:
        self.hits: dict[str, SourceHit] = {}
        self.documents: dict[str, SourceDocument] = {}
        self.parsed: dict[str, ParsedDocument] = {}
        self.spans: dict[str, EvidenceSpan] = {}
        self.claims: dict[str, Claim] = {}
        self.contradictions: dict[str, ContradictionSet] = {}
        self.inferences: dict[str, Inference] = {}

    def add_hit(self, hit: SourceHit | dict[str, Any]) -> SourceHit:
        record = hit if isinstance(hit, SourceHit) else SourceHit.model_validate(hit)
        self.hits[record.hit_id] = record
        return record

    def add_document(self, document: SourceDocument | dict[str, Any]) -> SourceDocument:
        record = document if isinstance(document, SourceDocument) else SourceDocument.model_validate(document)
        if record.hit_id not in self.hits:
            raise ValueError(f"document {record.document_id} references unknown hit {record.hit_id}")
        self.documents[record.document_id] = record
        return record

    def add_parsed(self, parsed: ParsedDocument | dict[str, Any]) -> ParsedDocument:
        record = parsed if isinstance(parsed, ParsedDocument) else ParsedDocument.model_validate(parsed)
        if record.document_id not in self.documents:
            raise ValueError(f"parsed {record.parsed_id} references unknown document {record.document_id}")
        self.parsed[record.parsed_id] = record
        return record

    def add_span(self, span: EvidenceSpan | dict[str, Any]) -> EvidenceSpan:
        record = span if isinstance(span, EvidenceSpan) else EvidenceSpan.model_validate(span)
        if record.document_id not in self.documents:
            raise ValueError(f"span {record.span_id} references unknown document {record.document_id}")
        self.spans[record.span_id] = record
        return record

    def add_claim(self, claim: Claim | dict[str, Any], *, require_traceable: bool = True) -> Claim:
        record = claim if isinstance(claim, Claim) else Claim.model_validate(claim)
        if require_traceable and not claim_is_traceable(record):
            raise ValueError(f"claim {record.claim_id} is not traceable: link evidence spans or mark is_inference")
        for span_id in record.evidence_span_ids:
            if span_id not in self.spans and not record.is_inference:
                raise ValueError(f"claim {record.claim_id} references unknown span {span_id}")
        self.claims[record.claim_id] = record
        return record

    def add_contradiction(self, item: ContradictionSet | dict[str, Any]) -> ContradictionSet:
        record = item if isinstance(item, ContradictionSet) else ContradictionSet.model_validate(item)
        for claim_id in record.claim_ids:
            if claim_id not in self.claims:
                raise ValueError(f"contradiction {record.set_id} references unknown claim {claim_id}")
        self.contradictions[record.set_id] = record
        return record

    def add_inference(self, item: Inference | dict[str, Any]) -> Inference:
        record = item if isinstance(item, Inference) else Inference.model_validate(item)
        self.inferences[record.inference_id] = record
        return record

    def snapshot(self) -> dict[str, Any]:
        body = {
            "kind": STORE_KIND,
            "schema_version": STORE_VERSION,
            "hits": [item.model_dump(mode="json") for item in self.hits.values()],
            "documents": [item.model_dump(mode="json") for item in self.documents.values()],
            "parsed": [item.model_dump(mode="json") for item in self.parsed.values()],
            "spans": [item.model_dump(mode="json") for item in self.spans.values()],
            "claims": [item.model_dump(mode="json") for item in self.claims.values()],
            "contradictions": [item.model_dump(mode="json") for item in self.contradictions.values()],
            "inferences": [item.model_dump(mode="json") for item in self.inferences.values()],
            "counts": {
                "hits": len(self.hits),
                "documents": len(self.documents),
                "parsed": len(self.parsed),
                "spans": len(self.spans),
                "claims": len(self.claims),
                "contradictions": len(self.contradictions),
                "inferences": len(self.inferences),
            },
        }
        body["fingerprint"] = canonical_fingerprint({key: value for key, value in body.items() if key != "fingerprint"})
        return body

    @classmethod
    def from_snapshot(cls, data: dict[str, Any]) -> "EvidenceStore":
        if not isinstance(data, dict) or data.get("kind") != STORE_KIND:
            raise ValueError("not an evidence store snapshot")
        store = cls()
        for item in data.get("hits") or []:
            store.add_hit(item)
        for item in data.get("documents") or []:
            store.add_document(item)
        for item in data.get("parsed") or []:
            store.add_parsed(item)
        for item in data.get("spans") or []:
            store.add_span(item)
        for item in data.get("claims") or []:
            store.add_claim(item, require_traceable=False)
        for item in data.get("contradictions") or []:
            store.add_contradiction(item)
        for item in data.get("inferences") or []:
            store.add_inference(item)
        return store

    def fingerprint(self) -> str:
        return str(self.snapshot()["fingerprint"])

    def summary(self) -> dict[str, Any]:
        """Compact counts + fingerprint for tool/report sidecars (not the full snapshot)."""
        return {
            "kind": STORE_KIND,
            "schema_version": STORE_VERSION,
            "counts": {
                "hits": len(self.hits),
                "documents": len(self.documents),
                "parsed": len(self.parsed),
                "spans": len(self.spans),
                "claims": len(self.claims),
                "contradictions": len(self.contradictions),
                "inferences": len(self.inferences),
            },
            "fingerprint": self.fingerprint(),
        }
