"""Stable ID / fingerprint helpers for graph persistence."""

from __future__ import annotations

import hashlib
import json

from knowledge_graph.models import Evidence


def stable_hash(*parts: str) -> str:
    payload = json.dumps(parts, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def evidence_fingerprint(evidence: Evidence) -> str:
    return hashlib.sha256(evidence.quote.strip().encode("utf-8")).hexdigest()
