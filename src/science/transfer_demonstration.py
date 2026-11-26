"""Bounded FU-02 transfer demonstration.

Runs the shared research engine against the FU-04 molecular fixture — a different
representation from the D3 sorting-comparison programs — and records what moved
unchanged versus what the domain capability supplied.

This is not a held-out discovery claim and not evidence of general cross-domain
scientific discovery. Two domains are not universal coverage.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from capabilities.invocation import CapabilityInvoker, bound_from_manifest
from capabilities.selection import shared_engine_source_violations
from persistence.repository import canonical_fingerprint
from science.molecular_fixture import CAPABILITY_ID as MOLECULAR_ID
from science.molecular_fixture import FIXTURE_ID, accept_fixture, molecular_manifest

TRANSFER_RECORD_VERSION = "1.0.0"
SOURCE_DOMAIN = "computer_science"
TARGET_DOMAIN = "molecular"
SHARED_ENGINE_PATH = Path(__file__).resolve().parents[1] / "agents" / "research_graph.py"

_LIMITATIONS = (
    "This transfer record covers one scripted development run on the water fixture.",
    "It is not a held-out discovery claim and not Stage 3 cross-domain discovery.",
    "Two domains are not general scientific discovery.",
    "The molecular composition check is synthetic; rendering is not empirical validity.",
)


def transfer_record(*, envelope: Any, document: dict[str, Any]) -> dict[str, Any]:
    """Build the FU-02 transfer record from one successful molecular envelope."""
    graph_source = SHARED_ENGINE_PATH.read_text(encoding="utf-8")
    violations = shared_engine_source_violations(graph_source)
    body = {
        "format": "arc.transfer_record",
        "format_version": 1,
        "record_version": TRANSFER_RECORD_VERSION,
        "source_domain": SOURCE_DOMAIN,
        "target_domain": TARGET_DOMAIN,
        "problem": {
            "statement": "Check the declared water fixture composition and store its angstrom structure.",
            "fixture_id": FIXTURE_ID,
            "capability_id": MOLECULAR_ID,
            "not_a_claim": "Not a held-out discovery; not empirical chemical validity.",
        },
        "unchanged_shared_engine": [
            "Research graph orchestration and intake routing",
            "CapabilityInvoker envelope (validation, fingerprints, typed failure)",
            "Permission and execution-class checks (Policy A)",
            "BG-04 in-process resource limits declared on the manifest",
            "ArtifactStore persistence and content fingerprints",
            "Unified research report envelope and provenance fields",
            "CP-05 shared-engine source check (no domain flags in the graph)",
        ],
        "domain_capability_supplied": [
            "Water fixture request schema and refusal of other fixtures",
            "Declared geometric model and conventional atomic weights",
            "Composition correctness check against 18.015 dalton",
            "Molecular structure scientific document (atoms, bonds, units)",
            "Synthetic-fixture evidence class and limitation text",
        ],
        "engine_changes": [],
        "evidence": {
            "envelope_ok": bool(getattr(envelope, "ok", False)),
            "capability_id": getattr(envelope, "capability_id", None),
            "input_fingerprint": getattr(envelope, "input_fingerprint", None),
            "output_fingerprint": getattr(envelope, "output_fingerprint", None),
            "document_fingerprint": document.get("content_fingerprint"),
            "composition_passed": document.get("payload", {}).get("checks", [{}])[0].get("passed"),
            "shared_engine_source_violations": violations,
        },
        "limitations": list(_LIMITATIONS),
    }
    body["record_fingerprint"] = canonical_fingerprint(body)
    return body


def run_transfer_demonstration(authorizer: Any = None) -> dict[str, Any]:
    """Invoke FU-04 through the CP-03 envelope and return the transfer record.

    Callers that need Policy A must supply a live registered-computation binding
    (or rely on a test autouse grant). The experiment execution budget stays zero.
    """
    invoker = CapabilityInvoker(authorizer=authorizer)
    envelope = invoker.invoke(
        bound_from_manifest(molecular_manifest(), accept_fixture),
        {"fixture": FIXTURE_ID},
    )
    if not envelope.ok:
        return {
            "status": "refused",
            "reason": envelope.failure_class or "refused",
            "envelope": envelope.as_body(),
            "limitations": list(_LIMITATIONS),
        }
    document = envelope.result
    record = transfer_record(envelope=envelope, document=document)
    return {
        "status": "completed",
        "document": document,
        "transfer_record": record,
        "limitations": list(_LIMITATIONS),
    }
