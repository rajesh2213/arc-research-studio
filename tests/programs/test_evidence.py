"""verification — EvidenceStore unit tests (create/link/provenance/role_class)."""

from __future__ import annotations

from pathlib import Path

import pytest

from programs.claims import ClaimStore
from programs.evidence import EvidenceStore
from programs.events import ProgramEventStore
from programs.store import ProgramError, ProgramStore


def _stack(tmp_path: Path) -> tuple[ProgramStore, ClaimStore, EvidenceStore, str]:
    programs = ProgramStore(tmp_path)
    prog = programs.create_program(title="Ev", objective="Evidence ledger")
    claims = ClaimStore(programs)
    evidence = EvidenceStore(programs, claim_lookup=claims)
    return programs, claims, evidence, prog["program_id"]


def test_create_source_and_evidence(tmp_path: Path) -> None:
    _, _, evidence, program_id = _stack(tmp_path)
    source = evidence.create_source(
        program_id,
        origin_kind="doi",
        canonical_key="doi:10.1/example",
        idempotency_key="src-1",
        doi="10.1/example",
        snapshot={"digest": "sha256:" + "a" * 64, "capture_method": "connector_fetch"},
    )
    assert source["source_id"].startswith("esrc-")

    evid = evidence.create_evidence(
        program_id,
        kind="passage_quote",
        role_class="original",
        idempotency_key="ev-1",
        source_ids=[source["source_id"]],
        spans=[
            {
                "source_id": source["source_id"],
                "quote": "exact contiguous excerpt for recall",
                "locator": {"page": 1, "char_start": 0, "char_end": 10},
            }
        ],
        created_by={"actor_type": "operator", "actor_id": "op-1"},
    )
    assert evid["evidence_id"].startswith("evid-")
    assert evid["role_class"] == "original"
    assert evid["content_digest"].startswith("sha256:")
    assert evid["spans"][0]["span_id"].startswith("espan-")

    fetched = evidence.get_evidence(program_id, evid["evidence_id"])
    assert fetched["evidence_id"] == evid["evidence_id"]


def test_evidence_idempotent_create(tmp_path: Path) -> None:
    _, _, evidence, program_id = _stack(tmp_path)
    a = evidence.create_evidence(
        program_id,
        kind="operator_upload",
        role_class="original",
        idempotency_key="idem-ev",
        content_ref={"storage": "inline", "inline_text": "blob"},
    )
    b = evidence.create_evidence(
        program_id,
        kind="operator_upload",
        role_class="original",
        idempotency_key="idem-ev",
        content_ref={"storage": "inline", "inline_text": "blob"},
    )
    assert a["evidence_id"] == b["evidence_id"]


def test_derived_finding_requires_derived_role(tmp_path: Path) -> None:
    _, _, evidence, program_id = _stack(tmp_path)
    with pytest.raises(ProgramError) as exc:
        evidence.create_evidence(
            program_id,
            kind="derived_finding",
            role_class="original",
            idempotency_key="bad-derived",
            content_ref={"storage": "inline", "inline_text": "summary"},
        )
    assert exc.value.code == "role_class_promotion_forbidden"


def test_role_class_promotion_forbidden(tmp_path: Path) -> None:
    _, _, evidence, program_id = _stack(tmp_path)
    evid = evidence.create_evidence(
        program_id,
        kind="derived_finding",
        role_class="derived",
        idempotency_key="derived-1",
        content_ref={"storage": "inline", "inline_text": "interp"},
        derived_from_evidence_ids=[],
    )
    assert "ungrounded_derived" in evid["security_flags"]
    with pytest.raises(ProgramError) as exc:
        evidence.promote_role_class(program_id, evid["evidence_id"], "original")
    assert exc.value.code == "role_class_promotion_forbidden"


def test_link_evidence_to_claim_and_cache(tmp_path: Path) -> None:
    _, claims, evidence, program_id = _stack(tmp_path)
    claim = claims.propose_claim(
        program_id,
        statement="Linked claim",
        idempotency_key="link-claim",
    )
    evid = evidence.create_evidence(
        program_id,
        kind="passage_quote",
        role_class="original",
        idempotency_key="link-ev",
        content_ref={"storage": "inline", "inline_text": "quote text"},
        spans=[{"quote": "quote text"}],
    )
    link = evidence.link_evidence(
        program_id,
        claim_id=claim["claim_id"],
        claim_version_id=claim["head_version_id"],
        evidence_id=evid["evidence_id"],
        polarity="supports",
    )
    assert link["link_id"].startswith("cel-")
    assert link["polarity"] == "supports"

    refreshed = claims.get_claim(claim["claim_id"])
    assert evid["evidence_id"] in refreshed["evidence_ids"]
    assert refreshed["status"] == "Supported"

    events = ProgramEventStore(claims.programs).list_events(program_id, limit=100)
    types = {e["event_type"] for e in events["events"]}
    assert "evidence_linked" in types
    assert "claim_supported" in types
    assert "claim_verified" not in types


def test_link_unknown_claim_version(tmp_path: Path) -> None:
    _, claims, evidence, program_id = _stack(tmp_path)
    claim = claims.propose_claim(program_id, statement="X", idempotency_key="x")
    evid = evidence.create_evidence(
        program_id,
        kind="operator_upload",
        role_class="original",
        idempotency_key="y",
        content_ref={"storage": "inline", "inline_text": "z"},
    )
    with pytest.raises(ProgramError) as exc:
        evidence.link_evidence(
            program_id,
            claim_id=claim["claim_id"],
            claim_version_id="cver-" + "f" * 16,
            evidence_id=evid["evidence_id"],
            polarity="supports",
        )
    assert exc.value.code == "claim_version_not_found"


def test_unlink_and_invalidate(tmp_path: Path) -> None:
    _, claims, evidence, program_id = _stack(tmp_path)
    claim = claims.propose_claim(program_id, statement="U", idempotency_key="u")
    evid = evidence.create_evidence(
        program_id,
        kind="operator_upload",
        role_class="original",
        idempotency_key="ui",
        content_ref={"storage": "inline", "inline_text": "body"},
    )
    link = evidence.link_evidence(
        program_id,
        claim_id=claim["claim_id"],
        claim_version_id=claim["head_version_id"],
        evidence_id=evid["evidence_id"],
        polarity="cited_only",
        auto_local_support=False,
    )
    unlinked = evidence.unlink_evidence(program_id, link["link_id"], reason="withdrawn")
    assert unlinked["active"] is False

    invalidated = evidence.invalidate_evidence(
        program_id,
        evid["evidence_id"],
        reason_code="operator_withdrawn",
    )
    assert invalidated["invalidated"] is True

    with pytest.raises(ProgramError) as exc:
        evidence.link_evidence(
            program_id,
            claim_id=claim["claim_id"],
            claim_version_id=claim["head_version_id"],
            evidence_id=evid["evidence_id"],
            polarity="supports",
            idempotency_key="after-invalidate",
        )
    assert exc.value.code == "evidence_invalidated"


def test_circular_citation_detected(tmp_path: Path) -> None:
    _, _, evidence, program_id = _stack(tmp_path)
    a = evidence.create_evidence(
        program_id,
        kind="derived_finding",
        role_class="derived",
        idempotency_key="circ-a",
        content_ref={"storage": "inline", "inline_text": "A"},
    )
    b = evidence.create_evidence(
        program_id,
        kind="derived_finding",
        role_class="derived",
        idempotency_key="circ-b",
        content_ref={"storage": "inline", "inline_text": "B"},
        derived_from_evidence_ids=[a["evidence_id"]],
    )
                                                                        
    evidence.create_evidence(
        program_id,
        kind="derived_finding",
        role_class="derived",
        idempotency_key="circ-c",
        content_ref={"storage": "inline", "inline_text": "C"},
        derived_from_evidence_ids=[b["evidence_id"]],
    )
                                                                      
                                                                           
                                                                             
                                                                            
                                                                           
                                                                         
                                                                      
    with pytest.raises(ProgramError):
                                                                           
                                                                                        
                                                                              
                                                                             
                                                                                   
                                                               
                                                                               
        evidence._assert_no_cycle_unlocked(  # noqa: SLF001
            program_id,
            a["evidence_id"],
            [b["evidence_id"]],
        )


def test_provenance_appended_on_create(tmp_path: Path) -> None:
    programs, _, evidence, program_id = _stack(tmp_path)
    evid = evidence.create_evidence(
        program_id,
        kind="operator_upload",
        role_class="original",
        idempotency_key="prov-1",
        content_ref={"storage": "inline", "inline_text": "bytes"},
    )
    events = ProgramEventStore(programs).list_events(program_id, limit=50)
    assert any(e["event_type"] == "evidence_created" for e in events["events"])
    assert any(e["event_type"] == "provenance_appended" for e in events["events"])
    assert evid["evidence_id"]
