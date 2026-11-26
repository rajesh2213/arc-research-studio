"""verification + verification Lead integration: shared lock, outbox, link validity, no Verified."""

from __future__ import annotations

import importlib
import threading
from pathlib import Path

import pytest

from programs.claims import ClaimStore
from programs.evidence import EvidenceStore
from programs.events import PROGRAM_EVENT_TYPES, ProgramEventStore
from programs.store import ProgramError, ProgramStore


def _stack(tmp_path: Path) -> tuple[ProgramStore, ClaimStore, EvidenceStore, str]:
    programs = ProgramStore(tmp_path)
    prog = programs.create_program(title="Integration", objective="verification/2")
    claims = ClaimStore(programs)
    evidence = EvidenceStore(programs, claim_lookup=claims)
    return programs, claims, evidence, prog["program_id"]


def test_shared_lock_identity(tmp_path: Path) -> None:
    programs, claims, evidence, _ = _stack(tmp_path)
    assert claims.programs is programs
    assert evidence.programs is programs
    assert claims.programs._lock is evidence.programs._lock  # noqa: SLF001


def test_concurrent_claim_and_evidence_ops(tmp_path: Path) -> None:
    _, claims, evidence, program_id = _stack(tmp_path)
    claim = claims.propose_claim(
        program_id,
        statement="Concurrent target",
        idempotency_key="int-claim",
    )
    errors: list[BaseException] = []

    def propose_more(i: int) -> None:
        try:
            claims.propose_claim(
                program_id,
                statement=f"Extra {i}",
                idempotency_key=f"extra-{i}",
            )
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    def attach(i: int) -> None:
        try:
            evid = evidence.create_evidence(
                program_id,
                kind="operator_upload",
                role_class="original",
                idempotency_key=f"ev-attach-{i}",
                content_ref={"storage": "inline", "inline_text": f"body-{i}"},
            )
            evidence.link_evidence(
                program_id,
                claim_id=claim["claim_id"],
                claim_version_id=claim["head_version_id"],
                evidence_id=evid["evidence_id"],
                polarity="supports" if i == 0 else "cited_only",
                idempotency_key=f"link-{i}",
                auto_local_support=(i == 0),
            )
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=propose_more, args=(i,)) for i in range(4)]
    threads += [threading.Thread(target=attach, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    links = evidence.list_links_for_claim(program_id, claim["claim_id"])
    assert len(links) == 4
    refreshed = claims.get_claim(claim["claim_id"])
    assert refreshed["status"] == "Supported"
    assert len(refreshed["evidence_ids"]) == 4


def test_link_requires_valid_claim_version(tmp_path: Path) -> None:
    _, claims, evidence, program_id = _stack(tmp_path)
    claim = claims.propose_claim(program_id, statement="Pin", idempotency_key="pin")
    evid = evidence.create_evidence(
        program_id,
        kind="operator_upload",
        role_class="original",
        idempotency_key="pin-ev",
        content_ref={"storage": "inline", "inline_text": "x"},
    )
    with pytest.raises(ProgramError) as exc:
        evidence.link_evidence(
            program_id,
            claim_id=claim["claim_id"],
            claim_version_id="cver-" + "e" * 16,
            evidence_id=evid["evidence_id"],
            polarity="supports",
        )
    assert exc.value.code == "claim_version_not_found"


def test_no_verified_path_in_f4_1_f4_2(tmp_path: Path) -> None:
    """Claim/Evidence ops alone never emit Verified; DecisionService is sole path (verification)."""
    _, claims, evidence, program_id = _stack(tmp_path)
    claim = claims.propose_claim(program_id, statement="Never verified", idempotency_key="nv")
    evid = evidence.create_evidence(
        program_id,
        kind="passage_quote",
        role_class="original",
        idempotency_key="nv-ev",
        content_ref={"storage": "inline", "inline_text": "support"},
        spans=[{"quote": "support"}],
    )
    evidence.link_evidence(
        program_id,
        claim_id=claim["claim_id"],
        claim_version_id=claim["head_version_id"],
        evidence_id=evid["evidence_id"],
        polarity="supports",
    )
    final = claims.get_claim(claim["claim_id"])
    assert final["status"] == "Supported"
    assert final["status"] != "Verified"
    with pytest.raises(ProgramError) as exc:
        claims.reject_status_write(claim["claim_id"], "Verified")
    assert exc.value.code == "verified_forbidden"

    events = ProgramEventStore(claims.programs).list_events(program_id, limit=200)
    assert not any(e["event_type"] == "claim_verified" for e in events["events"])

                                                                                            
    decision_mod = importlib.import_module("programs.verification_decision")
    assert hasattr(decision_mod, "VerificationDecisionService")
    assert not hasattr(claims, "set_status")


def test_event_allowlist_includes_f4_types() -> None:
    required = {
        "claim_proposed",
        "claim_version_created",
        "claim_supported",
        "claim_verified",
        "evidence_created",
        "evidence_linked",
        "provenance_appended",
    }
    assert required <= PROGRAM_EVENT_TYPES


def test_multiprocess_writer_unsupported_documentation(tmp_path: Path) -> None:
    """Two ProgramStore instances do not share a lock — unsupported for writers.

    This test documents Gate 1: in-process separate instances each have their
    own ``threading.Lock``. verification v1 requires a single cached ProgramStore per
    workspace (application composition). Multi-process writers remain unsupported.
    """
    a = ProgramStore(tmp_path)
    b = ProgramStore(tmp_path)
    assert a._lock is not b._lock  # noqa: SLF001
                                                                               
                                                                         
    prog = a.create_program(title="Doc", objective="single-writer")
    claims_a = ClaimStore(a)
    claims_b = ClaimStore(b)
    claim = claims_a.propose_claim(
        prog["program_id"],
        statement="Only safe under one lock",
        idempotency_key="single",
    )
                                                                            
    loaded = claims_b.get_claim(claim["claim_id"])
    assert loaded["claim_id"] == claim["claim_id"]


def test_outbox_recovery_across_domains(tmp_path: Path) -> None:
    programs, claims, evidence, program_id = _stack(tmp_path)
    claim = claims.propose_claim(program_id, statement="Outbox", idempotency_key="ob")
    evid = evidence.create_evidence(
        program_id,
        kind="operator_upload",
        role_class="original",
        idempotency_key="ob-ev",
        content_ref={"storage": "inline", "inline_text": "payload"},
    )
                                     
    from programs.json_io import atomic_write_json
    import json

    path = evidence._evidence_path(program_id, evid["evidence_id"])  # noqa: SLF001
    body = json.loads(path.read_text(encoding="utf-8"))
    eid = "pevt-" + "d" * 16
    body["pending_events"] = [
        {
            "event_id": eid,
            "event_type": "evidence_accessibility_changed",
            "program_id": program_id,
            "seat_id": None,
            "task_id": None,
            "attempt_id": None,
            "payload": {
                "evidence_id": evid["evidence_id"],
                "from": "available",
                "to": "available",
                "entity_version": body["entity_version"],
            },
        }
    ]
    body["audit_pending"] = True
    atomic_write_json(path, body)

    recovered = evidence.get_evidence(program_id, evid["evidence_id"])
    assert recovered["audit_pending"] is False
    events = ProgramEventStore(programs).list_events(program_id, limit=100)
    assert any(e["event_id"] == eid for e in events["events"])
                                                   
    assert claims.get_claim(claim["claim_id"])["status"] in {"Proposed", "Supported"}
