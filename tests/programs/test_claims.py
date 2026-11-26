"""verification — ClaimStore unit tests (P1, P4–P8 subset, A4, verified forbidden)."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest

from programs.claims import CLAIM_STATUSES, ClaimStore
from programs.events import ProgramEventStore
from programs.json_io import atomic_write_json
from programs.store import ProgramError, ProgramStore


def _program(tmp_path: Path) -> tuple[ProgramStore, ClaimStore, str]:
    programs = ProgramStore(tmp_path)
    prog = programs.create_program(title="Fleet", objective="Track claims")
    claims = ClaimStore(programs)
    return programs, claims, prog["program_id"]


def test_propose_get_list_and_version(tmp_path: Path) -> None:
    _, claims, program_id = _program(tmp_path)
    claim = claims.propose_claim(
        program_id,
        statement="Hybrid retrieval improves recall under protocol P.",
        idempotency_key="propose:1",
        created_by={"actor_kind": "operator"},
        domain_tags=["ml"],
    )
    assert claim["claim_id"].startswith("claim-")
    assert claim["status"] == "Proposed"
    assert claim["entity_version"] == 1
    assert claim["head_version"]["claim_version_id"].startswith("cver-")
    assert claim["head_version"]["content_hash"].startswith("sha256:")

    fetched = claims.get_claim(claim["claim_id"])
    assert fetched["claim_id"] == claim["claim_id"]
    assert fetched["head_version"]["statement"].startswith("Hybrid")

    listed = claims.list_claims(program_id)
    assert len(listed["claims"]) == 1

    versions = claims.list_claim_versions(claim["claim_id"])
    assert len(versions) == 1
    assert versions[0]["sequence"] == 1


def test_propose_idempotent_same_key(tmp_path: Path) -> None:
    _, claims, program_id = _program(tmp_path)
    a = claims.propose_claim(
        program_id,
        statement="Same statement",
        idempotency_key="k-same",
    )
    b = claims.propose_claim(
        program_id,
        statement="Same statement",
        idempotency_key="k-same",
    )
    assert a["claim_id"] == b["claim_id"]
    events = ProgramEventStore(claims.programs).list_events(program_id, limit=50)
    proposed = [e for e in events["events"] if e["event_type"] == "claim_proposed"]
    assert len(proposed) == 1


def test_propose_idempotency_conflict_different_body(tmp_path: Path) -> None:
    _, claims, program_id = _program(tmp_path)
    claims.propose_claim(
        program_id,
        statement="Body A",
        idempotency_key="k-conflict",
    )
    with pytest.raises(ProgramError) as exc:
        claims.propose_claim(
            program_id,
            statement="Body B",
            idempotency_key="k-conflict",
        )
    assert exc.value.code == "idempotency_conflict"


def test_add_claim_version_updates_head(tmp_path: Path) -> None:
    _, claims, program_id = _program(tmp_path)
    claim = claims.propose_claim(
        program_id,
        statement="V1 statement",
        idempotency_key="v1",
    )
    result = claims.add_claim_version(
        claim["claim_id"],
        statement="V2 statement revised",
        idempotency_key="v2",
        expect_entity_version=claim["entity_version"],
    )
    assert result["version"]["sequence"] == 2
    assert result["claim"]["head_version_id"] == result["version"]["claim_version_id"]
    assert result["claim"]["entity_version"] == 2


def test_stale_entity_version_rejected(tmp_path: Path) -> None:
    _, claims, program_id = _program(tmp_path)
    claim = claims.propose_claim(
        program_id,
        statement="Versioned",
        idempotency_key="ev-1",
    )
    with pytest.raises(ProgramError) as exc:
        claims.add_claim_version(
            claim["claim_id"],
            statement="Should fail",
            idempotency_key="ev-2",
            expect_entity_version=999,
        )
    assert exc.value.code == "concurrent_modification"


def test_relation_create_and_list(tmp_path: Path) -> None:
    _, claims, program_id = _program(tmp_path)
    a = claims.propose_claim(program_id, statement="Claim A", idempotency_key="rel-a")
    b = claims.propose_claim(program_id, statement="Claim B", idempotency_key="rel-b")
    rel = claims.create_relation(
        program_id,
        relation_kind="contradicts",
        from_claim_id=a["claim_id"],
        to_claim_id=b["claim_id"],
    )
    assert rel["relation_id"].startswith("crel-")
    assert len(claims.list_relations(a["claim_id"])) == 1
    assert rel["relation_id"] in claims.get_claim(a["claim_id"])["relation_ids"]


def test_relation_same_claim_rejected(tmp_path: Path) -> None:
    _, claims, program_id = _program(tmp_path)
    a = claims.propose_claim(program_id, statement="Solo", idempotency_key="solo")
    with pytest.raises(ProgramError) as exc:
        claims.create_relation(
            program_id,
            relation_kind="refines",
            from_claim_id=a["claim_id"],
            to_claim_id=a["claim_id"],
        )
    assert exc.value.code == "relation_same_claim"


def test_verified_forbidden_and_no_set_status(tmp_path: Path) -> None:
    _, claims, program_id = _program(tmp_path)
    claim = claims.propose_claim(program_id, statement="No verify", idempotency_key="nv")
    assert not hasattr(claims, "set_status")
    assert not hasattr(claims, "apply_decision")                                         
    assert hasattr(claims, "apply_verification_decision")
    with pytest.raises(ProgramError) as exc:
        claims.reject_status_write(claim["claim_id"], "Verified")
    assert exc.value.code == "verified_forbidden"
    with pytest.raises(ProgramError) as exc2:
        claims.reject_status_write(
            claim["claim_id"],
            "Verified",
            actor={"actor_kind": "architect"},
        )
    assert exc2.value.code == "architect_verified_forbidden"
    for status in ("Refuted", "Contested", "Inconclusive", "Verification pending"):
        with pytest.raises(ProgramError) as blocked:
            claims.reject_status_write(claim["claim_id"], status)
        assert blocked.value.code == "invalid_status_transition"
    assert claims.get_claim(claim["claim_id"])["status"] == "Proposed"
    assert "Verified" in CLAIM_STATUSES


def test_local_support_requires_link(tmp_path: Path) -> None:
    _, claims, program_id = _program(tmp_path)
    claim = claims.propose_claim(program_id, statement="Needs evidence", idempotency_key="ls-1")
    with pytest.raises(ProgramError) as exc:
        claims.transition_local_support(claim["claim_id"])
    assert exc.value.code == "evidence_link_required"


def test_local_support_with_supplied_link(tmp_path: Path) -> None:
    _, claims, program_id = _program(tmp_path)
    claim = claims.propose_claim(program_id, statement="Has link", idempotency_key="ls-2")
                                                               
    links_dir = claims.root / program_id / "links"
    links_dir.mkdir(parents=True, exist_ok=True)
    link_id = "cel-" + "a" * 16
    atomic_write_json(
        links_dir / f"{link_id}.json",
        {
            "schema_version": 1,
            "kind_doc": "claim_evidence_link",
            "link_id": link_id,
            "program_id": program_id,
            "claim_id": claim["claim_id"],
            "claim_version_id": claim["head_version_id"],
            "evidence_id": "evid-" + "b" * 16,
            "polarity": "supports",
            "active": True,
        },
    )
    supported = claims.transition_local_support(
        claim["claim_id"],
        supporting_link_ids=[link_id],
    )
    assert supported["status"] == "Supported"
    events = ProgramEventStore(claims.programs).list_events(program_id, limit=50)
    assert any(e["event_type"] == "claim_supported" for e in events["events"])


def test_concurrent_proposals_serialize(tmp_path: Path) -> None:
    _, claims, program_id = _program(tmp_path)
    results: list[dict] = []
    errors: list[BaseException] = []

    def worker(i: int) -> None:
        try:
            results.append(
                claims.propose_claim(
                    program_id,
                    statement=f"Concurrent claim {i}",
                    idempotency_key=f"conc-{i}",
                )
            )
        except BaseException as exc:  # noqa: BLE001 — collect for assertion
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert len({r["claim_id"] for r in results}) == 8
    listed = claims.list_claims(program_id, limit=50)
    assert len(listed["claims"]) == 8


def test_outbox_recovery_emits_pending_event(tmp_path: Path) -> None:
    programs, claims, program_id = _program(tmp_path)
    claim = claims.propose_claim(
        program_id,
        statement="Outbox recovery",
        idempotency_key="obx-1",
    )
    path = claims.root / f"{claim['claim_id']}.json"
    body = json.loads(path.read_text(encoding="utf-8"))
    eid = "pevt-" + "c" * 16
    body["pending_events"] = [
        {
            "event_id": eid,
            "event_type": "claim_updated",
            "program_id": program_id,
            "seat_id": None,
            "task_id": None,
            "attempt_id": None,
            "payload": {
                "claim_id": claim["claim_id"],
                "entity_version": body["entity_version"],
                "correlation_id": "recovery-test",
            },
        }
    ]
    body["audit_pending"] = True
    atomic_write_json(path, body)

    recovered = claims.get_claim(claim["claim_id"])
    assert recovered["audit_pending"] is False
    events = ProgramEventStore(programs).list_events(program_id, limit=100)
    assert any(e["event_id"] == eid for e in events["events"])
    # Duplicate recovery is idempotent.
    claims.get_claim(claim["claim_id"])
    again = ProgramEventStore(programs).list_events(program_id, limit=100)
    assert len([e for e in again["events"] if e["event_id"] == eid]) == 1


def test_corrupt_claim_json(tmp_path: Path) -> None:
    _, claims, program_id = _program(tmp_path)
    claim = claims.propose_claim(program_id, statement="X", idempotency_key="corrupt")
    path = claims.root / f"{claim['claim_id']}.json"
    path.write_text("{not-json", encoding="utf-8")
    with pytest.raises(ProgramError) as exc:
        claims.get_claim(claim["claim_id"])
    assert exc.value.code == "corrupt_claim"


def test_require_claim_version_lookup(tmp_path: Path) -> None:
    _, claims, program_id = _program(tmp_path)
    claim = claims.propose_claim(program_id, statement="Lookup", idempotency_key="look")
    row = claims.require_claim_version(
        program_id, claim["claim_id"], claim["head_version_id"]
    )
    assert row["claim_id"] == claim["claim_id"]
    with pytest.raises(ProgramError) as exc:
        claims.require_claim_version(program_id, claim["claim_id"], "cver-" + "0" * 16)
    assert exc.value.code == "claim_version_not_found"
