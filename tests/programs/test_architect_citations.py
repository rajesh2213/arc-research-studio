"""verification — Architect synthesis snapshots claim versions and stays unverified."""

from __future__ import annotations

import json
from pathlib import Path

from programs.architect import ArchitectStore
from programs.claims import CLAIM_KIND, ClaimStore
from programs.store import ProgramStore


def test_synthesis_snapshots_claim_version_and_stays_unverified(tmp_path: Path) -> None:
    programs = ProgramStore(tmp_path)
    program = programs.create_program(
        title="Citations",
        objective="Cite the ledger without verifying it",
        status="active",
    )
    program_id = program["program_id"]
    claims = ClaimStore(programs)
    proposed = claims.propose_claim(
        program_id,
        statement="Recall improved.",
        idempotency_key="cite-1",
    )
    architect = ArchitectStore(programs)
    architect.enable(program_id, mandate="Read claims. Do not mark Verified.")
    draft = architect.draft_synthesis(program_id)
    assert draft["verified"] is False
    assert "not a Verified" in draft["uncertainty"]
    citations = draft["claim_citations"]
    assert len(citations) == 1
    assert citations[0]["claim_id"] == proposed["claim_id"]
    assert citations[0]["claim_version_id"] == proposed["head_version_id"]
    assert citations[0]["status"] == "Proposed"

    verified_id = "claim-verifiedsnap0001"
    verified_version = "cver-verifiedsnap0001"
    row = {
        "kind": CLAIM_KIND,
        "claim_id": verified_id,
        "program_id": program_id,
        "status": "Verified",
        "head_version_id": verified_version,
        "entity_version": 4,
    }
    path = programs.root / "claims" / f"{verified_id}.json"
    path.write_text(json.dumps(row), encoding="utf-8")

    again = architect.draft_synthesis(program_id)
    assert again["verified"] is False
    by_id = {item["claim_id"]: item for item in again["claim_citations"]}
    assert by_id[verified_id]["claim_version_id"] == verified_version
    assert by_id[verified_id]["status"] == "Verified"
    assert again["verified"] is False
    for stored in architect.list_synthesis(program_id):
        assert stored["verified"] is False
