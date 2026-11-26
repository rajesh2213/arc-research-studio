"""FU-02: bounded transfer demonstration on the FU-04 molecular fixture."""

from __future__ import annotations

from pathlib import Path

from capabilities.selection import shared_engine_source_violations
from science.molecular_fixture import CAPABILITY_ID, EXPECTED_MASS, FIXTURE_ID
from science.transfer_demonstration import (
    SOURCE_DOMAIN,
    TARGET_DOMAIN,
    run_transfer_demonstration,
)


def test_transfer_demonstration_runs_fu04_through_shared_envelope() -> None:
    outcome = run_transfer_demonstration()
    assert outcome["status"] == "completed"
    document = outcome["document"]
    assert document["provenance"]["capability_id"] == CAPABILITY_ID
    assert document["payload"]["checks"][0]["passed"] is True
    assert document["payload"]["checks"][0]["expected"] == str(EXPECTED_MASS)
    record = outcome["transfer_record"]
    assert record["source_domain"] == SOURCE_DOMAIN
    assert record["target_domain"] == TARGET_DOMAIN
    assert record["problem"]["fixture_id"] == FIXTURE_ID
    assert record["evidence"]["envelope_ok"] is True
    assert record["evidence"]["composition_passed"] is True
    assert record["evidence"]["shared_engine_source_violations"] == []
    assert record["engine_changes"] == []
    assert "Research graph orchestration" in " ".join(record["unchanged_shared_engine"])
    assert any("composition" in item.lower() for item in record["domain_capability_supplied"])
    text = " ".join(record["limitations"]).lower()
    assert "not a held-out discovery" in text
    assert "not general scientific discovery" in text
    assert record["record_fingerprint"]


def test_shared_engine_source_check_still_passes_for_fu02() -> None:
    source = (Path(__file__).resolve().parents[2] / "src" / "agents" / "research_graph.py").read_text(encoding="utf-8")
    assert shared_engine_source_violations(source) == []
    assert "molecular_fixture" not in source
    assert "transfer_demonstration" not in source
