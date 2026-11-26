"""Mock plate-reader connector with fixtures ."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from instruments.physical_artifact import PhysicalInstrumentRecord
from science.independent_validation import canonical_fingerprint

FIXTURE_DIR = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "instruments"


def mock_plate_reader_read(*, well: str = "A1", use_fixture: bool = True) -> dict[str, Any]:
    """Return a sealed mock absorbance reading (not a physical lab claim)."""
    payload = {"well": well, "absorbance": 0.42, "wavelength_nm": 450, "source": "mock_plate_reader"}
    if use_fixture:
        path = FIXTURE_DIR / "plate_reader_a1.json"
        if path.is_file():
            payload = json.loads(path.read_text(encoding="utf-8"))
    digest = canonical_fingerprint(payload)
    record = PhysicalInstrumentRecord(
        instrument_id="instruments.mock_plate_reader",
        operator_label="software_fixture",
        digest=digest,
        custody_chain=["mock_fixture", "arc_ingest"],
        physical_experiment=False,
        arc_operates_wet_lab=False,
        notes=[
            "Software-first adapter. ARC does not operate a wet-lab.",
            "physical_experiment=true only when authenticated partner ingest is used.",
        ],
    )
    body = record.record()
    body["payload"] = payload
    body["visualization_mode"] = "physical_ingest" if record.physical_experiment else "simulation"
    return body


def ingest_physical_artifact(
    *,
    instrument_id: str,
    operator_label: str,
    payload: dict[str, Any],
    custody_chain: list[str],
    authenticated_partner: bool = False,
) -> dict[str, Any]:
    digest = canonical_fingerprint(payload)
    record = PhysicalInstrumentRecord(
        instrument_id=instrument_id,
        operator_label=operator_label,
        digest=digest,
        custody_chain=custody_chain,
        physical_experiment=bool(authenticated_partner),
        arc_operates_wet_lab=False,
        notes=["Partner lab may push sealed records; ARC is not the wet-lab operator."],
    )
    body = record.record()
    body["payload"] = payload
    body["visualization_mode"] = "physical_ingest" if authenticated_partner else "simulation"
    return body
