""" — software-first wet-lab adapters."""

from __future__ import annotations

from instruments.mock_plate_reader import ingest_physical_artifact, mock_plate_reader_read
from instruments.physical_artifact import validate_physical_instrument_record


def test_mock_plate_reader_is_simulation() -> None:
    body = mock_plate_reader_read(well="A1")
    assert body["arc_operates_wet_lab"] is False
    assert body["physical_experiment"] is False
    assert body["visualization_mode"] == "simulation"
    assert body["kind"] == "physical_instrument_record"
    validate_physical_instrument_record(
        {
            "kind": body["kind"],
            "schema_version": body["schema_version"],
            "instrument_id": body["instrument_id"],
            "operator_label": body["operator_label"],
            "digest": body["digest"],
            "custody_chain": body["custody_chain"],
            "media_type": body["media_type"],
            "physical_experiment": body["physical_experiment"],
            "arc_operates_wet_lab": body["arc_operates_wet_lab"],
            "notes": body["notes"],
        }
    )


def test_authenticated_partner_sets_physical_ingest() -> None:
    body = ingest_physical_artifact(
        instrument_id="partner.plate",
        operator_label="partner_lab",
        payload={"well": "B2", "absorbance": 0.1},
        custody_chain=["partner", "arc_ingest"],
        authenticated_partner=True,
    )
    assert body["physical_experiment"] is True
    assert body["visualization_mode"] == "physical_ingest"
    assert body["arc_operates_wet_lab"] is False
