"""Software-first wet-lab / instrument adapters ."""

from instruments.mock_plate_reader import ingest_physical_artifact, mock_plate_reader_read
from instruments.physical_artifact import PhysicalInstrumentRecord, validate_physical_instrument_record

__all__ = [
    "PhysicalInstrumentRecord",
    "ingest_physical_artifact",
    "mock_plate_reader_read",
    "validate_physical_instrument_record",
]
