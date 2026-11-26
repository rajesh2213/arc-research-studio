"""Scientific documents are validated JSON inside the existing artifact store."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from agents.research_refinement import RefinementPolicy
from config.workspace import init_workspace
from persistence.workspace_store import open_workspace_store
from science.scientific_document import (
    ScientificDocumentError,
    document_bytes,
    read_document,
    seal_document,
    stored_kind,
)

_POLICY = RefinementPolicy().model_dump()
_RUN = "run-scidoc0001"


def _table() -> dict[str, Any]:
    return {
        "format": "arc.scientific_document",
        "format_version": 1,
        "representation": "table",
        "title": "A small table",
        "evidence_class": "computed_representation",
        "coordinate_system": None,
        "units": {"value": "count"},
        "limitations": ["This table is a computed representation, not an independent measurement."],
        "provenance": {
            "capability_id": "registered_operations:molecular",
            "capability_version": "1.0.0",
            "input_fingerprint": "a" * 64,
            "producer": "molecular_fixture",
        },
        "payload": {"columns": ["label", "value"], "rows": [["one", 1]]},
    }


def test_a_document_round_trips_and_keeps_its_fingerprint() -> None:
    sealed = seal_document(_table())
    again = seal_document(_table())
    assert sealed == again
    assert sealed["content_fingerprint"]
    assert read_document(document_bytes(sealed)) == sealed
    assert stored_kind("table") == "table"
    assert stored_kind("molecular_structure") == "structure"


def test_malformed_unsupported_and_secret_payloads_are_refused() -> None:
    broken = _table()
    broken["payload"] = {"columns": ["label"], "rows": [[]]}
    with pytest.raises(ScientificDocumentError) as malformed:
        seal_document(broken)
    assert malformed.value.code == "malformed"
    unknown = _table()
    unknown["representation"] = "spectrum"
    with pytest.raises(ScientificDocumentError) as unsupported:
        seal_document(unknown)
    assert unsupported.value.code == "unsupported_format"
    secret = _table()
    secret["title"] = "sk-abcdefghijklmnopqrstuvwxyz0123456789"
    with pytest.raises(ScientificDocumentError) as leaked:
        seal_document(secret)
    assert leaked.value.code == "secret"
    with pytest.raises(ScientificDocumentError) as pickled:
        read_document(b"\x80\x04\x95\x00")
    assert pickled.value.code == "unsupported_format"


def test_a_changed_fingerprint_is_an_integrity_failure() -> None:
    sealed = seal_document(_table())
    sealed["content_fingerprint"] = "b" * 64
    with pytest.raises(ScientificDocumentError) as exc:
        read_document(document_bytes(sealed))
    assert exc.value.code == "integrity"


def test_a_document_survives_closing_and_reopening_the_workspace(tmp_path: Path) -> None:
    sealed = seal_document(_table())
    raw = document_bytes(sealed)
    workspace = init_workspace(tmp_path / "ws")
    opened = open_workspace_store(workspace.root)
    service = opened.persistence()
    service.begin_run(run_id=_RUN, question="What is stored?", configuration=service.run_configuration(_POLICY), stage="plan")
    stored = opened.artifacts.put(
        _RUN,
        raw,
        media_type="application/json",
        kind=stored_kind(sealed["representation"]),
        producer="molecular_fixture",
        producer_version="1.0.0",
        fingerprint=sealed["content_fingerprint"],
    )
    artifact_id = stored.artifact_id
    opened.close()
    reopened = open_workspace_store(workspace.root)
    try:
        assert read_document(reopened.artifacts.read(artifact_id)) == sealed
        assert reopened.artifacts.list_run(_RUN)[0].run_id == _RUN
    finally:
        reopened.close()
