"""ST-02: schema v3 first-class records, migration, backup/rollback."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from config.workspace import init_workspace, validate_config
from persistence.errors import FingerprintConflict, StoreCorrupt, StoreUpgradeRequired
from persistence.schema import METADATA_TABLE, STORE_KIND, STORE_SCHEMA_VERSION, backup_store, inspect_store, prepare_store
from persistence.st02_records import FirstClassRecordStore, extract_first_class_from_checkpoint
from persistence.workspace_store import open_workspace_store

_QUESTION = "What is a synthetic ST-02 fixture question?"
_POLICY = {
    "max_iterations": 1,
    "max_candidates": 2,
    "experiment_execution_budget": 0,
}


def _config():
    return validate_config({"schema_version": 1, "budgets": {"max_model_calls": 4}})


def _digest(path: Path) -> bytes:
    return path.read_bytes()


def _strip_to_v2(database: Path) -> None:
    """Synthetic legacy schema fixture: a v3 store reduced to v2 tables (not a prior public release)."""
    connection = sqlite3.connect(database)
    try:
        for table in (
            "research_decisions",
            "research_method_records",
            "research_reports",
            "research_protocol_records",
        ):
            connection.execute(f"DROP TABLE IF EXISTS {table}")
        connection.execute(f"UPDATE {METADATA_TABLE} SET value = '2' WHERE key = 'schema_version'")
        connection.commit()
    finally:
        connection.close()


def test_new_workspace_initialises_at_schema_v3(tmp_path: Path) -> None:
    workspace = init_workspace(tmp_path / "ws", _config())
    with open_workspace_store(workspace.root) as store:
        assert store.schema_version == STORE_SCHEMA_VERSION == 3
        tables = {
            row[0]
            for row in sqlite3.connect(store.database_path).execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
    assert {
        "research_decisions",
        "research_method_records",
        "research_reports",
        "research_protocol_records",
    } <= tables


def test_ordinary_open_refuses_v2_without_upgrade(tmp_path: Path) -> None:
    workspace = init_workspace(tmp_path / "ws", _config())
    with open_workspace_store(workspace.root) as store:
        database = store.database_path
    _strip_to_v2(database)
    before = _digest(database)
    with pytest.raises(StoreUpgradeRequired):
        open_workspace_store(workspace.root, create=False, upgrade=False)
    assert _digest(database) == before


def test_v2_to_v3_upgrade_preserves_runs_and_is_idempotent(tmp_path: Path) -> None:
    workspace = init_workspace(tmp_path / "ws", _config())
    run_id = "run-st02aaaaaaaaaaaa"
    with open_workspace_store(workspace.root) as store:
        service = store.persistence()
        service.begin_run(
            run_id=run_id,
            question=_QUESTION,
            configuration=service.run_configuration(_POLICY),
            stage="plan",
        )
        database = store.database_path
    _strip_to_v2(database)
    with open_workspace_store(workspace.root, create=False, upgrade=True) as upgraded:
        assert upgraded.schema_version == 3
        assert upgraded.repository.get_run(run_id)["lifecycle"] == "running"
        assert upgraded.first_class.list_decisions(run_id) == []
                                                          
    with open_workspace_store(workspace.root, create=False, upgrade=True) as again:
        assert again.schema_version == 3
        assert again.repository.get_run(run_id)["run_id"] == run_id


def test_first_class_round_trip_and_fingerprint_verification(tmp_path: Path) -> None:
    workspace = init_workspace(tmp_path / "ws", _config())
    run_id = "run-st02bbbbbbbbbbbb"
    with open_workspace_store(workspace.root) as store:
        service = store.persistence()
        service.begin_run(
            run_id=run_id,
            question=_QUESTION,
            configuration=service.run_configuration(_POLICY),
            stage="gate",
        )
        fc = store.first_class
        decision = fc.upsert_decision(
            run_id,
            decision_id="decision-evidence",
            kind="decision_evidence",
            payload={"outcome": "inconclusive", "notes": ["synthetic"]},
        )
        method = fc.upsert_method_record(
            run_id,
            record_id="method-development",
            stage="method",
            payload={"candidates": [{"id": "c1"}], "status": "proposed"},
        )
        report = fc.upsert_report(
            run_id,
            report_id="decision-report",
            format="structured",
            payload={"summary": "synthetic report", "claims": []},
        )
        protocol = fc.upsert_protocol_record(
            protocol_id="d3-e5-heldout",
            version="1.1.0",
            payload={"status": "draft", "synthetic": True},
        )
        assert fc.list_decisions(run_id)[0]["fingerprint"] == decision["fingerprint"]
        assert fc.list_method_records(run_id)[0]["fingerprint"] == method["fingerprint"]
        assert fc.list_reports(run_id)[0]["fingerprint"] == report["fingerprint"]
        assert fc.get_protocol_record("d3-e5-heldout", "1.1.0")["fingerprint"] == protocol["fingerprint"]


def test_record_boundary_writes_first_class_from_checkpoint(tmp_path: Path) -> None:
    workspace = init_workspace(tmp_path / "ws", _config())
    run_id = "run-st02cccccccccccccccc"
    checkpoint = {
        "run_id": run_id,
        "checkpoint_id": "ckpt-st02aaaaaaaa",
        "schema_version": 1,
        "stage": "gate",
        "lifecycle": "paused",
        "question": _QUESTION,
        "fingerprint": "a" * 64,
        "payload": {
            "decision_evidence": {"outcome": "paused", "synthetic": True},
            "method_development": {"stage": "method", "candidates": []},
            "decision_report": {"format": "structured", "summary": "boundary"},
            "decisions": [{"decision_id": "decision-approve-1", "decision": "approved"}],
        },
    }
                                                                                                                     
    extracted = extract_first_class_from_checkpoint(checkpoint)
    assert len(extracted["decisions"]) >= 1
    assert extracted["methods"]
    assert extracted["reports"]
    with open_workspace_store(workspace.root) as store:
        service = store.persistence()
        service.begin_run(
            run_id=run_id,
            question=_QUESTION,
            configuration=service.run_configuration(_POLICY),
            stage="gate",
        )
        written = service._persist_first_class_from_checkpoint(run_id, checkpoint)
        assert written["decisions"] >= 1
        assert written["methods"] == 1
        assert written["reports"] == 1
        assert store.first_class.list_decisions(run_id)
        assert store.first_class.list_method_records(run_id)
        assert store.first_class.list_reports(run_id)


def test_upgrade_failure_rolls_back_and_leaves_backup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from persistence import schema as schema_module

    workspace = init_workspace(tmp_path / "ws", _config())
    with open_workspace_store(workspace.root) as store:
        database = store.database_path
    _strip_to_v2(database)
    before = _digest(database)
    original = schema_module._upgrade_2_to_3

    def broken(cursor: sqlite3.Cursor) -> None:
        original(cursor)
        raise RuntimeError("injected ST-02 upgrade failure")

    monkeypatch.setattr(schema_module, "_upgrade_2_to_3", broken)
    with pytest.raises(RuntimeError, match="injected"):
        prepare_store(database, create=False, upgrade=True)
    assert _digest(database) == before
    backups = list(database.parent.glob("*.backup"))
    assert backups
                                                 
    meta = dict(sqlite3.connect(backups[0]).execute(f"SELECT key, value FROM {METADATA_TABLE}"))
    assert meta["store_kind"] == STORE_KIND
    assert meta["schema_version"] == "2"


def test_corrupt_backup_is_rejected_by_restore_helper(tmp_path: Path) -> None:
    from persistence.workspace_upgrade import verify_backup_integrity

    workspace = init_workspace(tmp_path / "ws", _config())
    with open_workspace_store(workspace.root) as store:
        database = store.database_path
    bad = database.parent / "research.sqlite.corrupt.backup"
    bad.write_bytes(b"not-a-sqlite-database")
    with pytest.raises((StoreCorrupt, OSError, sqlite3.DatabaseError, ValueError)):
        verify_backup_integrity(bad)
