"""RL-05: data-location isolation and explicit store upgrade contract.

Uses disposable temporary workspaces only. Synthesizes a schema v1 layout from
the recorded ST-01 definition (downgrade of a fresh v2 file). That is a
schema-history fixture, not a database from a previously shipped ARC release.
"""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path

import pytest

from agents.research_refinement import RefinementPolicy
from config.workspace import init_workspace, validate_config
from persistence.errors import StoreUpgradeRequired
from persistence.schema import METADATA_TABLE, STORE_KIND, STORE_SCHEMA_VERSION
from persistence.workspace_store import DATABASE_FILENAME, STORE_DIRECTORY, open_workspace_store


_POLICY = RefinementPolicy().model_dump()
_QUESTION = "Compare LoRA and QLoRA"


def _config() -> object:
    return validate_config({"schema_version": 1, "budgets": {"max_model_calls": 4}})


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _dump(path: Path) -> list[str]:
    connection = sqlite3.connect(path)
    try:
        return list(connection.iterdump())
    finally:
        connection.close()


def _downgrade_to_v1(database: Path) -> None:
    connection = sqlite3.connect(database)
    try:
        for table in (
            "research_decisions",
            "research_method_records",
            "research_reports",
            "research_protocol_records",
        ):
            connection.execute(f"DROP TABLE IF EXISTS {table}")
        connection.execute("DROP INDEX IF EXISTS uq_research_run_events_sequence")
        connection.execute("ALTER TABLE research_run_events DROP COLUMN sequence")
        connection.execute("DROP TABLE IF EXISTS research_stored_artifacts")
        connection.execute(f"UPDATE {METADATA_TABLE} SET value = '1' WHERE key = 'schema_version'")
        connection.commit()
    finally:
        connection.close()


def test_workspace_paths_with_spaces_and_non_ascii_keep_store_inside_workspace(tmp_path: Path) -> None:
    root = tmp_path / "proj ects" / "lab-α-研究"
    root.parent.mkdir(parents=True, exist_ok=True)
    workspace = init_workspace(root, _config())
    with open_workspace_store(workspace.root) as store:
        assert store.schema_version == STORE_SCHEMA_VERSION
        database = store.database_path
    assert database == (workspace.root / STORE_DIRECTORY / DATABASE_FILENAME).resolve()
    assert STORE_DIRECTORY in database.parts
    assert "site-packages" not in database.as_posix()
    assert database.is_file()
    with open_workspace_store(workspace.root, create=False) as reopened:
        assert reopened.database_path == database
        assert reopened.schema_version == STORE_SCHEMA_VERSION


def test_ordinary_open_refuses_older_store_without_rewriting(tmp_path: Path) -> None:
    """Production compose also opens with upgrade=False; ordinary open must fail closed."""
    workspace = init_workspace(tmp_path / "ws", _config())
    with open_workspace_store(workspace.root) as store:
        database = store.database_path
    _downgrade_to_v1(database)
    before = _digest(database)
    with pytest.raises(StoreUpgradeRequired, match="upgrade=True"):
        open_workspace_store(workspace.root)
    assert _digest(database) == before
    assert list(database.parent.glob("*.backup")) == []


def test_explicit_upgrade_writes_backup_and_preserves_run(tmp_path: Path) -> None:
    workspace = init_workspace(tmp_path / "ws", _config())
    run_id = "run-a1b2c3d4e5f64789"
    with open_workspace_store(workspace.root) as store:
        service = store.persistence()
        service.begin_run(
            run_id=run_id,
            question=_QUESTION,
            configuration=service.run_configuration(_POLICY),
            stage="plan",
        )
        store.repository.record_event(run_id, "lifecycle", "one", payload={"stage": "plan"})
        database = store.database_path
    _downgrade_to_v1(database)
    before = _dump(database)

    with open_workspace_store(workspace.root, upgrade=True) as upgraded:
        assert upgraded.schema_version == STORE_SCHEMA_VERSION
        assert upgraded.repository.get_run(run_id)["lifecycle"] == "running"
        assert upgraded.repository.list_events(run_id)[0]["sequence"] == 0
    backups = list(database.parent.glob("*.backup"))
    assert len(backups) == 1
    assert _dump(backups[0]) == before
    meta = dict(sqlite3.connect(database).execute(f"SELECT key, value FROM {METADATA_TABLE}"))
    assert meta == {"store_kind": STORE_KIND, "schema_version": str(STORE_SCHEMA_VERSION)}
