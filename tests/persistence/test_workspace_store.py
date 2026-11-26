"""ST-01: the production SQLite workspace store, its schema versioning, transactions and paths.

Every test uses a temporary file-backed database under a temporary workspace.
Nothing connects to PostgreSQL.
"""

from __future__ import annotations

import hashlib
import os
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from agents.research_refinement import RefinementPolicy
from config.workspace import WorkspaceConfigNotFound, init_workspace, validate_config
from persistence.errors import (
    DatabaseWriteError,
    PayloadInvalid,
    PersistenceUnavailable,
    RecordNotFound,
    StoreCorrupt,
    StorePathInvalid,
    StoreSchemaUnsupported,
    StoreUpgradeRequired,
)
from persistence.manifest import validate_manifest
from persistence.models import ResearchRunRow
from persistence.repository import ResearchRunRepository, canonical_fingerprint
from persistence.schema import METADATA_TABLE, STORE_KIND, STORE_SCHEMA_VERSION
from persistence.service import ResearchPersistenceService
from persistence.sqlite import isolated_sqlite_factory
from persistence.workspace_store import DATABASE_FILENAME, STORE_DIRECTORY, open_workspace_store
from tests.agents.test_research_checkpoint import _Spy
from tests.agents.test_research_graph import _PLAN, _QUESTION, RecordingExecutor, _graph, _matching_retrieval, _research_tail
from tests.agents.test_research_refinement import _SYNTHESIS_WITH_AGREEMENT
from tests.persistence.test_reproducible_runs import _decision

_REFERENCE = "lora_2021_chunk_001"
_POLICY = RefinementPolicy().model_dump()


def _workspace(root: Path, **budgets: Any) -> Any:
    return init_workspace(root, validate_config({"schema_version": 1, "budgets": budgets}))


def _begin(store: Any, run_id: str) -> ResearchPersistenceService:
    service = store.persistence()
    service.begin_run(run_id=run_id, question=_QUESTION, configuration=service.run_configuration(_POLICY), stage="plan")
    return service


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sql(path: Path, *statements: str) -> None:
    connection = sqlite3.connect(path, isolation_level=None)
    try:
        for statement in statements:
            connection.execute(statement)
    finally:
        connection.close()


def _dump(path: Path) -> list[str]:
    connection = sqlite3.connect(path)
    try:
        return list(connection.iterdump())
    finally:
        connection.close()


def _metadata(path: Path) -> dict[str, str]:
    connection = sqlite3.connect(path)
    try:
        return dict(connection.execute(f"SELECT key, value FROM {METADATA_TABLE}").fetchall())
    finally:
        connection.close()


def _paused_run(monkeypatch: pytest.MonkeyPatch, store: Any, run_id: str) -> dict[str, Any]:
    service = store.persistence()
    graph, _model = _graph(
        monkeypatch,
        [_PLAN, _SYNTHESIS_WITH_AGREEMENT(), *_research_tail(_REFERENCE)],
        RecordingExecutor(_matching_retrieval("We propose low-rank adaptation.")),
        checkpoint_store=store.checkpoint_store(),
        require_approval=True,
        run_id=run_id,
        persistence=service,
    )
    paused = graph.invoke({"question": _QUESTION})
    assert paused["status"] == "paused"
    return paused


                                                                                       


def test_a_new_workspace_store_is_initialised_at_the_current_version(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path / "ws")
    with open_workspace_store(workspace.root) as store:
        assert store.schema_version == STORE_SCHEMA_VERSION == 3
        assert store.database_path == workspace.root / STORE_DIRECTORY / DATABASE_FILENAME
        assert store.config_fingerprint == workspace.fingerprint
        assert store.repository.backend_label == "sqlite-file"
    assert _metadata(store.database_path) == {"store_kind": STORE_KIND, "schema_version": "3"}
    connection = sqlite3.connect(store.database_path)
    try:
        tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        assert connection.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        columns = {row[1] for row in connection.execute("PRAGMA table_info(research_run_events)")}
    finally:
        connection.close()
    assert {"research_runs", "research_run_events", "research_checkpoints", "research_stored_artifacts", METADATA_TABLE} <= tables
    assert "sequence" in columns


def test_initialisation_is_deterministic(tmp_path: Path) -> None:
    schemas = []
    for name in ("a", "b"):
        with open_workspace_store(_workspace(tmp_path / name).root) as store:
            connection = sqlite3.connect(store.database_path)
            try:
                schemas.append(sorted(connection.execute("SELECT type, name, sql FROM sqlite_master").fetchall(), key=repr))
            finally:
                connection.close()
    assert schemas[0] == schemas[1]


def test_a_store_is_not_created_unless_asked(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path / "ws")
    with pytest.raises(StorePathInvalid, match="create=True"):
        open_workspace_store(workspace.root, create=False)
    assert not (workspace.root / STORE_DIRECTORY).exists()


def test_a_directory_without_a_workspace_configuration_is_refused(tmp_path: Path) -> None:
    (tmp_path / "plain").mkdir()
    with pytest.raises(WorkspaceConfigNotFound):
        open_workspace_store(tmp_path / "plain")
    assert not (tmp_path / "plain" / STORE_DIRECTORY).exists()


                                                                                         


def test_a_run_survives_close_and_reopen_and_a_closed_store_refuses_use(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path / "ws")
    store = open_workspace_store(workspace.root)
    _begin(store, "run-st01reopen1")
    store.close()
    with pytest.raises(PersistenceUnavailable):
        store.persistence()
    with pytest.raises(DatabaseWriteError):
        store.repository.get_run("run-st01reopen1")
    moved = store.database_path.with_name("moved.sqlite")
    os.replace(store.database_path, moved)
    os.replace(moved, store.database_path)
    with open_workspace_store(workspace.root, create=False) as reopened:
        run = reopened.repository.get_run("run-st01reopen1")
    assert run["lifecycle"] == "running" and run["configuration"]["workspace"]["config_fingerprint"] == workspace.fingerprint


def test_runs_manifests_checkpoints_and_events_survive_reopen_and_a_paused_run_resumes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    workspace = _workspace(tmp_path / "ws")
    run_id = "run-st01resume1"
    with open_workspace_store(workspace.root) as store:
        paused = _paused_run(monkeypatch, store, run_id)
        boundary = store.repository.get_manifest(run_id)

    with open_workspace_store(workspace.root, create=False) as reopened:
        run = reopened.repository.get_run(run_id)
        assert run["lifecycle"] == "paused" and run["checkpoint_id"] == paused["saved_checkpoint_id"]
        stored = reopened.repository.get_manifest(run_id)
        validate_manifest(stored)
        assert stored["fingerprint"] == boundary["fingerprint"]
        checkpoint = reopened.repository.load_checkpoint(run_id, paused["saved_checkpoint_id"])
        assert checkpoint["run_id"] == run_id and checkpoint["lifecycle"] == "paused"
        resumed = reopened.persistence().resume_persisted(
            run_id=run_id,
            checkpoint_id=paused["saved_checkpoint_id"],
            manifest_fingerprint=stored["fingerprint"],
            decision=_decision(),
            executor=_Spy(),
        )
        assert resumed["lifecycle"] == "limited"

    with open_workspace_store(workspace.root, create=False) as final:
        assert final.repository.get_run(run_id)["lifecycle"] == "limited"
        events = final.repository.list_events(run_id)
        assert [event["sequence"] for event in events] == list(range(len(events)))
        assert any(event["event_type"] == "resume" for event in events)


                                                                                                     


def test_a_reader_sees_committed_state_while_another_connection_writes(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path / "ws")
    with open_workspace_store(workspace.root) as writer_store:
        _begin(writer_store, "run-st01concur1")
    writer = sqlite3.connect(writer_store.database_path, isolation_level=None)
    try:
        writer.execute("BEGIN IMMEDIATE")
        writer.execute("UPDATE research_runs SET stage = 'gather' WHERE run_id = 'run-st01concur1'")
        with open_workspace_store(workspace.root, create=False) as reader:
            started = time.perf_counter()
            assert reader.repository.get_run("run-st01concur1")["stage"] == "plan"
            assert time.perf_counter() - started < 5
            writer.execute("COMMIT")
            assert reader.repository.get_run("run-st01concur1")["stage"] == "gather"
    finally:
        writer.close()


def test_a_failed_transaction_leaves_nothing_behind(tmp_path: Path) -> None:
    with open_workspace_store(_workspace(tmp_path / "ws").root) as store:
        _begin(store, "run-st01atomic1")
        with pytest.raises(PayloadInvalid, match="Event type"):
            store.repository.register_stored_artifact(
                {
                    "artifact_id": "artifact-" + hashlib.sha256(b"run-st01atomic1|" + b"a" * 64).hexdigest()[:32],
                    "run_id": "run-st01atomic1",
                    "digest": "a" * 64,
                    "size_bytes": 3,
                    "media_type": "text/plain",
                    "kind": "log",
                    "producer": "arc.test",
                },
                event={"event_type": "not_an_event", "status": "stored"},
            )
        assert store.repository.list_stored_artifacts("run-st01atomic1") == []
        assert store.repository.list_events("run-st01atomic1") == []

        with pytest.raises(RuntimeError):
            with store.session_factory.begin() as session:
                row = session.get(ResearchRunRow, "run-st01atomic1")
                row.stage = "gather"
                session.flush()
                raise RuntimeError("abort")
        assert store.repository.get_run("run-st01atomic1")["stage"] == "plan"


                                                                                        


def _store_file(tmp_path: Path) -> tuple[Any, Path]:
    workspace = _workspace(tmp_path / "ws")
    with open_workspace_store(workspace.root) as store:
        _begin(store, "run-st01schema1")
    return workspace, store.database_path


@pytest.mark.parametrize(
    ("statements", "error", "message"),
    [
        ([f"UPDATE {METADATA_TABLE} SET value = '99' WHERE key = 'schema_version'"], StoreSchemaUnsupported, "newer ARC"),
        ([f"UPDATE {METADATA_TABLE} SET value = 'two' WHERE key = 'schema_version'"], StoreCorrupt, "malformed"),
        ([f"UPDATE {METADATA_TABLE} SET value = '0' WHERE key = 'schema_version'"], StoreCorrupt, "malformed"),
        ([f"DELETE FROM {METADATA_TABLE} WHERE key = 'schema_version'"], StoreCorrupt, "malformed"),
        ([f"INSERT INTO {METADATA_TABLE} (key, value) VALUES ('extra', 'x')"], StoreCorrupt, "malformed"),
        ([f"UPDATE {METADATA_TABLE} SET value = 'other-store' WHERE key = 'store_kind'"], StoreCorrupt, "not an ARC"),
        (["DROP TABLE research_stored_artifacts"], StoreCorrupt, "do not match"),
    ],
)
def test_bad_or_newer_version_metadata_fails_without_changing_the_file(
    tmp_path: Path, statements: list[str], error: type[Exception], message: str
) -> None:
    workspace, database = _store_file(tmp_path)
    _sql(database, *statements)
    before = _digest(database)
    with pytest.raises(error, match=message):
        open_workspace_store(workspace.root, upgrade=True)
    assert _digest(database) == before
    assert not list(database.parent.glob("*.backup"))


def test_a_file_that_is_not_sqlite_or_holds_other_tables_is_refused(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path / "ws")
    directory = workspace.root / STORE_DIRECTORY
    directory.mkdir()
    database = directory / DATABASE_FILENAME
    database.write_bytes(b"this is not a database at all, just text" * 4)
    with pytest.raises(StoreCorrupt):
        open_workspace_store(workspace.root)
    database.unlink()
    _sql(database, "CREATE TABLE notes (body TEXT)")
    before = _digest(database)
    with pytest.raises(StoreCorrupt, match="not an ARC"):
        open_workspace_store(workspace.root, upgrade=True)
    assert _digest(database) == before


def _downgrade_to_version_1(database: Path, *, keep_metadata: bool) -> None:
    statements = [
        "DROP TABLE IF EXISTS research_decisions",
        "DROP TABLE IF EXISTS research_method_records",
        "DROP TABLE IF EXISTS research_reports",
        "DROP TABLE IF EXISTS research_protocol_records",
        "DROP INDEX IF EXISTS uq_research_run_events_sequence",
        "ALTER TABLE research_run_events DROP COLUMN sequence",
        "DROP TABLE IF EXISTS research_stored_artifacts",
    ]
    if keep_metadata:
        statements.append(f"UPDATE {METADATA_TABLE} SET value = '1' WHERE key = 'schema_version'")
    else:
        statements.append(f"DROP TABLE {METADATA_TABLE}")
    _sql(database, *statements)


def _events_in_legacy_order(database: Path, run_id: str) -> list[str]:
    connection = sqlite3.connect(database)
    try:
        return [row[0] for row in connection.execute(
            "SELECT event_id FROM research_run_events WHERE run_id = ? ORDER BY created_at, event_id", (run_id,)
        )]
    finally:
        connection.close()


@pytest.mark.parametrize("keep_metadata", [True, False], ids=["version-1", "unversioned"])
def test_an_older_store_is_upgraded_only_on_request_with_a_backup(tmp_path: Path, keep_metadata: bool) -> None:
    workspace = _workspace(tmp_path / "ws")
    run_id = "run-st01upgrade"
    with open_workspace_store(workspace.root) as store:
        _begin(store, run_id)
        for status in ("one", "two", "three"):
            store.repository.record_event(run_id, "lifecycle", status, payload={"stage": "plan"})
    database = store.database_path
    _downgrade_to_version_1(database, keep_metadata=keep_metadata)
    legacy_order = _events_in_legacy_order(database, run_id)
    before = _digest(database)
    dumped = _dump(database)

    with pytest.raises(StoreUpgradeRequired, match="upgrade=True"):
        open_workspace_store(workspace.root)
    assert _digest(database) == before

    with open_workspace_store(workspace.root, upgrade=True) as upgraded:
        assert upgraded.schema_version == STORE_SCHEMA_VERSION
        events = upgraded.repository.list_events(run_id)
        assert [event["event_id"] for event in events] == legacy_order
        assert [event["sequence"] for event in events] == [0, 1, 2]
        upgraded.repository.record_event(run_id, "lifecycle", "four", payload={"stage": "plan"})
        assert upgraded.repository.list_events(run_id)[-1]["sequence"] == 3
        assert upgraded.repository.list_stored_artifacts(run_id) == []
    backups = list(database.parent.glob("*.backup"))
    assert len(backups) == 1 and _dump(backups[0]) == dumped
    assert _metadata(database) == {"store_kind": STORE_KIND, "schema_version": str(STORE_SCHEMA_VERSION)}


def test_a_failed_upgrade_rolls_back_and_keeps_the_backup(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    workspace = _workspace(tmp_path / "ws")
    with open_workspace_store(workspace.root) as store:
        _begin(store, "run-st01failup1")
    database = store.database_path
    _downgrade_to_version_1(database, keep_metadata=True)
    import persistence.schema as schema

    original = schema._upgrade_1_to_2

    def broken(cursor: sqlite3.Cursor) -> None:
        original(cursor)
        raise sqlite3.OperationalError("simulated failure")

    monkeypatch.setattr(schema, "_upgrade_1_to_2", broken)
    with pytest.raises(sqlite3.OperationalError):
        open_workspace_store(workspace.root, upgrade=True)
    monkeypatch.setattr(schema, "_upgrade_1_to_2", original)
    assert _metadata(database)["schema_version"] == "1"
    with pytest.raises(StoreUpgradeRequired):
        open_workspace_store(workspace.root)
    assert len(list(database.parent.glob("*.backup"))) == 1
    with open_workspace_store(workspace.root, upgrade=True) as upgraded:
        assert upgraded.repository.get_run("run-st01failup1")["lifecycle"] == "running"


                                                                              


def _link_directory(link: Path, target: Path) -> None:
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
    else:
        os.symlink(target, link, target_is_directory=True)


def test_store_paths_that_leave_the_workspace_or_are_not_plain_are_refused(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path / "ws")
    (workspace.root / STORE_DIRECTORY).write_text("not a directory")
    with pytest.raises(StorePathInvalid, match="not a directory"):
        open_workspace_store(workspace.root)
    (workspace.root / STORE_DIRECTORY).unlink()

    outside = tmp_path / "outside"
    outside.mkdir()
    _link_directory(workspace.root / STORE_DIRECTORY, outside)
    with pytest.raises(StorePathInvalid, match="link"):
        open_workspace_store(workspace.root)
    assert list(outside.iterdir()) == []
    os.rmdir(workspace.root / STORE_DIRECTORY) if sys.platform == "win32" else (workspace.root / STORE_DIRECTORY).unlink()

    (workspace.root / STORE_DIRECTORY).mkdir()
    (workspace.root / STORE_DIRECTORY / DATABASE_FILENAME).mkdir()
    with pytest.raises(StorePathInvalid, match="regular file"):
        open_workspace_store(workspace.root)


def test_a_database_file_link_is_refused(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path / "ws")
    (workspace.root / STORE_DIRECTORY).mkdir()
    target = tmp_path / "elsewhere.sqlite"
    target.write_bytes(b"")
    try:
        os.symlink(target, workspace.root / STORE_DIRECTORY / DATABASE_FILENAME)
    except (OSError, NotImplementedError):
        pytest.skip("creating a file symlink needs a privilege this account does not hold")
    with pytest.raises(StorePathInvalid, match="regular file"):
        open_workspace_store(workspace.root)
    assert target.read_bytes() == b""


                                                                                                  


def test_store_manifests_match_the_isolated_factory_and_record_the_workspace_fingerprint(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path / "ws", max_model_calls=9)
    run_id = "run-st01fprint1"
    with open_workspace_store(workspace.root) as store:
        service = _begin(store, run_id)
        service.complete_run(run_id=run_id, question=_QUESTION, policy=_POLICY, lifecycle="completed", stop_reason=None)
        from_store = store.repository.get_manifest(run_id)
        run = store.repository.get_run(run_id)

    url = "sqlite:///" + str(tmp_path / "isolated.sqlite").replace("\\", "/")
    factory, _label = isolated_sqlite_factory(url)
    isolated = ResearchPersistenceService(
        ResearchRunRepository(factory, backend_label="sqlite-file"), enabled=True, workspace=workspace.manifest_record()
    )
    isolated.begin_run(run_id=run_id, question=_QUESTION, configuration=isolated.run_configuration(_POLICY), stage="plan")
    isolated.complete_run(run_id=run_id, question=_QUESTION, policy=_POLICY, lifecycle="completed", stop_reason=None)
    from_isolated = isolated.repository.get_manifest(run_id)
    factory.kw["bind"].dispose()

    validate_manifest(from_store)
    assert from_store["fingerprint"] == from_isolated["fingerprint"]
    configuration = from_store["manifest"]["configuration"]
    assert configuration["workspace"] == {"config_schema_version": 1, "config_fingerprint": workspace.fingerprint}
    assert run["configuration_fingerprint"] == canonical_fingerprint(configuration)


def test_the_store_needs_no_postgresql_driver(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for name in ("psycopg", "psycopg2", "asyncpg"):
        monkeypatch.setitem(sys.modules, name, None)
    with open_workspace_store(_workspace(tmp_path / "ws").root) as store:
        assert store.session_factory.kw["bind"].dialect.name == "sqlite"
        _begin(store, "run-st01nopgsql")
        assert store.repository.get_run("run-st01nopgsql")["lifecycle"] == "running"
    with pytest.raises(RecordNotFound):
        with open_workspace_store(store.root, create=False) as reopened:
            reopened.repository.get_run("run-st01missing")
