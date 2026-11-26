"""Versioned schema of the SQLite workspace store.

The store records its schema in ``arc_store_metadata`` (``store_kind`` and
``schema_version``). Every open inspects that table and the table layout
before anything is written:

  - an empty file is initialised at the current version in one transaction;
  - the current version opens if its tables and columns are present;
  - an older version, or an unversioned research-run database whose layout
    matches a known version, raises ``StoreUpgradeRequired`` unless the caller
    asks for the upgrade;
  - a newer version raises ``StoreSchemaUnsupported``;
  - malformed metadata, a missing table, or a file that is not SQLite raises
    ``StoreCorrupt``.

Refusals change nothing in the file. An upgrade first copies the database to a
backup file beside it, then applies additive steps in one ``BEGIN IMMEDIATE``
transaction; a failure rolls back and leaves the backup.

Versions:
  1. the research-run tables of Alembic revision ``f6a7b8c9d0e1``.
  2. adds ``research_run_events.sequence`` (backfilled in the order runs were
     listed before: ``created_at`` then ``event_id``), its unique index per
     run, and ``research_stored_artifacts``.
  3. ST-02 additive first-class tables: ``research_decisions``,
     ``research_method_records``, ``research_reports``,
     ``research_protocol_records``.

PostgreSQL keeps its own Alembic history; this module never opens it.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy.dialects import sqlite as sqlite_dialect
from sqlalchemy.schema import CreateIndex, CreateTable

from persistence.errors import StoreCorrupt, StoreSchemaUnsupported, StoreUpgradeRequired
from persistence.models import (
    ResearchDecisionRow,
    ResearchMethodRecordRow,
    ResearchPersistenceBase,
    ResearchProtocolRecordRow,
    ResearchReportRow,
    ResearchStoredArtifactRow,
)

STORE_KIND = "arc-workspace-store"
STORE_SCHEMA_VERSION = 3
METADATA_TABLE = "arc_store_metadata"
_METADATA_KEYS = frozenset({"store_kind", "schema_version"})
_VERSION_TEXT = re.compile(r"^[1-9][0-9]{0,5}$")
_ARTIFACT_TABLE = ResearchStoredArtifactRow.__tablename__
_ST02_TABLES = frozenset(
    {
        ResearchDecisionRow.__tablename__,
        ResearchMethodRecordRow.__tablename__,
        ResearchReportRow.__tablename__,
        ResearchProtocolRecordRow.__tablename__,
    }
)
_ALL_TABLES = frozenset(ResearchPersistenceBase.metadata.tables)
_V2_TABLES = _ALL_TABLES - _ST02_TABLES
_V1_TABLES = _V2_TABLES - {_ARTIFACT_TABLE}
_DIALECT = sqlite_dialect.dialect()


@dataclass(frozen=True)
class SchemaState:
    """What an inspection found. ``version`` is None for an empty or unversioned file."""

    status: str
    version: int | None
    layout: int | None


def inspect_store(connection: sqlite3.Connection) -> SchemaState:
    """Read the version metadata and layout. Raises for a newer, malformed or unknown store; writes nothing."""
    try:
        tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    except sqlite3.DatabaseError:
        raise StoreCorrupt("The workspace store is not a readable SQLite database; it was not changed") from None
    tables.discard("sqlite_sequence")
    if not tables:
        return SchemaState("empty", None, None)
    layout = _layout(connection, tables - {METADATA_TABLE})
    if METADATA_TABLE not in tables:
        if layout is None:
            raise StoreCorrupt("The database is not an ARC workspace store; it was not changed")
        return SchemaState("unversioned", None, layout)
    version = _recorded_version(connection)
    if version > STORE_SCHEMA_VERSION:
        raise StoreSchemaUnsupported(
            f"The workspace store has schema version {version}; this ARC supports up to {STORE_SCHEMA_VERSION}. "
            "Open it with a newer ARC. The store was not changed."
        )
    if layout != version:
        raise StoreCorrupt(
            f"The workspace store records schema version {version} but its tables do not match it; it was not changed"
        )
    return SchemaState("current" if version == STORE_SCHEMA_VERSION else "outdated", version, layout)


def prepare_store(path: Path, *, create: bool, upgrade: bool) -> SchemaState:
    """Check, initialise or upgrade the store at ``path``. Returns the state after any change."""
    connection = _connect(path)
    try:
        state = inspect_store(connection)
        if state.status == "current":
            return state
        if state.status == "empty":
            if not create:
                raise StoreCorrupt("The workspace store is empty and creation was not requested")
            return _initialise(connection)
        if not upgrade:
            found = "unversioned" if state.version is None else f"version {state.version}"
            raise StoreUpgradeRequired(
                f"The workspace store has schema {found}; this ARC uses version {STORE_SCHEMA_VERSION}. "
                "Open it with upgrade=True to upgrade it; a backup is written first."
            )
    finally:
        connection.close()
    backup_store(path, state)
    connection = _connect(path)
    try:
        return _upgrade(connection)
    finally:
        connection.close()


def enable_wal(path: Path) -> None:
    """Switch a checked store to write-ahead logging so readers proceed while one writer commits."""
    connection = _connect(path)
    try:
        mode = connection.execute("PRAGMA journal_mode=WAL").fetchone()
    finally:
        connection.close()
    if not mode or str(mode[0]).lower() != "wal":
        raise StoreCorrupt("The workspace store could not use write-ahead logging")


def backup_store(path: Path, state: SchemaState) -> Path:
    """Copy the database beside itself with SQLite's online backup. An existing backup is never overwritten."""
    label = "unversioned" if state.version is None else f"v{state.version}"
    target = path.with_name(f"{path.name}.{label}.backup")
    counter = 1
    while target.exists():
        counter += 1
        target = path.with_name(f"{path.name}.{label}.{counter}.backup")
    source = sqlite3.connect(path)
    try:
        destination = sqlite3.connect(target)
        try:
            source.backup(destination)
        finally:
            destination.close()
    finally:
        source.close()
    return target


def _connect(path: Path) -> sqlite3.Connection:
    try:
        connection = sqlite3.connect(path, timeout=15, isolation_level=None)
        connection.execute("PRAGMA busy_timeout=15000")
    except sqlite3.DatabaseError:
        raise StoreCorrupt("The workspace store cannot be opened as SQLite; it was not changed") from None
    return connection


def _recorded_version(connection: sqlite3.Connection) -> int:
    try:
        rows = connection.execute(f"SELECT key, value FROM {METADATA_TABLE}").fetchall()
    except sqlite3.DatabaseError:
        raise StoreCorrupt("The store schema-version metadata is unreadable; the store was not changed") from None
    keys = [row[0] for row in rows]
    metadata = dict(rows)
    if len(keys) != len(set(keys)) or set(metadata) != _METADATA_KEYS:
        raise StoreCorrupt("The store schema-version metadata is malformed; the store was not changed")
    if metadata["store_kind"] != STORE_KIND:
        raise StoreCorrupt("The database is not an ARC workspace store; it was not changed")
    text = metadata["schema_version"]
    if not isinstance(text, str) or _VERSION_TEXT.fullmatch(text) is None:
        raise StoreCorrupt("The store schema version is malformed; the store was not changed")
    return int(text)


def _layout(connection: sqlite3.Connection, tables: set[str]) -> int | None:
    has_sequence = "sequence" in _columns(connection, "research_run_events")
    if tables == set(_ALL_TABLES) and has_sequence:
        return 3
    if tables == set(_V2_TABLES) and has_sequence:
        return 2
    if tables == set(_V1_TABLES) and not has_sequence:
        return 1
    return None


def _columns(connection: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in connection.execute(f"PRAGMA table_info({table})")}


def _initialise(connection: sqlite3.Connection) -> SchemaState:
    def steps(cursor: sqlite3.Cursor) -> None:
        if inspect_store(connection).status != "empty":
            raise StoreCorrupt("The workspace store changed while it was being initialised")
        for table in ResearchPersistenceBase.metadata.sorted_tables:
            _create_table(cursor, table)
        _write_metadata(cursor, STORE_SCHEMA_VERSION, insert=True)

    _transaction(connection, steps)
    return inspect_store(connection)


def _upgrade(connection: sqlite3.Connection) -> SchemaState:
    def steps(cursor: sqlite3.Cursor) -> None:
        state = inspect_store(connection)
        if state.status == "current":
            return
        if state.status == "unversioned":
            _write_metadata(cursor, state.layout, insert=True)
        version = state.layout
        if version == 1:
            _upgrade_1_to_2(cursor)
            version = 2
        if version == 2:
            _upgrade_2_to_3(cursor)
            version = 3
        _write_metadata(cursor, version, insert=False)

    _transaction(connection, steps)
    return inspect_store(connection)


def _upgrade_1_to_2(cursor: sqlite3.Cursor) -> None:
    cursor.execute("ALTER TABLE research_run_events ADD COLUMN sequence INTEGER")
    cursor.execute(
        "UPDATE research_run_events SET sequence = ("
        " SELECT COUNT(*) FROM research_run_events AS prior"
        " WHERE prior.run_id = research_run_events.run_id"
        " AND (prior.created_at < research_run_events.created_at"
        " OR (prior.created_at = research_run_events.created_at AND prior.event_id < research_run_events.event_id)))"
    )
    events = ResearchPersistenceBase.metadata.tables["research_run_events"]
    for index in events.indexes:
        if index.name == "uq_research_run_events_sequence":
            cursor.execute(str(CreateIndex(index).compile(dialect=_DIALECT)))
    _create_table(cursor, ResearchStoredArtifactRow.__table__)


def _upgrade_2_to_3(cursor: sqlite3.Cursor) -> None:
    """Additive ST-02 first-class record tables. Does not rewrite checkpoint JSON."""
    for table in (
        ResearchDecisionRow.__table__,
        ResearchMethodRecordRow.__table__,
        ResearchReportRow.__table__,
        ResearchProtocolRecordRow.__table__,
    ):
        _create_table(cursor, table)


def _create_table(cursor: sqlite3.Cursor, table) -> None:
    cursor.execute(str(CreateTable(table).compile(dialect=_DIALECT)))
    for index in sorted(table.indexes, key=lambda item: item.name):
        cursor.execute(str(CreateIndex(index).compile(dialect=_DIALECT)))


def _write_metadata(cursor: sqlite3.Cursor, version: int | None, *, insert: bool) -> None:
    if insert:
        cursor.execute(f"CREATE TABLE {METADATA_TABLE} (key VARCHAR(40) NOT NULL PRIMARY KEY, value VARCHAR(80) NOT NULL)")
        cursor.execute(f"INSERT INTO {METADATA_TABLE} (key, value) VALUES ('store_kind', ?)", (STORE_KIND,))
        cursor.execute(f"INSERT INTO {METADATA_TABLE} (key, value) VALUES ('schema_version', ?)", (str(version),))
        return
    cursor.execute(f"UPDATE {METADATA_TABLE} SET value = ? WHERE key = 'schema_version'", (str(version),))


def _transaction(connection: sqlite3.Connection, steps) -> None:
    cursor = connection.cursor()
    cursor.execute("BEGIN IMMEDIATE")
    try:
        steps(cursor)
    except BaseException:
        cursor.execute("ROLLBACK")
        raise
    cursor.execute("COMMIT")
