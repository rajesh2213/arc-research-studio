"""The production SQLite store of one workspace (ST-01).

``open_workspace_store(workspace)`` opens ``<workspace>/.arc/research.sqlite``
and ``<workspace>/.arc/artifacts`` and returns one ``WorkspaceStore`` whose
repository, persistence service, checkpoint store, event recorders and
artifact store share one engine, one workspace root and one configuration
fingerprint. It is the composition point; nothing else opens these files.

Opening checks the schema version (``persistence.schema``) before anything is
written. The database file and the ``.arc`` directory must be a regular file
and directory inside the workspace: a link, junction, or a path that resolves
elsewhere is refused instead of followed.

Sessions run real SQLite transactions (``BEGIN`` is issued explicitly, so DDL
and reads are transactional too). The file uses write-ahead logging: readers
see the last committed state while one writer commits, and a writer waits up
to 15 seconds for another. Concurrent in-process writers are serialized by
``ResearchRunRepository`` (process-local ``RLock``) so overlapping
``RunManager`` workers cannot leave zombie ``running`` rows after
``database is locked``. A write that loses a race fails with
``DatabaseWriteError``; it is not retried or reported as saved.

``close()`` disposes every pooled connection. A closed store refuses further use.
PostgreSQL stays available through the existing repository and Alembic
revisions; this module does not open it.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from config.workspace import Workspace, load_workspace
from observability.recorder import RepositoryEventSink, RunEventRecorder
from persistence.artifacts import ArtifactStore
from persistence.checkpoint_store import SqlCheckpointStore
from persistence.errors import PersistenceUnavailable, StorePathInvalid
from persistence.repository import ResearchRunRepository
from persistence.schema import STORE_SCHEMA_VERSION, enable_wal, prepare_store
from persistence.service import ResearchPersistenceService

STORE_DIRECTORY = ".arc"
DATABASE_FILENAME = "research.sqlite"
BACKEND_LABEL = "sqlite-file"
BUSY_TIMEOUT_MS = 15_000


class WorkspaceStore:
    """One opened workspace store. Use it as a context manager or call ``close()``."""

    def __init__(self, workspace: Workspace, database_path: Path, engine: Engine, schema_version: int) -> None:
        self.workspace = workspace
        self.root = workspace.root
        self.database_path = database_path
        self.schema_version = schema_version
        self._engine = engine
        self.session_factory: sessionmaker[Session] = sessionmaker(
            bind=engine, class_=Session, expire_on_commit=False, autoflush=False
        )
        # Repository wraps this factory with a process-local RLock so concurrent
        # RunManager workers cannot deadlock SQLite deferred writers.
        self.repository = ResearchRunRepository(self.session_factory, backend_label=BACKEND_LABEL)
        from persistence.st02_records import FirstClassRecordStore

        # Share the repository's serializing factory so first-class writes cannot
        # race unlocked against concurrent RunManager commits.
        self.first_class = FirstClassRecordStore(self.repository.session_factory)
        self.artifacts = ArtifactStore(database_path.parent, self.repository, workspace_root=self.root)
        self.closed = False

    @property
    def config_fingerprint(self) -> str:
        return self.workspace.fingerprint

    def persistence(self, *, permissions: dict[str, Any] | None = None) -> ResearchPersistenceService:
        """A persistence service whose manifests record this workspace's configuration fingerprint."""
        self._require_open()
        return ResearchPersistenceService(
            self.repository,
            enabled=True,
            workspace=self.workspace.manifest_record(),
            permissions=permissions,
        )

    def checkpoint_store(self) -> SqlCheckpointStore:
        self._require_open()
        return SqlCheckpointStore(self.repository, durable=True)

    def events(self, run_id: str) -> RunEventRecorder:
        """A recorder that writes run events to this store's ``research_run_events``."""
        self._require_open()
        return RunEventRecorder(RepositoryEventSink(self.repository), run_id)

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self.session_factory.configure(bind=None)
            self._engine.dispose()

    def __enter__(self) -> WorkspaceStore:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _require_open(self) -> None:
        if self.closed:
            raise PersistenceUnavailable("The workspace store is closed")


def open_workspace_store(
    workspace: Workspace | str | os.PathLike[str],
    *,
    create: bool = True,
    upgrade: bool = False,
) -> WorkspaceStore:
    """Open, or with ``create`` initialise, the store of ``workspace``.

    ``workspace`` is an opened ``Workspace`` or the path of one (its
    ``arc-workspace.json`` is loaded and validated). An older schema raises
    ``StoreUpgradeRequired`` unless ``upgrade`` is true, in which case a backup
    is written beside the database first.
    """
    opened = workspace if isinstance(workspace, Workspace) else load_workspace(workspace)
    root = opened.root.resolve()
    if opened.root != root:
        opened = Workspace(root=root, config=opened.config)
    store_directory = _store_directory(root, create=create)
    database = store_directory / DATABASE_FILENAME
    if database.is_symlink() or _is_reparse_point(database) or (database.exists() and not database.is_file()):
        raise StorePathInvalid("The workspace database must be a regular file inside the workspace")
    if not database.exists() and not create:
        raise StorePathInvalid("The workspace has no store; open it with create=True to initialise one")
    state = prepare_store(database, create=create, upgrade=upgrade)
    _check_inside(database, root)
    enable_wal(database)
    engine = _engine(database)
    return WorkspaceStore(opened, database, engine, state.version or STORE_SCHEMA_VERSION)


def _store_directory(root: Path, *, create: bool) -> Path:
    directory = root / STORE_DIRECTORY
    if directory.is_symlink() or _is_reparse_point(directory):
        raise StorePathInvalid("The workspace store directory is a link; the store refuses it")
    if directory.exists():
        if not directory.is_dir():
            raise StorePathInvalid("The workspace store directory is not a directory")
    elif create:
        directory.mkdir()
    else:
        raise StorePathInvalid("The workspace has no store; open it with create=True to initialise one")
    _check_inside(directory, root)
    return directory


def _check_inside(path: Path, root: Path) -> None:
    resolved = path.resolve()
    if os.path.normcase(str(resolved)) != os.path.normcase(os.path.abspath(path)) or not resolved.is_relative_to(root):
        raise StorePathInvalid("The workspace store resolves outside the workspace")


def _is_reparse_point(path: Path) -> bool:
    try:
        attributes = os.lstat(path).st_file_attributes  # type: ignore[attr-defined]
    except (OSError, AttributeError):
        return False
    return bool(attributes & 0x400)


def _engine(database: Path) -> Engine:
    engine = create_engine(
        "sqlite:///" + database.as_posix(),
        future=True,
        connect_args={"timeout": BUSY_TIMEOUT_MS / 1000, "check_same_thread": False},
    )

    @event.listens_for(engine, "connect")
    def _configure(dbapi_connection, _record) -> None:
        dbapi_connection.isolation_level = None
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.execute(f"PRAGMA busy_timeout={BUSY_TIMEOUT_MS}")
        cursor.execute("PRAGMA synchronous=FULL")
        cursor.close()

    @event.listens_for(engine, "begin")
    def _begin(connection) -> None:
        connection.exec_driver_sql("BEGIN")

    return engine
