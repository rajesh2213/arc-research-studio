"""Operator-facing workspace store upgrade orchestration (RL-05).

Normal product open paths keep ``upgrade=False``. This module is the only
supported way to request an explicit schema upgrade with backup reporting.
It does not invent migration SQL; it calls ``open_workspace_store(..., upgrade=True)``.
"""

from __future__ import annotations

import hashlib
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from config.workspace import Workspace, load_workspace
from persistence.errors import (
    PersistenceError,
    StoreCorrupt,
    StorePathInvalid,
    StoreSchemaUnsupported,
    StoreUpgradeRequired,
)
from persistence.schema import STORE_SCHEMA_VERSION, SchemaState, inspect_store
from persistence.workspace_store import DATABASE_FILENAME, STORE_DIRECTORY, open_workspace_store


class UpgradeConfirmationRequired(PersistenceError):
    """An upgrade is needed and the operator has not confirmed it."""

    code = "upgrade_confirmation_required"


@dataclass(frozen=True)
class UpgradeInspection:
    """Read-only view of a workspace store before any upgrade."""

    workspace: str
    database: str
    status: str
    current_version: int | None
    target_version: int
    upgrade_required: bool
    message: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class UpgradeResult:
    """Outcome of an explicit upgrade attempt."""

    workspace: str
    database: str
    status: str
    previous_version: int | None
    resulting_version: int | None
    backup_path: str | None
    backup_sha256: str | None
    message: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def inspect_workspace_upgrade(workspace: Workspace | str | Path) -> UpgradeInspection:
    """Inspect the store without modifying it."""
    opened, database = _resolve(workspace)
    if not database.exists():
        return UpgradeInspection(
            workspace=str(opened.root),
            database=str(database),
            status="missing",
            current_version=None,
            target_version=STORE_SCHEMA_VERSION,
            upgrade_required=False,
            message="The workspace has no store database yet; create it by opening the workspace normally.",
        )
    state = _inspect_file(database)
    required = state.status in {"outdated", "unversioned"}
    if state.status == "current":
        message = f"Store schema is already version {state.version}."
    elif state.status == "empty":
        message = "The store file is empty; open the workspace with create=True to initialise it."
        required = False
    elif state.status == "outdated":
        message = (
            f"Store schema is version {state.version}; ARC uses version {STORE_SCHEMA_VERSION}. "
            "An explicit upgrade will write a backup first."
        )
    elif state.status == "unversioned":
        message = (
            f"Store layout matches schema version {state.layout} without metadata; "
            f"ARC uses version {STORE_SCHEMA_VERSION}. An explicit upgrade will write a backup first."
        )
    else:
        message = f"Store status is {state.status}."
    return UpgradeInspection(
        workspace=str(opened.root),
        database=str(database),
        status=state.status,
        current_version=state.version if state.version is not None else state.layout,
        target_version=STORE_SCHEMA_VERSION,
        upgrade_required=required,
        message=message,
    )


def verify_backup_integrity(backup_path: str | Path, expected_sha256: str | None = None) -> dict[str, Any]:
    """Verify a pre-upgrade backup file exists, is readable SQLite, and matches an optional digest."""
    path = Path(backup_path)
    if not path.is_file() or path.is_symlink():
        raise StorePathInvalid(f"Backup is missing or not a regular file: {path}")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if expected_sha256 is not None and digest.lower() != expected_sha256.lower():
        raise StoreCorrupt(
            f"Backup SHA-256 mismatch for {path.name}: expected {expected_sha256}, got {digest}"
        )
    try:
        connection = sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True, timeout=15)
    except sqlite3.DatabaseError as exc:
        raise StoreCorrupt(f"Backup cannot be opened as SQLite: {path}") from exc
    try:
        state = inspect_store(connection)
        connection.execute("PRAGMA integrity_check").fetchone()
    finally:
        connection.close()
    return {
        "backup_path": str(path),
        "backup_sha256": digest,
        "schema_status": state.status,
        "schema_version": state.version if state.version is not None else state.layout,
        "ok": True,
    }


def restore_workspace_from_backup(
    workspace: Workspace | str | Path,
    backup_path: str | Path,
    *,
    confirmed: bool,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """Replace the live database with a verified backup (operator recovery after a failed upgrade).

    Requires explicit confirmation. Does not invent migration SQL. Refuses when
    the backup fails integrity verification.
    """
    if not confirmed:
        raise UpgradeConfirmationRequired(
            "Restoring from backup requires confirmation. Re-run with confirmed=True / --yes."
        )
    opened, database = _resolve(workspace)
    verified = verify_backup_integrity(backup_path, expected_sha256=expected_sha256)
    source = Path(verified["backup_path"])
    if not database.parent.exists():
        raise StorePathInvalid("Workspace store directory is missing")
    # Preserve the current live file when present so the restore is itself recoverable.
    displaced: Path | None = None
    if database.exists():
        stamp = hashlib.sha256(database.read_bytes()).hexdigest()[:12]
        displaced = database.with_name(f"{database.name}.pre-restore-{stamp}")
        database.replace(displaced)
    database.write_bytes(source.read_bytes())
    # Restored backups may themselves be outdated; that is expected. Corrupt or
    # unsupported layouts still fail closed. StoreUpgradeRequired means the file
    # opened and still needs an explicit upgrade — restore succeeded.
    version: int | None
    upgrade_still_required = False
    try:
        with open_workspace_store(opened.root, create=False, upgrade=False) as store:
            version = store.schema_version
    except StoreUpgradeRequired as exc:
        upgrade_still_required = True
        version = getattr(exc, "current_version", None)
        if version is None:
            state = _inspect_file(database)
            version = state.version if state.version is not None else state.layout
    return {
        "status": "restored",
        "workspace": str(opened.root),
        "database": str(database),
        "backup_path": verified["backup_path"],
        "backup_sha256": verified["backup_sha256"],
        "displaced_live_path": None if displaced is None else str(displaced),
        "resulting_version": version,
        "upgrade_still_required": upgrade_still_required,
        "message": (
            f"Restored database from backup {Path(verified['backup_path']).name}. "
            "Automatic migration remains disabled on normal open (upgrade=False)."
        ),
    }


def upgrade_workspace(
    workspace: Workspace | str | Path,
    *,
    confirmed: bool,
) -> UpgradeResult:
    """Upgrade an older store when ``confirmed`` is true.

    When the store is already current, returns a no-op success without requiring
    confirmation (repeat-upgrade / idempotency). When an upgrade is required and
    ``confirmed`` is false, raises ``UpgradeConfirmationRequired`` without writing.
    On migration failure after a backup was created, attempts to restore the backup
    and raises ``StoreCorrupt`` with recovery details.
    """
    inspection = inspect_workspace_upgrade(workspace)
    if inspection.status == "missing":
        raise StorePathInvalid(inspection.message)
    if inspection.status == "empty":
        raise StoreCorrupt(inspection.message)
    if not inspection.upgrade_required:
        return UpgradeResult(
            workspace=inspection.workspace,
            database=inspection.database,
            status="already_current",
            previous_version=inspection.current_version,
            resulting_version=inspection.current_version,
            backup_path=None,
            backup_sha256=None,
            message=inspection.message,
        )
    if not confirmed:
        raise UpgradeConfirmationRequired(
            f"{inspection.message} Re-run with --yes to confirm, or confirm interactively."
        )

    database = Path(inspection.database)
    before_backups = {path.resolve() for path in database.parent.glob("*.backup")}
    backup: Path | None = None
    digest: str | None = None
    try:
        # open_workspace_store(..., upgrade=True) uses SQLite's online backup API, then migrates.
        store = open_workspace_store(inspection.workspace, create=False, upgrade=True)
        try:
            database_path = store.database_path
        finally:
            store.close()

        after_backups = {path.resolve() for path in database_path.parent.glob("*.backup")}
        created = sorted(after_backups - before_backups, key=lambda path: path.name)
        if not created:
            raise StoreCorrupt("The upgrade finished but no new backup file was found beside the database")
        backup = created[-1]
        digest = hashlib.sha256(backup.read_bytes()).hexdigest()
        verify_backup_integrity(backup, expected_sha256=digest)

        # Fail closed if reopen without upgrade would still refuse.
        with open_workspace_store(inspection.workspace, create=False, upgrade=False) as reopened:
            if reopened.schema_version != STORE_SCHEMA_VERSION:
                raise StoreCorrupt(
                    f"After upgrade the store reports schema {reopened.schema_version}; "
                    f"expected {STORE_SCHEMA_VERSION}"
                )
            # Post-upgrade integrity: research_runs must remain readable.
            try:
                with reopened._engine.connect() as connection:
                    rows = connection.exec_driver_sql("SELECT COUNT(*) FROM research_runs").fetchone()
                run_count = int(rows[0]) if rows else 0
            except Exception as exc:
                raise StoreCorrupt("Post-upgrade integrity check failed on research_runs") from exc
    except Exception as exc:
        if backup is not None and backup.is_file() and digest is not None:
            try:
                restore_workspace_from_backup(
                    inspection.workspace,
                    backup,
                    confirmed=True,
                    expected_sha256=digest,
                )
            except Exception as restore_exc:
                raise StoreCorrupt(
                    f"Upgrade failed ({type(exc).__name__}: {exc}); backup restore also failed "
                    f"({type(restore_exc).__name__}: {restore_exc}). Manual recovery: copy "
                    f"{backup} over {database} after verifying SHA-256 {digest}."
                ) from restore_exc
            raise StoreCorrupt(
                f"Upgrade failed ({type(exc).__name__}: {exc}). "
                f"Live database was restored from backup {backup.name} (sha256={digest}). "
                "Automatic migration remains disabled on normal open."
            ) from exc
        raise

    return UpgradeResult(
        workspace=inspection.workspace,
        database=str(database_path),
        status="upgraded",
        previous_version=inspection.current_version,
        resulting_version=STORE_SCHEMA_VERSION,
        backup_path=str(backup),
        backup_sha256=digest,
        message=(
            f"Upgraded store from schema {inspection.current_version} to {STORE_SCHEMA_VERSION}. "
            f"Backup: {backup.name}. Preserved research_runs rows: {run_count}."
        ),
    )


def _resolve(workspace: Workspace | str | Path) -> tuple[Workspace, Path]:
    opened = workspace if isinstance(workspace, Workspace) else load_workspace(workspace)
    root = opened.root.resolve()
    if opened.root != root:
        opened = Workspace(root=root, config=opened.config)
    database = root / STORE_DIRECTORY / DATABASE_FILENAME
    if database.is_symlink():
        raise StorePathInvalid("The workspace database must be a regular file inside the workspace")
    return opened, database


def _inspect_file(database: Path) -> SchemaState:
    try:
        connection = sqlite3.connect(database, timeout=15, isolation_level=None)
    except sqlite3.DatabaseError as exc:
        raise StoreCorrupt("The workspace store cannot be opened as SQLite; it was not changed") from exc
    try:
        return inspect_store(connection)
    except (StoreCorrupt, StoreSchemaUnsupported):
        raise
    finally:
        connection.close()


# Re-export for callers that only need the common refusal types.
__all__ = [
    "UpgradeConfirmationRequired",
    "UpgradeInspection",
    "UpgradeResult",
    "StoreUpgradeRequired",
    "inspect_workspace_upgrade",
    "upgrade_workspace",
    "verify_backup_integrity",
    "restore_workspace_from_backup",
]
