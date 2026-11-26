"""Errors for research-run persistence.

A database failure stays a failure. It is not reported as a saved run.
"""

from __future__ import annotations


class PersistenceError(Exception):
    """Base error for a research-run write or read."""

    code = "persistence_error"


class RecordNotFound(PersistenceError):
    """The run or artifact is not in the store."""

    code = "missing"


class PayloadInvalid(PersistenceError):
    """The record failed validation before a write."""

    code = "invalid"


class FingerprintConflict(PersistenceError):
    """The same stable id was submitted with a different fingerprint."""

    code = "conflict"


class LifecycleError(PersistenceError):
    """The requested lifecycle transition is not allowed."""

    code = "invalid_transition"


class PersistenceUnavailable(PersistenceError):
    """Persistence was requested, and no isolated store is available."""

    code = "unavailable"


class DatabaseWriteError(PersistenceError):
    """The database rejected or failed the write. Nothing was reported as saved."""

    code = "database_failure"


class StorePathInvalid(PersistenceError):
    """The workspace store location is missing, not a directory, a link, or outside the workspace."""

    code = "invalid_path"


class StoreCorrupt(PersistenceError):
    """The store file or its schema-version metadata cannot be trusted. Nothing was changed."""

    code = "store_corrupt"


class StoreSchemaUnsupported(PersistenceError):
    """The store was written by a newer ARC. It is opened by nothing older; nothing was changed."""

    code = "schema_unsupported"


class StoreUpgradeRequired(PersistenceError):
    """The store has an older schema. It is upgraded only when the caller asks for it."""

    code = "upgrade_required"


class ArtifactIntegrityError(PersistenceError):
    """Stored artifact bytes are missing, truncated, or do not match their digest."""

    code = "artifact_integrity"

    def __init__(self, message: str, *, reason: str) -> None:
        super().__init__(message)
        self.reason = reason


class ArtifactWriteFailed(PersistenceError):
    """The artifact bytes or their metadata were not stored. Nothing was reported as saved."""

    code = "artifact_write_failed"


class ResultNotPersisted(PersistenceError):
    """A computation finished in memory and its result row was not stored."""

    code = "result_not_persisted"

    def __init__(self, message: str, result: dict) -> None:
        super().__init__(message)
        self.result = result
