"""Research-run persistence.

Importing this package does not open a database connection.
"""

from persistence.errors import (
    DatabaseWriteError,
    FingerprintConflict,
    LifecycleError,
    PayloadInvalid,
    PersistenceUnavailable,
    RecordNotFound,
)
from persistence.repository import ResearchRunRepository
from persistence.service import ResearchPersistenceService

__all__ = [
    "DatabaseWriteError",
    "FingerprintConflict",
    "LifecycleError",
    "PayloadInvalid",
    "PersistenceUnavailable",
    "RecordNotFound",
    "ResearchPersistenceService",
    "ResearchRunRepository",
]
