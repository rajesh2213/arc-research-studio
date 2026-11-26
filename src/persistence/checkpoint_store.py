"""Checkpoint store backed by the research-run repository.

``durable`` is true only when the caller has a backend that can be reopened.
A single row write uses one database transaction. This store does not claim
PostgreSQL crash safety.
"""

from __future__ import annotations

from agents.research_checkpoint import CHECKPOINT_INVALID, ResearchCheckpoint, validate_checkpoint
from persistence.errors import DatabaseWriteError, PersistenceError, RecordNotFound
from persistence.repository import ResearchRunRepository


class SqlCheckpointStore:
    """Save and load checkpoints through ``ResearchRunRepository``."""

    def __init__(self, repository: ResearchRunRepository, *, durable: bool) -> None:
        self.repository = repository
        self.durable = durable

    def save(self, checkpoint: ResearchCheckpoint) -> None:
        stored = validate_checkpoint(checkpoint)
        self.repository.save_checkpoint(stored.model_dump(mode="json"))

    def load(self, run_id: str, checkpoint_id: str) -> ResearchCheckpoint:
        try:
            payload = self.repository.load_checkpoint(run_id, checkpoint_id)
        except RecordNotFound:
            raise ValueError(CHECKPOINT_INVALID) from None
        except PersistenceError:
            raise
        except DatabaseWriteError:
            raise
        return validate_checkpoint(payload)

    def has_decision(self, run_id: str, decision_id: str) -> bool:
        return self.repository.has_decision(run_id, decision_id)

    def note_decision(self, run_id: str, decision_id: str) -> None:
        self.repository.note_decision(run_id, decision_id)
