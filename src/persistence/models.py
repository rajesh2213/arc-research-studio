"""ORM tables for research runs and their artifacts.

These tables use a separate metadata from the knowledge-graph models.
``JSON`` compiles to SQLite JSON in isolated tests and to PostgreSQL ``JSONB``
when that dialect is used. The Alembic revision that creates the PostgreSQL
tables is not applied by this module.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKeyConstraint,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

RESEARCH_RUN_SCHEMA_VERSION = 1
RESEARCH_WORKFLOW_VERSION = "b5.c5"
LIFECYCLES = (
    "running",
    "paused",
    "interrupted",
    "completed",
    "limited",
    "failed",
    "rejected",
)
TERMINAL_LIFECYCLES = frozenset({"completed", "limited", "failed", "rejected"})
ARTIFACT_TYPES = ("hypothesis", "specification", "computation", "evaluation", "checkpoint")
STORED_ARTIFACT_SCHEMA_VERSION = 1
# File artifacts kept by content address. "structure" and "trajectory" are reserved for molecular data.
STORED_ARTIFACT_KINDS = ("report", "table", "figure", "data", "log", "structure", "trajectory", "other")
STORED_MEDIA_TYPES = (
    "application/json",
    "text/plain",
    "text/markdown",
    "text/csv",
    "text/tab-separated-values",
    "image/png",
    "image/jpeg",
    "application/octet-stream",
)

Payload = JSON().with_variant(JSONB(), "postgresql")


class ResearchPersistenceBase(DeclarativeBase):
    """Metadata for research-run tables only."""


class ResearchRunRow(ResearchPersistenceBase):
    """One research run. A terminal lifecycle is not rewritten in place."""

    __tablename__ = "research_runs"
    __table_args__ = (
        CheckConstraint(
            "lifecycle IN ('running', 'paused', 'interrupted', 'completed', 'limited', 'failed', 'rejected')",
            name="ck_research_run_lifecycle",
        ),
        CheckConstraint(
            "schema_version = 1",
            name="ck_research_run_schema",
        ),
        Index("ix_research_runs_lifecycle", "lifecycle"),
    )

    run_id: Mapped[str] = mapped_column(String(48), primary_key=True)
    question: Mapped[str] = mapped_column(Text, nullable=False)
    configuration: Mapped[dict] = mapped_column(Payload, nullable=False)
    configuration_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    lifecycle: Mapped[str] = mapped_column(String(20), nullable=False)
    stage: Mapped[str | None] = mapped_column(String(32), nullable=True)
    schema_version: Mapped[int] = mapped_column(Integer, nullable=False)
    workflow_version: Mapped[str] = mapped_column(String(32), nullable=False)
    checkpoint_id: Mapped[str | None] = mapped_column(String(48), nullable=True)
    checkpoint_schema_version: Mapped[int | None] = mapped_column(Integer, nullable=True)
    stop_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    failure_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    provenance: Mapped[dict] = mapped_column(Payload, nullable=False)
    manifest_fingerprint: Mapped[str | None] = mapped_column(String(64), nullable=True)
    manifest: Mapped[dict | None] = mapped_column(Payload, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class ResearchHypothesisRow(ResearchPersistenceBase):
    """A hypothesis as it was supplied. Persistence does not establish it."""

    __tablename__ = "research_hypotheses"
    __table_args__ = (
        ForeignKeyConstraint(["run_id"], ["research_runs.run_id"], ondelete="CASCADE"),
        CheckConstraint("schema_version = 1", name="ck_research_hypothesis_schema"),
        Index("ix_research_hypotheses_run", "run_id"),
    )

    run_id: Mapped[str] = mapped_column(String(48), primary_key=True)
    hypothesis_id: Mapped[str] = mapped_column(String(80), primary_key=True)
    task_id: Mapped[str | None] = mapped_column(String(80), nullable=True)
    kind: Mapped[str] = mapped_column(String(20), nullable=False)
    established: Mapped[bool] = mapped_column(Boolean, nullable=False)
    schema_version: Mapped[int] = mapped_column(Integer, nullable=False)
    supporting_references: Mapped[list] = mapped_column(Payload, nullable=False)
    contradicting_references: Mapped[list] = mapped_column(Payload, nullable=False)
    unresolved_references: Mapped[list] = mapped_column(Payload, nullable=False)
    content_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    payload: Mapped[dict] = mapped_column(Payload, nullable=False)


class ResearchSpecificationRow(ResearchPersistenceBase):
    """A validated experiment specification and its configuration fingerprint."""

    __tablename__ = "research_specifications"
    __table_args__ = (
        ForeignKeyConstraint(["run_id"], ["research_runs.run_id"], ondelete="CASCADE"),
        CheckConstraint("schema_version = 1", name="ck_research_specification_schema"),
        Index("ix_research_specifications_fingerprint", "fingerprint"),
        Index("ix_research_specifications_run", "run_id"),
    )

    run_id: Mapped[str] = mapped_column(String(48), primary_key=True)
    specification_id: Mapped[str] = mapped_column(String(48), primary_key=True)
    task_id: Mapped[str | None] = mapped_column(String(80), nullable=True)
    fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    schema_version: Mapped[int] = mapped_column(Integer, nullable=False)
    template_id: Mapped[str] = mapped_column(String(80), nullable=False)
    template_version: Mapped[str] = mapped_column(String(32), nullable=False)
    operation: Mapped[str] = mapped_column(String(80), nullable=False)
    operation_version: Mapped[str] = mapped_column(String(32), nullable=False)
    executed: Mapped[bool] = mapped_column(Boolean, nullable=False)
    payload: Mapped[dict] = mapped_column(Payload, nullable=False)


class ResearchComputationRow(ResearchPersistenceBase):
    """A C1 or C2 result, including a failed result with no fabricated output."""

    __tablename__ = "research_computations"
    __table_args__ = (
        ForeignKeyConstraint(["run_id"], ["research_runs.run_id"], ondelete="CASCADE"),
        CheckConstraint("schema_version = 1", name="ck_research_computation_schema"),
        Index("ix_research_computations_operation", "operation"),
        Index("ix_research_computations_run", "run_id"),
    )

    run_id: Mapped[str] = mapped_column(String(48), primary_key=True)
    result_id: Mapped[str] = mapped_column(String(80), primary_key=True)
    task_id: Mapped[str | None] = mapped_column(String(80), nullable=True)
    request_id: Mapped[str] = mapped_column(String(80), nullable=False)
    operation: Mapped[str] = mapped_column(String(80), nullable=False)
    schema_version: Mapped[int] = mapped_column(Integer, nullable=False)
    simulator_version: Mapped[str | None] = mapped_column(String(32), nullable=True)
    executed: Mapped[bool] = mapped_column(Boolean, nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False)
    content_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    errors: Mapped[list] = mapped_column(Payload, nullable=False)
    payload: Mapped[dict] = mapped_column(Payload, nullable=False)


class ResearchEvaluationRow(ResearchPersistenceBase):
    """A C4 evaluation. Specification, request, and result fingerprints stay distinct."""

    __tablename__ = "research_evaluations"
    __table_args__ = (
        ForeignKeyConstraint(["run_id"], ["research_runs.run_id"], ondelete="CASCADE"),
        ForeignKeyConstraint(
            ["run_id", "specification_id"],
            ["research_specifications.run_id", "research_specifications.specification_id"],
            ondelete="CASCADE",
        ),
        CheckConstraint("schema_version = 1", name="ck_research_evaluation_schema"),
        Index("ix_research_evaluations_specification", "specification_id"),
        Index("ix_research_evaluations_run", "run_id"),
    )

    run_id: Mapped[str] = mapped_column(String(48), primary_key=True)
    result_id: Mapped[str] = mapped_column(String(80), primary_key=True)
    task_id: Mapped[str | None] = mapped_column(String(80), nullable=True)
    specification_id: Mapped[str | None] = mapped_column(String(48), nullable=True)
    specification_fingerprint: Mapped[str | None] = mapped_column(String(64), nullable=True)
    request_fingerprint: Mapped[str | None] = mapped_column(String(64), nullable=True)
    result_fingerprint: Mapped[str | None] = mapped_column(String(64), nullable=True)
    schema_version: Mapped[int] = mapped_column(Integer, nullable=False)
    executed: Mapped[bool] = mapped_column(Boolean, nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False)
    errors: Mapped[list] = mapped_column(Payload, nullable=False)
    payload: Mapped[dict] = mapped_column(Payload, nullable=False)


class ResearchProvenanceLinkRow(ResearchPersistenceBase):
    """A relationship between artifacts. The link stores ids and fingerprints, not a second payload."""

    __tablename__ = "research_provenance_links"
    __table_args__ = (
        ForeignKeyConstraint(["run_id"], ["research_runs.run_id"], ondelete="CASCADE"),
        UniqueConstraint(
            "run_id",
            "artifact_type",
            "artifact_id",
            "relation",
            "source_type",
            "source_id",
            name="uq_research_provenance_link",
        ),
        CheckConstraint(
            "artifact_type IN ('hypothesis', 'specification', 'computation', 'evaluation', 'checkpoint')",
            name="ck_research_provenance_artifact_type",
        ),
        Index("ix_research_provenance_run", "run_id"),
    )

    link_id: Mapped[str] = mapped_column(String(48), primary_key=True)
    run_id: Mapped[str] = mapped_column(String(48), nullable=False)
    artifact_type: Mapped[str] = mapped_column(String(32), nullable=False)
    artifact_id: Mapped[str] = mapped_column(String(80), nullable=False)
    relation: Mapped[str] = mapped_column(String(40), nullable=False)
    source_type: Mapped[str] = mapped_column(String(32), nullable=False)
    source_id: Mapped[str] = mapped_column(String(80), nullable=False)
    fingerprint: Mapped[str | None] = mapped_column(String(64), nullable=True)


class ResearchCheckpointRow(ResearchPersistenceBase):
    """One validated checkpoint payload for a run."""

    __tablename__ = "research_checkpoints"
    __table_args__ = (
        ForeignKeyConstraint(["run_id"], ["research_runs.run_id"], ondelete="CASCADE"),
        CheckConstraint("schema_version = 1", name="ck_research_checkpoint_schema"),
        Index("ix_research_checkpoints_run", "run_id"),
    )

    run_id: Mapped[str] = mapped_column(String(48), primary_key=True)
    checkpoint_id: Mapped[str] = mapped_column(String(48), primary_key=True)
    schema_version: Mapped[int] = mapped_column(Integer, nullable=False)
    stage: Mapped[str] = mapped_column(String(32), nullable=False)
    lifecycle: Mapped[str] = mapped_column(String(20), nullable=False)
    fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    payload: Mapped[dict] = mapped_column(Payload, nullable=False)


class ResearchCheckpointDecisionRow(ResearchPersistenceBase):
    """An approval decision id recorded for one run."""

    __tablename__ = "research_checkpoint_decisions"
    __table_args__ = (
        ForeignKeyConstraint(["run_id"], ["research_runs.run_id"], ondelete="CASCADE"),
        Index("ix_research_checkpoint_decisions_run", "run_id"),
    )

    run_id: Mapped[str] = mapped_column(String(48), primary_key=True)
    decision_id: Mapped[str] = mapped_column(String(80), primary_key=True)
    action_id: Mapped[str | None] = mapped_column(String(80), nullable=True)
    action_type: Mapped[str | None] = mapped_column(String(40), nullable=True)


class ResearchRunEventRow(ResearchPersistenceBase):
    """One run event: resume, computation intent, lifecycle or observability record.

    ``sequence`` is the event's position within its run. It is nullable only so
    that rows written before the column existed can be backfilled by a migration.
    """

    __tablename__ = "research_run_events"
    __table_args__ = (
        ForeignKeyConstraint(["run_id"], ["research_runs.run_id"], ondelete="CASCADE"),
        Index("ix_research_run_events_run", "run_id"),
        Index("uq_research_run_events_sequence", "run_id", "sequence", unique=True),
    )

    event_id: Mapped[str] = mapped_column(String(48), primary_key=True)
    run_id: Mapped[str] = mapped_column(String(48), nullable=False)
    event_type: Mapped[str] = mapped_column(String(40), nullable=False)
    status: Mapped[str] = mapped_column(String(40), nullable=False)
    fingerprint: Mapped[str | None] = mapped_column(String(64), nullable=True)
    payload: Mapped[dict] = mapped_column(Payload, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    sequence: Mapped[int | None] = mapped_column(Integer, nullable=True)


class ResearchStoredArtifactRow(ResearchPersistenceBase):
    """Metadata of one content-addressed file artifact. The bytes live in the workspace artifact directory.

    The row records what a producer declared; it does not establish that the
    content is scientifically correct.
    """

    __tablename__ = "research_stored_artifacts"
    __table_args__ = (
        ForeignKeyConstraint(["run_id"], ["research_runs.run_id"], ondelete="CASCADE"),
        UniqueConstraint("run_id", "digest", name="uq_research_stored_artifact_content"),
        CheckConstraint("schema_version = 1", name="ck_research_stored_artifact_schema"),
        CheckConstraint(
            "kind IN ('report', 'table', 'figure', 'data', 'log', 'structure', 'trajectory', 'other')",
            name="ck_research_stored_artifact_kind",
        ),
        CheckConstraint("size_bytes >= 0", name="ck_research_stored_artifact_size"),
        Index("ix_research_stored_artifacts_run", "run_id"),
        Index("ix_research_stored_artifacts_digest", "digest"),
    )

    artifact_id: Mapped[str] = mapped_column(String(48), primary_key=True)
    run_id: Mapped[str] = mapped_column(String(48), nullable=False)
    digest: Mapped[str] = mapped_column(String(64), nullable=False)
    size_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False)
    media_type: Mapped[str] = mapped_column(String(80), nullable=False)
    kind: Mapped[str] = mapped_column(String(20), nullable=False)
    stage: Mapped[str | None] = mapped_column(String(32), nullable=True)
    producer: Mapped[str] = mapped_column(String(80), nullable=False)
    producer_version: Mapped[str | None] = mapped_column(String(32), nullable=True)
    fingerprint: Mapped[str | None] = mapped_column(String(64), nullable=True)
    manifest_fingerprint: Mapped[str | None] = mapped_column(String(64), nullable=True)
    provenance: Mapped[list] = mapped_column(Payload, nullable=False)
    schema_version: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


# ST-02 (schema v3): first-class records that previously lived only in checkpoint JSON.
FIRST_CLASS_RECORD_SCHEMA_VERSION = 1


class ResearchDecisionRow(ResearchPersistenceBase):
    """A research decision record queryable by run (ST-02)."""

    __tablename__ = "research_decisions"
    __table_args__ = (
        ForeignKeyConstraint(["run_id"], ["research_runs.run_id"], ondelete="CASCADE"),
        CheckConstraint("schema_version = 1", name="ck_research_decision_schema"),
        Index("ix_research_decisions_run", "run_id"),
        Index("ix_research_decisions_fingerprint", "fingerprint"),
    )

    run_id: Mapped[str] = mapped_column(String(48), primary_key=True)
    decision_id: Mapped[str] = mapped_column(String(80), primary_key=True)
    kind: Mapped[str] = mapped_column(String(40), nullable=False)
    fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    payload: Mapped[dict] = mapped_column(Payload, nullable=False)
    schema_version: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class ResearchMethodRecordRow(ResearchPersistenceBase):
    """A method-development record queryable by run (ST-02)."""

    __tablename__ = "research_method_records"
    __table_args__ = (
        ForeignKeyConstraint(["run_id"], ["research_runs.run_id"], ondelete="CASCADE"),
        CheckConstraint("schema_version = 1", name="ck_research_method_record_schema"),
        Index("ix_research_method_records_run", "run_id"),
        Index("ix_research_method_records_fingerprint", "fingerprint"),
    )

    run_id: Mapped[str] = mapped_column(String(48), primary_key=True)
    record_id: Mapped[str] = mapped_column(String(80), primary_key=True)
    stage: Mapped[str] = mapped_column(String(40), nullable=False)
    fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    payload: Mapped[dict] = mapped_column(Payload, nullable=False)
    schema_version: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class ResearchReportRow(ResearchPersistenceBase):
    """A research report record queryable by run (ST-02)."""

    __tablename__ = "research_reports"
    __table_args__ = (
        ForeignKeyConstraint(["run_id"], ["research_runs.run_id"], ondelete="CASCADE"),
        CheckConstraint("schema_version = 1", name="ck_research_report_schema"),
        Index("ix_research_reports_run", "run_id"),
        Index("ix_research_reports_fingerprint", "fingerprint"),
    )

    run_id: Mapped[str] = mapped_column(String(48), primary_key=True)
    report_id: Mapped[str] = mapped_column(String(80), primary_key=True)
    format: Mapped[str] = mapped_column(String(40), nullable=False)
    fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    payload: Mapped[dict] = mapped_column(Payload, nullable=False)
    schema_version: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class ResearchProtocolRecordRow(ResearchPersistenceBase):
    """An evaluation protocol record stored as a first-class workspace row (ST-02)."""

    __tablename__ = "research_protocol_records"
    __table_args__ = (
        CheckConstraint("schema_version = 1", name="ck_research_protocol_record_schema"),
        Index("ix_research_protocol_records_fingerprint", "fingerprint"),
    )

    protocol_id: Mapped[str] = mapped_column(String(80), primary_key=True)
    version: Mapped[str] = mapped_column(String(40), primary_key=True)
    fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    payload: Mapped[dict] = mapped_column(Payload, nullable=False)
    schema_version: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
