"""add run-event sequence and stored artifacts

Revision ID: a7b8c9d0e1f2
Revises: f6a7b8c9d0e1
Create Date: 2026-10-28

Matches SQLite workspace store schema version 2: a per-run event sequence,
backfilled in the order events were listed before (created_at, then
event_id), its unique index, and the content-addressed artifact metadata
table. This revision is not applied by the test suite. Applying it to a live
database requires explicit approval. PostgreSQL is not contacted.
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision: str = "a7b8c9d0e1f2"
down_revision: Union[str, Sequence[str], None] = "f6a7b8c9d0e1"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("research_run_events", sa.Column("sequence", sa.Integer(), nullable=True))
    op.execute(
        "UPDATE research_run_events AS e SET sequence = ordered.position "
        "FROM (SELECT event_id, ROW_NUMBER() OVER (PARTITION BY run_id ORDER BY created_at, event_id) - 1 AS position "
        "FROM research_run_events) AS ordered WHERE e.event_id = ordered.event_id"
    )
    op.create_index("uq_research_run_events_sequence", "research_run_events", ["run_id", "sequence"], unique=True)
    op.create_table(
        "research_stored_artifacts",
        sa.Column("artifact_id", sa.String(length=48), nullable=False),
        sa.Column("run_id", sa.String(length=48), nullable=False),
        sa.Column("digest", sa.String(length=64), nullable=False),
        sa.Column("size_bytes", sa.BigInteger(), nullable=False),
        sa.Column("media_type", sa.String(length=80), nullable=False),
        sa.Column("kind", sa.String(length=20), nullable=False),
        sa.Column("stage", sa.String(length=32), nullable=True),
        sa.Column("producer", sa.String(length=80), nullable=False),
        sa.Column("producer_version", sa.String(length=32), nullable=True),
        sa.Column("fingerprint", sa.String(length=64), nullable=True),
        sa.Column("manifest_fingerprint", sa.String(length=64), nullable=True),
        sa.Column("provenance", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("schema_version", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["run_id"], ["research_runs.run_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("artifact_id"),
        sa.UniqueConstraint("run_id", "digest", name="uq_research_stored_artifact_content"),
        sa.CheckConstraint("schema_version = 1", name="ck_research_stored_artifact_schema"),
        sa.CheckConstraint(
            "kind IN ('report', 'table', 'figure', 'data', 'log', 'structure', 'trajectory', 'other')",
            name="ck_research_stored_artifact_kind",
        ),
        sa.CheckConstraint("size_bytes >= 0", name="ck_research_stored_artifact_size"),
    )
    op.create_index("ix_research_stored_artifacts_run", "research_stored_artifacts", ["run_id"])
    op.create_index("ix_research_stored_artifacts_digest", "research_stored_artifacts", ["digest"])


def downgrade() -> None:
    op.drop_index("ix_research_stored_artifacts_digest", table_name="research_stored_artifacts")
    op.drop_index("ix_research_stored_artifacts_run", table_name="research_stored_artifacts")
    op.drop_table("research_stored_artifacts")
    op.drop_index("uq_research_run_events_sequence", table_name="research_run_events")
    op.drop_column("research_run_events", "sequence")
