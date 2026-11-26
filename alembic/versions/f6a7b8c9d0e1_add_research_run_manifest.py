"""add research run manifest and events

Revision ID: f6a7b8c9d0e1
Revises: e5f6a7b8c9d0
Create Date: 2026-10-21

Adds the run manifest columns and the run-event table. This revision is not
applied by the test suite. Applying it to a live database requires explicit
approval. PostgreSQL is not contacted.
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision: str = "f6a7b8c9d0e1"
down_revision: Union[str, Sequence[str], None] = "e5f6a7b8c9d0"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("research_runs", sa.Column("manifest_fingerprint", sa.String(length=64), nullable=True))
    op.add_column(
        "research_runs",
        sa.Column("manifest", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
    )
    op.create_table(
        "research_run_events",
        sa.Column("event_id", sa.String(length=48), nullable=False),
        sa.Column("run_id", sa.String(length=48), nullable=False),
        sa.Column("event_type", sa.String(length=40), nullable=False),
        sa.Column("status", sa.String(length=40), nullable=False),
        sa.Column("fingerprint", sa.String(length=64), nullable=True),
        sa.Column("payload", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["run_id"], ["research_runs.run_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("event_id"),
    )
    op.create_index("ix_research_run_events_run", "research_run_events", ["run_id"])


def downgrade() -> None:
    op.drop_index("ix_research_run_events_run", table_name="research_run_events")
    op.drop_table("research_run_events")
    op.drop_column("research_runs", "manifest")
    op.drop_column("research_runs", "manifest_fingerprint")
