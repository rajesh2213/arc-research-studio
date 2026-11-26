"""add research run persistence tables

Revision ID: e5f6a7b8c9d0
Revises: d1e2f3a4b5c6
Create Date: 2026-10-21

Creates research-run, hypothesis, specification, computation, evaluation,
provenance, and checkpoint tables. This revision is not applied by the test
suite. Applying it to a live database requires explicit approval.
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision: str = "e5f6a7b8c9d0"
down_revision: Union[str, Sequence[str], None] = "d1e2f3a4b5c6"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_LIFECYCLE = "lifecycle IN ('running', 'paused', 'interrupted', 'completed', 'limited', 'failed', 'rejected')"


def upgrade() -> None:
    op.create_table(
        "research_runs",
        sa.Column("run_id", sa.String(length=48), nullable=False),
        sa.Column("question", sa.Text(), nullable=False),
        sa.Column("configuration", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("configuration_fingerprint", sa.String(length=64), nullable=False),
        sa.Column("lifecycle", sa.String(length=20), nullable=False),
        sa.Column("stage", sa.String(length=32), nullable=True),
        sa.Column("schema_version", sa.Integer(), nullable=False),
        sa.Column("workflow_version", sa.String(length=32), nullable=False),
        sa.Column("checkpoint_id", sa.String(length=48), nullable=True),
        sa.Column("checkpoint_schema_version", sa.Integer(), nullable=True),
        sa.Column("stop_reason", sa.Text(), nullable=True),
        sa.Column("failure_reason", sa.Text(), nullable=True),
        sa.Column("provenance", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(_LIFECYCLE, name="ck_research_run_lifecycle"),
        sa.CheckConstraint("schema_version = 1", name="ck_research_run_schema"),
        sa.PrimaryKeyConstraint("run_id"),
    )
    op.create_index("ix_research_runs_lifecycle", "research_runs", ["lifecycle"], unique=False)
    op.create_table(
        "research_hypotheses",
        sa.Column("run_id", sa.String(length=48), nullable=False),
        sa.Column("hypothesis_id", sa.String(length=80), nullable=False),
        sa.Column("task_id", sa.String(length=80), nullable=True),
        sa.Column("kind", sa.String(length=20), nullable=False),
        sa.Column("established", sa.Boolean(), nullable=False),
        sa.Column("schema_version", sa.Integer(), nullable=False),
        sa.Column("supporting_references", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("contradicting_references", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("unresolved_references", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("content_fingerprint", sa.String(length=64), nullable=False),
        sa.Column("payload", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.CheckConstraint("schema_version = 1", name="ck_research_hypothesis_schema"),
        sa.ForeignKeyConstraint(["run_id"], ["research_runs.run_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("run_id", "hypothesis_id"),
    )
    op.create_index("ix_research_hypotheses_run", "research_hypotheses", ["run_id"], unique=False)
    op.create_table(
        "research_specifications",
        sa.Column("run_id", sa.String(length=48), nullable=False),
        sa.Column("specification_id", sa.String(length=48), nullable=False),
        sa.Column("task_id", sa.String(length=80), nullable=True),
        sa.Column("fingerprint", sa.String(length=64), nullable=False),
        sa.Column("schema_version", sa.Integer(), nullable=False),
        sa.Column("template_id", sa.String(length=80), nullable=False),
        sa.Column("template_version", sa.String(length=32), nullable=False),
        sa.Column("operation", sa.String(length=80), nullable=False),
        sa.Column("operation_version", sa.String(length=32), nullable=False),
        sa.Column("executed", sa.Boolean(), nullable=False),
        sa.Column("payload", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.CheckConstraint("schema_version = 1", name="ck_research_specification_schema"),
        sa.ForeignKeyConstraint(["run_id"], ["research_runs.run_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("run_id", "specification_id"),
    )
    op.create_index("ix_research_specifications_fingerprint", "research_specifications", ["fingerprint"], unique=False)
    op.create_index("ix_research_specifications_run", "research_specifications", ["run_id"], unique=False)
    op.create_table(
        "research_computations",
        sa.Column("run_id", sa.String(length=48), nullable=False),
        sa.Column("result_id", sa.String(length=80), nullable=False),
        sa.Column("task_id", sa.String(length=80), nullable=True),
        sa.Column("request_id", sa.String(length=80), nullable=False),
        sa.Column("operation", sa.String(length=80), nullable=False),
        sa.Column("schema_version", sa.Integer(), nullable=False),
        sa.Column("simulator_version", sa.String(length=32), nullable=True),
        sa.Column("executed", sa.Boolean(), nullable=False),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("content_fingerprint", sa.String(length=64), nullable=False),
        sa.Column("errors", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("payload", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.CheckConstraint("schema_version = 1", name="ck_research_computation_schema"),
        sa.ForeignKeyConstraint(["run_id"], ["research_runs.run_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("run_id", "result_id"),
    )
    op.create_index("ix_research_computations_operation", "research_computations", ["operation"], unique=False)
    op.create_index("ix_research_computations_run", "research_computations", ["run_id"], unique=False)
    op.create_table(
        "research_evaluations",
        sa.Column("run_id", sa.String(length=48), nullable=False),
        sa.Column("result_id", sa.String(length=80), nullable=False),
        sa.Column("task_id", sa.String(length=80), nullable=True),
        sa.Column("specification_id", sa.String(length=48), nullable=True),
        sa.Column("specification_fingerprint", sa.String(length=64), nullable=True),
        sa.Column("request_fingerprint", sa.String(length=64), nullable=True),
        sa.Column("result_fingerprint", sa.String(length=64), nullable=True),
        sa.Column("schema_version", sa.Integer(), nullable=False),
        sa.Column("executed", sa.Boolean(), nullable=False),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("errors", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("payload", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.CheckConstraint("schema_version = 1", name="ck_research_evaluation_schema"),
        sa.ForeignKeyConstraint(["run_id"], ["research_runs.run_id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(
            ["run_id", "specification_id"],
            ["research_specifications.run_id", "research_specifications.specification_id"],
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("run_id", "result_id"),
    )
    op.create_index("ix_research_evaluations_specification", "research_evaluations", ["specification_id"], unique=False)
    op.create_index("ix_research_evaluations_run", "research_evaluations", ["run_id"], unique=False)
    op.create_table(
        "research_provenance_links",
        sa.Column("link_id", sa.String(length=48), nullable=False),
        sa.Column("run_id", sa.String(length=48), nullable=False),
        sa.Column("artifact_type", sa.String(length=32), nullable=False),
        sa.Column("artifact_id", sa.String(length=80), nullable=False),
        sa.Column("relation", sa.String(length=40), nullable=False),
        sa.Column("source_type", sa.String(length=32), nullable=False),
        sa.Column("source_id", sa.String(length=80), nullable=False),
        sa.Column("fingerprint", sa.String(length=64), nullable=True),
        sa.CheckConstraint(
            "artifact_type IN ('hypothesis', 'specification', 'computation', 'evaluation', 'checkpoint')",
            name="ck_research_provenance_artifact_type",
        ),
        sa.ForeignKeyConstraint(["run_id"], ["research_runs.run_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("link_id"),
        sa.UniqueConstraint(
            "run_id",
            "artifact_type",
            "artifact_id",
            "relation",
            "source_type",
            "source_id",
            name="uq_research_provenance_link",
        ),
    )
    op.create_index("ix_research_provenance_run", "research_provenance_links", ["run_id"], unique=False)
    op.create_table(
        "research_checkpoints",
        sa.Column("run_id", sa.String(length=48), nullable=False),
        sa.Column("checkpoint_id", sa.String(length=48), nullable=False),
        sa.Column("schema_version", sa.Integer(), nullable=False),
        sa.Column("stage", sa.String(length=32), nullable=False),
        sa.Column("lifecycle", sa.String(length=20), nullable=False),
        sa.Column("fingerprint", sa.String(length=64), nullable=False),
        sa.Column("payload", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.CheckConstraint("schema_version = 1", name="ck_research_checkpoint_schema"),
        sa.ForeignKeyConstraint(["run_id"], ["research_runs.run_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("run_id", "checkpoint_id"),
    )
    op.create_index("ix_research_checkpoints_run", "research_checkpoints", ["run_id"], unique=False)
    op.create_table(
        "research_checkpoint_decisions",
        sa.Column("run_id", sa.String(length=48), nullable=False),
        sa.Column("decision_id", sa.String(length=80), nullable=False),
        sa.Column("action_id", sa.String(length=80), nullable=True),
        sa.Column("action_type", sa.String(length=40), nullable=True),
        sa.ForeignKeyConstraint(["run_id"], ["research_runs.run_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("run_id", "decision_id"),
    )
    op.create_index(
        "ix_research_checkpoint_decisions_run",
        "research_checkpoint_decisions",
        ["run_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_research_checkpoint_decisions_run", table_name="research_checkpoint_decisions")
    op.drop_table("research_checkpoint_decisions")
    op.drop_index("ix_research_checkpoints_run", table_name="research_checkpoints")
    op.drop_table("research_checkpoints")
    op.drop_index("ix_research_provenance_run", table_name="research_provenance_links")
    op.drop_table("research_provenance_links")
    op.drop_index("ix_research_evaluations_run", table_name="research_evaluations")
    op.drop_index("ix_research_evaluations_specification", table_name="research_evaluations")
    op.drop_table("research_evaluations")
    op.drop_index("ix_research_computations_run", table_name="research_computations")
    op.drop_index("ix_research_computations_operation", table_name="research_computations")
    op.drop_table("research_computations")
    op.drop_index("ix_research_specifications_run", table_name="research_specifications")
    op.drop_index("ix_research_specifications_fingerprint", table_name="research_specifications")
    op.drop_table("research_specifications")
    op.drop_index("ix_research_hypotheses_run", table_name="research_hypotheses")
    op.drop_table("research_hypotheses")
    op.drop_index("ix_research_runs_lifecycle", table_name="research_runs")
    op.drop_table("research_runs")
