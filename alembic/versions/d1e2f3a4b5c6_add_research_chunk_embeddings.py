"""add research_chunk_embeddings table

Revision ID: d1e2f3a4b5c6
Revises: a0a0b54c7471
Create Date: 2026-10-15

Stores dense vectors as little-endian float32 BYTEA keyed by
(chunk_id, model_name). See embeddings.vector_codec for the binary contract.
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "d1e2f3a4b5c6"
down_revision: Union[str, Sequence[str], None] = "a0a0b54c7471"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "research_chunk_embeddings",
        sa.Column("chunk_id", sa.String(length=300), nullable=False),
        sa.Column("model_name", sa.String(length=200), nullable=False),
        sa.Column("dimension", sa.Integer(), nullable=False),
        sa.Column("vector", sa.LargeBinary(), nullable=False),
        sa.Column("content_sha256", sa.String(length=64), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "dimension > 0", name="ck_research_chunk_embedding_dimension"
        ),
        sa.CheckConstraint(
            "length(vector) = dimension * 4",
            name="ck_research_chunk_embedding_byte_length",
        ),
        sa.ForeignKeyConstraint(
            ["chunk_id"],
            ["research_chunks.id"],
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint(
            "chunk_id", "model_name", name="pk_research_chunk_embeddings"
        ),
    )
    op.create_index(
        "ix_research_chunk_embedding_model",
        "research_chunk_embeddings",
        ["model_name"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(
        "ix_research_chunk_embedding_model",
        table_name="research_chunk_embeddings",
    )
    op.drop_table("research_chunk_embeddings")
