"""fix relationship_type check to IDENTIFIES_LIMITATION

Revision ID: c4e8a91b2f10
Revises: bcda3fb247a2
Create Date: 2026-10-14

The initial migration used IDENTIFIED_LIMITATION (typo). Align with
RelationshipType.IDENTIFIES_LIMITATION.
"""

from typing import Sequence, Union

from alembic import op

revision: str = "c4e8a91b2f10"
down_revision: Union[str, Sequence[str], None] = "bcda3fb247a2"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.drop_constraint(
        "ck_research_relationship_type",
        "research_relationships",
        type_="check",
    )
    op.create_check_constraint(
        "ck_research_relationship_type",
        "research_relationships",
        "relationship_type IN "
        "('INTRODUCES', 'USES', 'EXTENDS', 'EVALUATES_ON', 'REPORTS', "
        "'SUPPORTS', 'CONTRADICTS', 'IDENTIFIES_LIMITATION')",
    )


def downgrade() -> None:
    op.drop_constraint(
        "ck_research_relationship_type",
        "research_relationships",
        type_="check",
    )
    op.create_check_constraint(
        "ck_research_relationship_type",
        "research_relationships",
        "relationship_type IN "
        "('INTRODUCES', 'USES', 'EXTENDS', 'EVALUATES_ON', 'REPORTS', "
        "'SUPPORTS', 'CONTRADICTS', 'IDENTIFIED_LIMITATION')",
    )
