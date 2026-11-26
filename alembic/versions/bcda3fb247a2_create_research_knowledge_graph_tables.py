"""create research knowledge graph tables

Revision ID: bcda3fb247a2
Revises: 
Create Date: 2026-10-14 12:59:10.710891

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

                                        
revision: str = 'bcda3fb247a2'
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
                                                                 
    op.create_table('research_entities',
    sa.Column('id', sa.String(length=200), nullable=False),
    sa.Column('entity_type', sa.String(length=32), nullable=False),
    sa.Column('canonical_name', sa.String(length=500), nullable=False),
    sa.Column('normalized_name', sa.String(length=500), nullable=False),
    sa.Column('attributes', postgresql.JSONB(astext_type=sa.Text()), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.CheckConstraint("entity_type In ('Paper', 'Method', 'Dataset', 'Metric', 'Claim', 'Limitation')", name='ck_research_entity_type'),
    sa.PrimaryKeyConstraint('id'),
    sa.UniqueConstraint('entity_type', 'normalized_name', name='uq_research_entity_type_name')
    )
    op.create_index('ix_research_enitity_name', 'research_entities', ['normalized_name'], unique=False)
    op.create_table('research_relationships',
    sa.Column('id', sa.String(length=200), nullable=False),
    sa.Column('source_entity_id', sa.String(length=200), nullable=False),
    sa.Column('relationship_type', sa.String(length=40), nullable=False),
    sa.Column('target_entity_id', sa.String(length=200), nullable=False),
    sa.Column('confidence', sa.Float(), nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.CheckConstraint("relationship_type In ('INTRODUCES', 'USES', 'EXTENDS', 'EVALUATES_ON', 'REPORTS', 'SUPPORTS', 'CONTRADICTS', 'IDENTIFIED_LIMITATION')", name='ck_research_relationship_type'),
    sa.CheckConstraint('confidence IS NULL OR(confidence >= 0.0 AND confidence <= 1.0)', name='ck_research_relationship_confidence'),
    sa.ForeignKeyConstraint(['source_entity_id'], ['research_entities.id'], ondelete='CASCADE'),
    sa.ForeignKeyConstraint(['target_entity_id'], ['research_entities.id'], ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id'),
    sa.UniqueConstraint('source_entity_id', 'relationship_type', 'target_entity_id', name='uq_research_relationship_type_name')
    )
    op.create_index('ix_research_relationship_source', 'research_relationships', ['source_entity_id'], unique=False)
    op.create_index('ix_research_relationship_target', 'research_relationships', ['target_entity_id'], unique=False)
    op.create_table('relationship_evidence',
    sa.Column('id', sa.String(length=200), nullable=False),
    sa.Column('relationship_id', sa.String(length=200), nullable=False),
    sa.Column('paper_id', sa.String(length=200), nullable=False),
    sa.Column('chunk_id', sa.String(length=300), nullable=False),
    sa.Column('page_start', sa.Integer(), nullable=True),
    sa.Column('page_end', sa.Integer(), nullable=True),
    sa.Column('quote', sa.Text(), nullable=False),
    sa.Column('quote_hash', sa.String(length=64), nullable=False),
    sa.Column('evidence_role', sa.String(length=32), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.CheckConstraint("evidence_role IN ('general', 'source_claim', 'target_claim')", name='ck_relationship_evidence_role'),
    sa.ForeignKeyConstraint(['relationship_id'], ['research_relationships.id'], ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id'),
    sa.UniqueConstraint('relationship_id', 'chunk_id', 'quote_hash', name='uq_relationship_evidence_fingerprint')
    )
    op.create_index('ix_relationship_evidence_chunk', 'relationship_evidence', ['chunk_id'], unique=False)
    op.create_index('ix_relationship_evidence_paper', 'relationship_evidence', ['paper_id'], unique=False)
                                  


def downgrade() -> None:
    """Downgrade schema."""
                                                                 
    op.drop_index('ix_relationship_evidence_paper', table_name='relationship_evidence')
    op.drop_index('ix_relationship_evidence_chunk', table_name='relationship_evidence')
    op.drop_table('relationship_evidence')
    op.drop_index('ix_research_relationship_target', table_name='research_relationships')
    op.drop_index('ix_research_relationship_source', table_name='research_relationships')
    op.drop_table('research_relationships')
    op.drop_index('ix_research_enitity_name', table_name='research_entities')
    op.drop_table('research_entities')
                                  
