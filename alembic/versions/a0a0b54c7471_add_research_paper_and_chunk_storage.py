"""add research paper and chunk storage

Revision ID: a0a0b54c7471
Revises: c4e8a91b2f10
Create Date: 2026-10-15 00:58:48.490621

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

                                        
revision: str = 'a0a0b54c7471'
down_revision: Union[str, Sequence[str], None] = 'c4e8a91b2f10'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
                                                                 
    op.create_table('research_papers',
    sa.Column('id', sa.String(length=200), nullable=False),
    sa.Column('title', sa.String(length=1000), nullable=False),
    sa.Column('authors', postgresql.JSONB(astext_type=sa.Text()), nullable=False),
    sa.Column('published_at', sa.Date(), nullable=True),
    sa.Column('doi', sa.String(length=200), nullable=True),
    sa.Column('arxiv_id', sa.String(length=100), nullable=True),
    sa.Column('source_url', sa.Text(), nullable=True),
    sa.Column('pdf_path', sa.Text(), nullable=True),
    sa.Column('pdf_sha256', sa.String(length=64), nullable=True),
    sa.Column('status', sa.String(length=20), server_default='new', nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.CheckConstraint("status IN ('new', 'processing', 'completed', 'failed')", name='ck_research_paper_status'),
    sa.PrimaryKeyConstraint('id')
    )
    op.create_index('uq_research_paper_arxiv_id', 'research_papers', ['arxiv_id'], unique=True, postgresql_where=sa.text('arxiv_id IS NOT NULL'))
    op.create_index('uq_research_paper_doi', 'research_papers', ['doi'], unique=True, postgresql_where=sa.text('doi IS NOT NULL'))
    op.create_table('research_chunks',
    sa.Column('id', sa.String(length=300), nullable=False),
    sa.Column('paper_id', sa.String(length=200), nullable=False),
    sa.Column('section', sa.String(length=100), nullable=True),
    sa.Column('page_start', sa.Integer(), nullable=False),
    sa.Column('page_end', sa.Integer(), nullable=False),
    sa.Column('text', sa.Text(), nullable=False),
    sa.Column('token_count', sa.Integer(), nullable=False),
    sa.Column('strategy', sa.String(length=40), nullable=True),
    sa.Column('chunking_config', postgresql.JSONB(astext_type=sa.Text()), nullable=False),
    sa.Column('content_sha256', sa.String(length=64), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.CheckConstraint('page_start >= 1 AND page_end >= page_start', name='ck_research_chunk_page_range'),
    sa.CheckConstraint('token_count >= 0', name='ck_research_chunk_token_count'),
    sa.ForeignKeyConstraint(['paper_id'], ['research_papers.id'], ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id')
    )
    op.create_index('ix_research_chunk_paper', 'research_chunks', ['paper_id'], unique=False)
                                  


def downgrade() -> None:
    """Downgrade schema."""
                                                                 
    op.drop_index('ix_research_chunk_paper', table_name='research_chunks')
    op.drop_table('research_chunks')
    op.drop_index('uq_research_paper_doi', table_name='research_papers', postgresql_where=sa.text('doi IS NOT NULL'))
    op.drop_index('uq_research_paper_arxiv_id', table_name='research_papers', postgresql_where=sa.text('arxiv_id IS NOT NULL'))
    op.drop_table('research_papers')
                                  
