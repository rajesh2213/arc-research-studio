"""SQLAlchemy ORM tables for the research knowledge graph."""

from __future__ import annotations

from datetime import date, datetime, timezone

from sqlalchemy import (
    LargeBinary,
    CheckConstraint,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    PrimaryKeyConstraint,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass

class ResearchPaperRow(Base):
    __tablename__= "research_papers"
    __table_args__ = (
        Index(
            "uq_research_paper_doi",
            "doi",
            unique=True,
            postgresql_where=text("doi IS NOT NULL"),
        ),
        Index(
            "uq_research_paper_arxiv_id",
            "arxiv_id",
            unique=True,
            postgresql_where=text("arxiv_id IS NOT NULL"),
        ),
        CheckConstraint(
            "status IN ('new', 'processing', 'completed', 'failed')",
            name="ck_research_paper_status",
        ),
    )

    id: Mapped[str] = mapped_column(String(200), primary_key=True)
    title: Mapped[str] = mapped_column(String(1000), nullable=False)
    authors: Mapped[list[str]] = mapped_column(JSONB, nullable=False)
    published_at: Mapped[date | None] = mapped_column(Date, nullable=True)
    doi: Mapped[str | None] = mapped_column(String(200), nullable=True)
    arxiv_id: Mapped[str | None] = mapped_column(String(100), nullable=True)
    source_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    pdf_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    pdf_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="new")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now())

    chunks: Mapped[list["ResearchChunkRow"]] = relationship(
        foreign_keys="ResearchChunkRow.paper_id",
        back_populates="paper",
        cascade="all, delete-orphan",
    )

    def __repr__(self) -> str:
        return f"<ResearchPaperRow(id={self.id}, title={self.title}, doi={self.doi}, arxiv_id={self.arxiv_id}, status={self.status})>"


class ResearchChunkRow(Base):
    __tablename__= "research_chunks"
    __table_args__ = (
        CheckConstraint(
            "page_start >= 1 AND page_end >= page_start",
            name="ck_research_chunk_page_range",
        ),
        CheckConstraint(
            "token_count >= 0",
            name="ck_research_chunk_token_count",
        ),
        Index("ix_research_chunk_paper", "paper_id"),
    )

    id: Mapped[str] = mapped_column(String(300), primary_key=True)
    paper_id: Mapped[str] = mapped_column(String(200), ForeignKey("research_papers.id", ondelete="CASCADE"), nullable=False)
    section: Mapped[str] = mapped_column(String(100), nullable=True)
    page_start: Mapped[int] = mapped_column(Integer, nullable=False)
    page_end: Mapped[int] = mapped_column(Integer, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    token_count: Mapped[int] = mapped_column(Integer, nullable=False)
    strategy: Mapped[str] = mapped_column(String(40), nullable=True)
    chunking_config: Mapped[dict] = mapped_column(JSONB, nullable=False, default=dict)
    content_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now())

    paper: Mapped["ResearchPaperRow"] = relationship(
        foreign_keys=[paper_id],
        back_populates="chunks"
    )
    embeddings: Mapped[list["ResearchChunkEmbeddingRow"]] = relationship(
        back_populates="chunk",
        cascade="all, delete-orphan",
    )

    def __repr__(self) -> str:
        return f"<ResearchChunkRow(id={self.id}, paper_id={self.paper_id}, section={self.section}, page_start={self.page_start}, page_end={self.page_end}, token_count={self.token_count}, strategy={self.strategy})>"


class ResearchChunkEmbeddingRow(Base):

    __tablename__ = "research_chunk_embeddings"
    __table_args__ = (
        PrimaryKeyConstraint("chunk_id", "model_name", name="pk_research_chunk_embeddings"),
        CheckConstraint("dimension > 0", name="ck_research_chunk_embedding_dimension"),
        CheckConstraint(
            "length(vector) = dimension * 4",
            name="ck_research_chunk_embedding_byte_length",
        ),
        Index("ix_research_chunk_embedding_model", "model_name"),
    )

    chunk_id: Mapped[str] = mapped_column(
        String(300),
        ForeignKey("research_chunks.id", ondelete="CASCADE"),
        nullable=False,
    )
    model_name: Mapped[str] = mapped_column(String(200), nullable=False)
    dimension: Mapped[int] = mapped_column(Integer, nullable=False)
    vector: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    content_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )

    chunk: Mapped["ResearchChunkRow"] = relationship(
        foreign_keys=[chunk_id],
        back_populates="embeddings",
    )

    def __repr__(self) -> str:
        return (
            f"<ResearchChunkEmbeddingRow(chunk_id={self.chunk_id}, "
            f"model_name={self.model_name}, dimension={self.dimension})>"
        )


class ResearchEntityRow(Base):
    __tablename__ = "research_entities"
    __table_args__ = (
        UniqueConstraint(
            "entity_type",
            "normalized_name",
            name="uq_research_entity_type_name",
        ),
        CheckConstraint(
            "entity_type IN "
            "('Paper', 'Method', 'Dataset', 'Metric', 'Claim', 'Limitation')",
            name="ck_research_entity_type",
        ),
        Index("ix_research_enitity_name", "normalized_name"),
    )

    id: Mapped[str] = mapped_column(String(200), primary_key=True)
    entity_type: Mapped[str] = mapped_column(String(32), nullable=False)
    canonical_name: Mapped[str] = mapped_column(String(500), nullable=False)
    normalized_name: Mapped[str] = mapped_column(String(500), nullable=False)
    attributes: Mapped[dict] = mapped_column(JSONB, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )

    outgoing: Mapped[list["ResearchRelationshipRow"]] = relationship(
        foreign_keys="ResearchRelationshipRow.source_entity_id",
        back_populates="source",
        cascade="all, delete-orphan",
    )
    incoming: Mapped[list["ResearchRelationshipRow"]] = relationship(
        foreign_keys="ResearchRelationshipRow.target_entity_id",
        back_populates="target",
        cascade="all, delete-orphan",
    )

    def __repr__(self) -> str:
        return f"<ResearchEntityRow(id={self.id}, entity_type={self.entity_type}, canonical_name={self.canonical_name}, normalized_name={self.normalized_name})>"


class ResearchRelationshipRow(Base):
    __tablename__ = "research_relationships"
    __table_args__ = (
        UniqueConstraint(
            "source_entity_id",
            "relationship_type",
            "target_entity_id",
            name="uq_research_relationship_type_name",
        ),
        CheckConstraint(
            "relationship_type IN "
            "('INTRODUCES', 'USES', 'EXTENDS', 'EVALUATES_ON', 'REPORTS', "
            "'SUPPORTS', 'CONTRADICTS', 'IDENTIFIES_LIMITATION')",
            name="ck_research_relationship_type",
        ),
        CheckConstraint(
            "confidence IS NULL OR (confidence >= 0.0 AND confidence <= 1.0)",
            name="ck_research_relationship_confidence",
        ),
        Index("ix_research_relationship_source", "source_entity_id"),
        Index("ix_research_relationship_target", "target_entity_id"),
    )

    id: Mapped[str] = mapped_column(String(200), primary_key=True)
    source_entity_id: Mapped[str] = mapped_column(
        ForeignKey("research_entities.id", ondelete="CASCADE"), nullable=False
    )
    relationship_type: Mapped[str] = mapped_column(String(40), nullable=False)
    target_entity_id: Mapped[str] = mapped_column(
        ForeignKey("research_entities.id", ondelete="CASCADE"), nullable=False
    )
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )

    source: Mapped["ResearchEntityRow"] = relationship(
        foreign_keys=[source_entity_id],
        back_populates="outgoing",
    )
    target: Mapped["ResearchEntityRow"] = relationship(
        foreign_keys=[target_entity_id],
        back_populates="incoming",
    )
    evidence: Mapped[list["RelationshipEvidenceRow"]] = relationship(
        back_populates="relationship",
        cascade="all, delete-orphan",
    )


class RelationshipEvidenceRow(Base):
    __tablename__ = "relationship_evidence"
    __table_args__ = (
        UniqueConstraint(
            "relationship_id",
            "chunk_id",
            "quote_hash",
            name="uq_relationship_evidence_fingerprint",
        ),
        CheckConstraint(
            "evidence_role IN ('general', 'source_claim', 'target_claim')",
            name="ck_relationship_evidence_role",
        ),
        Index("ix_relationship_evidence_chunk", "chunk_id"),
        Index("ix_relationship_evidence_paper", "paper_id"),
    )

    id: Mapped[str] = mapped_column(String(200), primary_key=True)
    relationship_id: Mapped[str] = mapped_column(
        ForeignKey("research_relationships.id", ondelete="CASCADE"), nullable=False
    )
    paper_id: Mapped[str] = mapped_column(String(200), nullable=False)
    chunk_id: Mapped[str] = mapped_column(String(300), nullable=False)
    page_start: Mapped[int | None] = mapped_column(Integer, nullable=True)
    page_end: Mapped[int | None] = mapped_column(Integer, nullable=True)
    quote: Mapped[str] = mapped_column(Text, nullable=False)
    quote_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    evidence_role: Mapped[str] = mapped_column(
        String(32), nullable=False, default="general"
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    relationship: Mapped["ResearchRelationshipRow"] = relationship(
        back_populates="evidence",
    )
