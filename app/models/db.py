"""SQLAlchemy 2.0 ORM models for `documents` and `document_chunks`.

Schema design notes (why this structure works in production):
  1. One-to-many with `ON DELETE CASCADE`: deleting a `Document` automatically cleans up
     all of its chunks and vector entries atomically inside PostgreSQL.
  2. `chunk_metadata` maps to the SQL column `"metadata"` (JSONB): SQLAlchemy reserves
     the attribute name `.metadata` on every `DeclarativeBase` class, so renaming the
     Python attribute avoids a subtle runtime collision while keeping the exact SQL column
     name from `rag.md`.
  3. HNSW index (`vector_cosine_ops`): builds incrementally on an empty table (unlike
     IVFFlat, which needs pre-existing data for k-means clustering) and accelerates the
     `<=>` cosine distance operator used in `services/retrieval.py`.
  4. Schema evolution across phases: Phase 2 will add `tsv` (TSVECTOR + GIN index) and
     Phase 3 will add `file_hash` (SHA-256 UNIQUE) via new Alembic migrations.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from enum import StrEnum
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import Computed, DateTime, ForeignKey, Index, Integer, String, Text, UniqueConstraint, func
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.config import FTS_CONFIG_NAME
from app.core.database import Base

# Matches `nomic-embed-text` output vector size. If you switch to an embedding model with
# a different dimensionality (e.g. 1536), you'll create a migration to alter the column
# and re-embed stored documents.
EMBEDDING_DIMENSION = 768


class DocumentStatus(StrEnum):
    """Lifecycle states of an ingested document (ready for async ARQ workers in Phase 3)."""

    PENDING = "PENDING"
    PROCESSING = "PROCESSING"
    READY = "READY"
    FAILED = "FAILED"


class Document(Base):
    """Represents one uploaded file tracked by the knowledge base."""

    __tablename__ = "documents"
    __table_args__ = (UniqueConstraint("file_hash", name="uq_documents_file_hash"),)

    id: Mapped[uuid.UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    filename: Mapped[str] = mapped_column(Text, nullable=False)
    # SHA-256 hex digest of the raw file bytes for upload deduplication / idempotency.
    file_hash: Mapped[str] = mapped_column(Text, nullable=False)
    file_path: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default=DocumentStatus.PENDING)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    chunks: Mapped[list[DocumentChunk]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
    )


class DocumentChunk(Base):
    """A single overlapping text chunk plus its 768-dim embedding vector."""

    __tablename__ = "document_chunks"
    __table_args__ = (
        UniqueConstraint("document_id", "chunk_index", name="uq_document_chunks_doc_idx"),
        Index("ix_document_chunks_document_id", "document_id"),
        Index(
            "ix_document_chunks_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
        Index(
            "ix_document_chunks_tsv_gin",
            "tsv",
            postgresql_using="gin",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    document_id: Mapped[uuid.UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
    )
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    # Column is named `"metadata"` in PostgreSQL; Python attribute avoids `Base.metadata`.
    chunk_metadata: Mapped[dict[str, Any]] = mapped_column(
        "metadata",
        JSONB,
        nullable=False,
        default=dict,
    )
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBEDDING_DIMENSION), nullable=False)
    # STORED generated column computed automatically by PostgreSQL using our accent-insensitive
    # `public.rag_fts` text search config (`Computed` tells SQLAlchemy to omit it on INSERT).
    tsv: Mapped[Any] = mapped_column(
        TSVECTOR,
        Computed(f"to_tsvector('{FTS_CONFIG_NAME}'::regconfig, content)", persisted=True),
        nullable=True,
    )

    document: Mapped[Document] = relationship(back_populates="chunks")
