"""Phase 3 schema evolution: add `documents.file_hash` (SHA-256, NOT NULL, UNIQUE) safely.

Revision ID: 0003_add_file_hash
Revises: 0002_add_fts_tsv
Create Date: 2026-12-03 00:00:00

Production migration lesson (Expand -> Backfill -> Constrain):
  You can't blindly add a `NOT NULL UNIQUE` column to a table that already contains Phase 1/2
  documents. Instead:
    1. EXPAND: add nullable `file_hash TEXT`.
    2. BACKFILL: hash every existing document's file on disk with SHA-256 (falling back to a
       unique deterministic hash of its row ID if the disk file is missing or two legacy rows
       stored the same file before deduplication existed).
    3. CONSTRAIN: set `NOT NULL` and create `uq_documents_file_hash`.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path

import sqlalchemy as sa

from alembic import op

revision: str = "0003_add_file_hash"
down_revision: str | Sequence[str] | None = "0002_add_fts_tsv"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # 1. Expand: add nullable column first so existing rows don't fail.
    op.add_column("documents", sa.Column("file_hash", sa.Text(), nullable=True))

    # 2. Backfill existing Phase 1/2 rows safely without violating uniqueness.
    conn = op.get_bind()
    rows = conn.execute(sa.text("SELECT id, file_path FROM documents ORDER BY created_at ASC")).fetchall()

    seen_hashes: set[str] = set()
    for doc_id, file_path in rows:
        candidate: str | None = None
        if file_path:
            disk_path = Path(file_path)
            if disk_path.is_file():
                candidate = hashlib.sha256(disk_path.read_bytes()).hexdigest()

        # If disk file is missing or another legacy row already claimed that exact SHA-256,
        # derive a deterministic unique fallback so the migration never aborts.
        if candidate is None or candidate in seen_hashes:
            candidate = hashlib.sha256(f"legacy:{doc_id}".encode()).hexdigest()

        seen_hashes.add(candidate)
        conn.execute(
            sa.text("UPDATE documents SET file_hash = :file_hash WHERE id = :doc_id"),
            {"file_hash": candidate, "doc_id": doc_id},
        )

    # 3. Constrain: enforce NOT NULL + UNIQUE so PostgreSQL arbitrates concurrent duplicates.
    op.alter_column("documents", "file_hash", existing_type=sa.Text(), nullable=False)
    op.create_unique_constraint("uq_documents_file_hash", "documents", ["file_hash"])


def downgrade() -> None:
    op.drop_constraint("uq_documents_file_hash", "documents", type_="unique")
    op.drop_column("documents", "file_hash")
