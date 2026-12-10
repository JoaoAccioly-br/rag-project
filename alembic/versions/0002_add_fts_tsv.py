"""Phase 2 schema evolution: accent-insensitive PostgreSQL FTS (`tsv` generated column + GIN index).

Revision ID: 0002_add_fts_tsv
Revises: 0001_initial_tables
Create Date: 2026-12-02 22:45:00

Educational highlights:
  1. `unaccent` + custom `public.rag_fts` text search configuration:
     Normalizes accents (`descalcificação` -> `descalcificacao`, `niño` -> `nino`,
     `über` -> `uber`) before applying the configured dictionary (`FTS_LANGUAGE`,
     default `simple` for multilingual coverage).
  2. `GENERATED ALWAYS AS (to_tsvector('public.rag_fts'::regconfig, content)) STORED`:
     PostgreSQL automatically backfills `tsv` for all existing Phase 1 chunks during this
     migration and keeps it in sync on every future INSERT/UPDATE. Notice the 2-argument
     `to_tsvector(regconfig, text)` overload is required because it is `IMMUTABLE` (the
     1-argument overload is `STABLE` and rejected in generated columns).
  3. GIN index (`USING gin (tsv)`):
     Inverted index mapping every lexeme -> list of matching chunk rows, making lexical
     keyword search sub-millisecond even on large corpora.
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op
from app.core.config import FTS_CONFIG_NAME, FTS_DICTIONARIES, get_settings

revision: str = "0002_add_fts_tsv"
down_revision: str | Sequence[str] | None = "0001_initial_tables"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    settings = get_settings()
    fts_language = settings.fts_language
    stem_dictionary = FTS_DICTIONARIES[fts_language]

    # 1. Enable built-in PostgreSQL accent folding (`unaccent`).
    op.execute("CREATE EXTENSION IF NOT EXISTS unaccent")

    # 2. Build a custom text search configuration copying `pg_catalog.<fts_language>`
    #    and prepending `public.unaccent` for accented/non-ASCII words.
    op.execute(f"DROP TEXT SEARCH CONFIGURATION IF EXISTS {FTS_CONFIG_NAME}")
    op.execute(f"CREATE TEXT SEARCH CONFIGURATION {FTS_CONFIG_NAME} (COPY = pg_catalog.{fts_language})")
    op.execute(
        f"ALTER TEXT SEARCH CONFIGURATION {FTS_CONFIG_NAME} "
        f"ALTER MAPPING FOR hword, hword_part, word "
        f"WITH public.unaccent, {stem_dictionary}"
    )

    # 3. Add a STORED generated tsvector column (backfills existing Phase 1 rows automatically).
    op.execute(
        f"""
        ALTER TABLE document_chunks
        ADD COLUMN tsv tsvector
        GENERATED ALWAYS AS (to_tsvector('{FTS_CONFIG_NAME}'::regconfig, content)) STORED
        """
    )

    # 4. Create the GIN inverted index for fast `tsv @@ tsquery` lookups.
    op.execute("CREATE INDEX ix_document_chunks_tsv_gin ON document_chunks USING gin (tsv)")


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS ix_document_chunks_tsv_gin")
    op.execute("ALTER TABLE document_chunks DROP COLUMN IF EXISTS tsv")
    op.execute(f"DROP TEXT SEARCH CONFIGURATION IF EXISTS {FTS_CONFIG_NAME}")
