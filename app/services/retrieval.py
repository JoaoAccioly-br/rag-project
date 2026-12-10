"""Hybrid retrieval powered by PostgreSQL: pgvector + Full-Text Search (tsvector) + RRF.

Phase 2 architecture:
  1. `retrieve_vector_chunks`: Semantic search via pgvector cosine distance (`<=>` + HNSW).
     Great for synonyms, paraphrasing, and cross-lingual meaning.
  2. `retrieve_fts_chunks`: Lexical search via PostgreSQL `tsvector` + GIN index using our
     accent-insensitive `public.rag_fts` config and OR-relaxed `plainto_tsquery`.
     Great for exact codes (`E04`), product names (`AquaPure`), and domain jargon.
  3. `reciprocal_rank_fusion` (RRF): Combines both ranked lists by rank position rather than
     incompatible raw score scales:
         RRF(d) = sum(1 / (k + rank_i(d)))   with default k = 60.
  4. `document_ids` scoping: Optional filter applied to both vector and FTS queries so users
     can narrow search to specific files while still excluding non-READY documents.

Why two modular queries + Python RRF instead of one giant SQL CTE?
  - `retrieve_vector_chunks`, `retrieve_fts_chunks`, and `reciprocal_rank_fusion` are each
    independently unit-testable and directly reusable in Phase 4's `evals/eval_retrieval.py`
    (Vector-only vs. Hybrid RRF Recall@5 benchmark).
  - Note on async SQLAlchemy: both queries run sequentially on the shared `AsyncSession`
    because a single SQLAlchemy session must never be shared across `asyncio.gather(...)`.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import dataclass

from langchain_core.embeddings import Embeddings
from sqlalchemy import Text, cast, func, select, true
from sqlalchemy.dialects.postgresql import REGCONFIG, TSQUERY
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import FTS_CONFIG_NAME
from app.core.providers import format_query_text
from app.models.db import Document, DocumentChunk, DocumentStatus
from app.models.schemas import SearchMode


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    """Internal representation of a ranked chunk returned by vector, FTS, or hybrid retrieval."""

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    filename: str
    chunk_index: int
    content: str
    page: int | None
    score: float
    vector_score: float | None = None
    fts_score: float | None = None


def _normalize_document_ids(document_ids: Sequence[uuid.UUID] | None) -> list[uuid.UUID] | None:
    """Preserve None (search all READY docs) or deduplicate an explicit document ID filter."""
    if document_ids is None:
        return None
    return list(dict.fromkeys(document_ids))


def _extract_page(chunk: DocumentChunk) -> int | None:
    raw_page = chunk.chunk_metadata.get("page")
    return int(raw_page) if isinstance(raw_page, int) else None


async def embed_query_text(
    embedder: Embeddings,
    question: str,
    *,
    embedding_model: str = "embeddinggemma-2",
    query_prefix: str | None = None,
) -> list[float]:
    """Format `question` with its model-specific query prefix and embed it once."""
    formatted_query = format_query_text(
        question,
        embedding_model=embedding_model,
        query_prefix=query_prefix,
    )
    return await embedder.aembed_query(formatted_query)


async def retrieve_vector_chunks(
    db: AsyncSession,
    embedder: Embeddings,
    question: str,
    top_k: int = 5,
    document_ids: Sequence[uuid.UUID] | None = None,
    embedding_model: str = "embeddinggemma-2",
    query_prefix: str | None = None,
    query_vector: Sequence[float] | None = None,
) -> list[RetrievedChunk]:
    """Embed `question` (or reuse `query_vector`) and fetch top-k READY chunks via pgvector."""
    scoped_ids = _normalize_document_ids(document_ids)
    if scoped_ids is not None and not scoped_ids:
        return []

    vector = (
        list(query_vector)
        if query_vector is not None
        else await embed_query_text(
            embedder,
            question,
            embedding_model=embedding_model,
            query_prefix=query_prefix,
        )
    )

    # `cosine_distance` compiles to PostgreSQL's `document_chunks.embedding <=> :param`,
    # allowing the planner to use our `hnsw (embedding vector_cosine_ops)` index.
    distance_expr = DocumentChunk.embedding.cosine_distance(vector).label("distance")
    stmt = (
        select(DocumentChunk, Document.filename, distance_expr)
        .join(Document, DocumentChunk.document_id == Document.id)
        .where(Document.status == DocumentStatus.READY)
    )
    if scoped_ids is not None:
        stmt = stmt.where(Document.id.in_(scoped_ids))

    stmt = stmt.order_by(distance_expr.asc()).limit(top_k)
    rows = (await db.execute(stmt)).all()

    return [
        RetrievedChunk(
            chunk_id=chunk.id,
            document_id=chunk.document_id,
            filename=filename,
            chunk_index=chunk.chunk_index,
            content=chunk.content,
            page=_extract_page(chunk),
            score=round(1.0 - float(distance), 4),
            vector_score=round(1.0 - float(distance), 4),
            fts_score=None,
        )
        for chunk, filename, distance in rows
    ]


async def retrieve_fts_chunks(
    db: AsyncSession,
    question: str,
    top_k: int = 5,
    document_ids: Sequence[uuid.UUID] | None = None,
    fts_config: str = FTS_CONFIG_NAME,
) -> list[RetrievedChunk]:
    """Run accent-insensitive PostgreSQL Full-Text Search ranked by cover density (`ts_rank_cd`).

    Why OR-relaxed `plainto_tsquery` instead of raw `AND`?
      Natural-language questions often include extra conversational words (e.g., "how do I
      *fix* error E04?") that don't appear verbatim in the manual. Strict `AND` returns 0 rows
      in that case, whereas replacing `' & '` with `' | '` matches any chunk containing one or
      more terms while `ts_rank_cd` floats chunks matching the MOST query terms to rank #1.
    """
    scoped_ids = _normalize_document_ids(document_ids)
    if scoped_ids is not None and not scoped_ids:
        return []

    # Compute the OR-relaxed tsquery once inside a 1-row CTE and reuse it for both the
    # GIN-indexed `@@` filter and `ts_rank_cd` scoring. Punctuation-only queries produce
    # an empty tsquery (`''::tsquery`), which safely matches 0 rows without raising errors.
    tsq_expr = cast(
        func.replace(
            cast(func.plainto_tsquery(cast(fts_config, REGCONFIG), question), Text),
            " & ",
            " | ",
        ),
        TSQUERY,
    ).label("tsq")
    query_cte = select(tsq_expr).cte("fts_query")
    rank_expr = func.ts_rank_cd(DocumentChunk.tsv, query_cte.c.tsq).label("fts_rank")

    stmt = (
        select(DocumentChunk, Document.filename, rank_expr)
        .join(Document, DocumentChunk.document_id == Document.id)
        .join(query_cte, true())
        .where(Document.status == DocumentStatus.READY)
        .where(DocumentChunk.tsv.op("@@")(query_cte.c.tsq))
    )
    if scoped_ids is not None:
        stmt = stmt.where(Document.id.in_(scoped_ids))

    stmt = stmt.order_by(rank_expr.desc(), DocumentChunk.chunk_index.asc()).limit(top_k)
    rows = (await db.execute(stmt)).all()

    return [
        RetrievedChunk(
            chunk_id=chunk.id,
            document_id=chunk.document_id,
            filename=filename,
            chunk_index=chunk.chunk_index,
            content=chunk.content,
            page=_extract_page(chunk),
            score=round(float(fts_rank), 4),
            vector_score=None,
            fts_score=round(float(fts_rank), 4),
        )
        for chunk, filename, fts_rank in rows
    ]


def reciprocal_rank_fusion(
    vector_chunks: Sequence[RetrievedChunk],
    fts_chunks: Sequence[RetrievedChunk],
    top_k: int = 5,
    k: int = 60,
) -> list[RetrievedChunk]:
    """Merge vector and FTS rankings using Reciprocal Rank Fusion (Cormack et al., 2009).

    Formula:
        score(chunk) = sum_{retriever} 1 / (k + rank)

    Because RRF depends only on 1-based rank positions (not raw cosine or ts_rank scales),
    a chunk ranked high by BOTH retrievers gets roughly 2x the score of a single-signal hit.
    """
    rrf_scores: dict[uuid.UUID, float] = {}
    best_ranks: dict[uuid.UUID, int] = {}
    chunks_by_id: dict[uuid.UUID, RetrievedChunk] = {}
    vector_scores: dict[uuid.UUID, float | None] = {}
    fts_scores: dict[uuid.UUID, float | None] = {}

    for rank, chunk in enumerate(vector_chunks, start=1):
        cid = chunk.chunk_id
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (k + rank))
        best_ranks[cid] = min(best_ranks.get(cid, rank), rank)
        chunks_by_id.setdefault(cid, chunk)
        vector_scores[cid] = chunk.vector_score if chunk.vector_score is not None else chunk.score

    for rank, chunk in enumerate(fts_chunks, start=1):
        cid = chunk.chunk_id
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (k + rank))
        best_ranks[cid] = min(best_ranks.get(cid, rank), rank)
        chunks_by_id.setdefault(cid, chunk)
        fts_scores[cid] = chunk.fts_score if chunk.fts_score is not None else chunk.score

    ranked_ids = sorted(
        chunks_by_id.keys(),
        key=lambda cid: (
            -rrf_scores[cid],
            best_ranks[cid],
            # On an exact RRF & rank tie, prefer semantic vector hits deterministically
            # instead of letting random UUID lexicographical order decide.
            0 if vector_scores.get(cid) is not None else 1,
            str(chunks_by_id[cid].document_id),
            chunks_by_id[cid].chunk_index,
        ),
    )[:top_k]

    fused: list[RetrievedChunk] = []
    for cid in ranked_ids:
        base = chunks_by_id[cid]
        fused.append(
            RetrievedChunk(
                chunk_id=base.chunk_id,
                document_id=base.document_id,
                filename=base.filename,
                chunk_index=base.chunk_index,
                content=base.content,
                page=base.page,
                score=round(rrf_scores[cid], 6),
                vector_score=vector_scores.get(cid),
                fts_score=fts_scores.get(cid),
            )
        )
    return fused


async def retrieve_hybrid_chunks(
    db: AsyncSession,
    embedder: Embeddings,
    question: str,
    top_k: int = 5,
    document_ids: Sequence[uuid.UUID] | None = None,
    rrf_k: int = 60,
    fts_config: str = FTS_CONFIG_NAME,
    embedding_model: str = "embeddinggemma-2",
    query_prefix: str | None = None,
    query_vector: Sequence[float] | None = None,
) -> list[RetrievedChunk]:
    """Run vector search + FTS over an expanded candidate pool, then fuse via RRF."""
    scoped_ids = _normalize_document_ids(document_ids)
    if scoped_ids is not None and not scoped_ids:
        return []

    # Pull a wider candidate pool from each retriever before fusing so a chunk ranked #6
    # in vector search and #1 in FTS still makes the final top_k cut.
    candidate_k = max(top_k * 4, 20)
    vector_results = await retrieve_vector_chunks(
        db=db,
        embedder=embedder,
        question=question,
        top_k=candidate_k,
        document_ids=scoped_ids,
        embedding_model=embedding_model,
        query_prefix=query_prefix,
        query_vector=query_vector,
    )
    fts_results = await retrieve_fts_chunks(
        db=db,
        question=question,
        top_k=candidate_k,
        document_ids=scoped_ids,
        fts_config=fts_config,
    )
    return reciprocal_rank_fusion(
        vector_chunks=vector_results,
        fts_chunks=fts_results,
        top_k=top_k,
        k=rrf_k,
    )


async def retrieve_chunks(
    db: AsyncSession,
    embedder: Embeddings,
    question: str,
    top_k: int = 5,
    document_ids: Sequence[uuid.UUID] | None = None,
    search_mode: SearchMode = "hybrid",
    rrf_k: int = 60,
    fts_config: str = FTS_CONFIG_NAME,
    embedding_model: str = "embeddinggemma-2",
    query_prefix: str | None = None,
    query_vector: Sequence[float] | None = None,
) -> list[RetrievedChunk]:
    """Unified retrieval entrypoint supporting hybrid (default), vector-only, and FTS-only."""
    if search_mode == "vector":
        return await retrieve_vector_chunks(
            db=db,
            embedder=embedder,
            question=question,
            top_k=top_k,
            document_ids=document_ids,
            embedding_model=embedding_model,
            query_prefix=query_prefix,
            query_vector=query_vector,
        )
    if search_mode == "fts":
        return await retrieve_fts_chunks(
            db=db,
            question=question,
            top_k=top_k,
            document_ids=document_ids,
            fts_config=fts_config,
        )
    return await retrieve_hybrid_chunks(
        db=db,
        embedder=embedder,
        question=question,
        top_k=top_k,
        document_ids=document_ids,
        rrf_k=rrf_k,
        fts_config=fts_config,
        embedding_model=embedding_model,
        query_prefix=query_prefix,
        query_vector=query_vector,
    )
