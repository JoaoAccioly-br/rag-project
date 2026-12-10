"""Unit tests for Reciprocal Rank Fusion (RRF) math and FTS configuration invariants."""

from __future__ import annotations

import uuid

import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.core.providers import format_document_text, format_query_text
from app.services.retrieval import RetrievedChunk, reciprocal_rank_fusion


def _make_chunk(
    *,
    chunk_id: uuid.UUID | None = None,
    doc_id: uuid.UUID | None = None,
    chunk_index: int = 0,
    score: float = 0.5,
    vector_score: float | None = None,
    fts_score: float | None = None,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id or uuid.uuid4(),
        document_id=doc_id or uuid.uuid4(),
        filename="manual.md",
        chunk_index=chunk_index,
        content=f"Chunk {chunk_index}",
        page=None,
        score=score,
        vector_score=vector_score,
        fts_score=fts_score,
    )


def test_rrf_boosts_chunk_found_by_both_retrievers_above_single_signal_rank_1() -> None:
    shared_id = uuid.uuid4()
    vec_only_id = uuid.uuid4()
    fts_only_id = uuid.uuid4()

    # `shared_id` is rank #2 in BOTH lists -> RRF = 2 / (60 + 2) = 0.032258
    # `vec_only_id` is rank #1 in vector only -> RRF = 1 / (60 + 1) = 0.016393
    vector_chunks = [
        _make_chunk(chunk_id=vec_only_id, chunk_index=0, score=0.92, vector_score=0.92),
        _make_chunk(chunk_id=shared_id, chunk_index=1, score=0.81, vector_score=0.81),
    ]
    fts_chunks = [
        _make_chunk(chunk_id=fts_only_id, chunk_index=2, score=0.75, fts_score=0.75),
        _make_chunk(chunk_id=shared_id, chunk_index=1, score=0.40, fts_score=0.40),
    ]

    fused = reciprocal_rank_fusion(vector_chunks, fts_chunks, top_k=3, k=60)

    assert [c.chunk_id for c in fused] == [shared_id, vec_only_id, fts_only_id]
    assert fused[0].score == pytest.approx(2.0 / 62.0, rel=1e-4)
    assert fused[0].vector_score == 0.81
    assert fused[0].fts_score == 0.40
    assert fused[1].vector_score == 0.92
    assert fused[1].fts_score is None
    assert fused[2].vector_score is None
    assert fused[2].fts_score == 0.75


def test_rrf_tie_breaker_is_deterministic_regardless_of_uuid_order() -> None:
    """Regression test: exact RRF ties must not depend on random UUID string ordering."""
    # Intentionally give the FTS chunk a lexicographically smaller document UUID ("0000...")
    # than the vector chunk ("ffff...") so UUID-based tie-breaking would flip the order.
    vec_chunk = _make_chunk(
        doc_id=uuid.UUID("ffffffff-ffff-4fff-8fff-ffffffffffff"),
        chunk_index=0,
        score=0.90,
        vector_score=0.90,
    )
    fts_chunk = _make_chunk(
        doc_id=uuid.UUID("00000000-0000-4000-8000-000000000001"),
        chunk_index=0,
        score=0.90,
        fts_score=0.90,
    )

    fused = reciprocal_rank_fusion([vec_chunk], [fts_chunk], top_k=2, k=60)
    assert [c.chunk_id for c in fused] == [vec_chunk.chunk_id, fts_chunk.chunk_id]


def test_rrf_respects_top_k_and_handles_one_empty_retriever() -> None:
    chunks = [_make_chunk(chunk_index=i, score=0.9 - i * 0.1, vector_score=0.9 - i * 0.1) for i in range(4)]

    fused = reciprocal_rank_fusion(chunks, [], top_k=2, k=60)

    assert len(fused) == 2
    assert [c.chunk_index for c in fused] == [0, 1]
    assert fused[0].score == pytest.approx(1.0 / 61.0, rel=1e-4)
    assert fused[1].score == pytest.approx(1.0 / 62.0, rel=1e-4)


def test_rrf_returns_empty_when_both_lists_are_empty() -> None:
    assert reciprocal_rank_fusion([], [], top_k=5, k=60) == []


@pytest.mark.parametrize("lang", ["simple", "english", "portuguese", "spanish", "german", "dutch"])
def test_settings_accepts_allowlisted_fts_languages(lang: str) -> None:
    settings = Settings(fts_language=lang.upper())
    assert settings.fts_language == lang


@pytest.mark.parametrize("bad_lang", ["klingon", "english; DROP TABLE documents;--", ""])
def test_settings_rejects_unlisted_fts_languages(bad_lang: str) -> None:
    with pytest.raises(ValidationError, match="Unsupported FTS_LANGUAGE"):
        Settings(fts_language=bad_lang)


def test_model_aware_embedding_prefixes() -> None:
    # EmbeddingGemma 2 (including tagged CPU variant `:270m`)
    assert (
        format_document_text("hello", title="guide.md", embedding_model="embeddinggemma-2:270m")
        == "title: guide.md | text: hello"
    )
    assert (
        format_document_text("hello", title=None, embedding_model="embeddinggemma-2")
        == "title: none | text: hello"
    )
    assert (
        format_query_text("what is E04?", embedding_model="embeddinggemma-2:270m")
        == "task: search result | query: what is E04?"
    )

    # Nomic (Phase 0/1 fallback)
    assert format_document_text("hello", embedding_model="nomic-embed-text") == "search_document: hello"
    assert (
        format_query_text("what is E04?", embedding_model="nomic-embed-text") == "search_query: what is E04?"
    )

    # Symmetric / other models (e.g. bge-m3): no prefix unless explicitly overridden
    assert format_document_text("hello", embedding_model="bge-m3") == "hello"
    assert format_query_text("what is E04?", embedding_model="bge-m3") == "what is E04?"
    assert (
        format_query_text(
            "classify this",
            embedding_model="embeddinggemma-2",
            query_prefix="task: classification | query: ",
        )
        == "task: classification | query: classify this"
    )
