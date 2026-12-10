"""Unit & regression tests for the Redis Semantic Cache (`app/services/cache.py`)."""

from __future__ import annotations

import math
import uuid

import pytest

from app.core.redis import bump_corpus_version
from app.models.schemas import AskResponse, Citation
from app.services.cache import (
    SemanticCache,
    batch_cosine_similarities,
    build_cache_scope_key,
    cosine_similarity,
)
from tests.conftest import InMemoryRedis, unit_axis_vector


def _sample_response(answer: str = "The warranty is 26 months [1].") -> AskResponse:
    return AskResponse(
        answer=answer,
        grounded=True,
        citations=[
            Citation(
                index=1,
                document_id=uuid.uuid4(),
                filename="aurora_x2_manual.md",
                page=None,
                chunk_index=0,
                score=0.032,
                vector_score=0.92,
                fts_score=0.55,
                excerpt="The Aurora X2 comes with a 26-month warranty.",
            )
        ],
    )


def _angled_vector(angle_rad: float, dim: int = 8) -> list[float]:
    """Return a unit vector in the (0, 1) plane at `angle_rad` radians from axis 0."""
    vec = [0.0] * dim
    vec[0] = math.cos(angle_rad)
    vec[1] = math.sin(angle_rad)
    return vec


def test_scope_key_is_order_and_duplicate_insensitive_for_document_ids() -> None:
    doc_a = uuid.uuid4()
    doc_b = uuid.uuid4()

    key_1 = build_cache_scope_key(
        corpus_version=3,
        document_ids=[doc_a, doc_b],
        top_k=5,
        search_mode="hybrid",
        embedding_model="embeddinggemma-2:270m",
        llm_model="gemini-2.5-flash",
    )
    key_2 = build_cache_scope_key(
        corpus_version=3,
        document_ids=[doc_b, doc_a, doc_a],
        top_k=5,
        search_mode="hybrid",
        embedding_model="embeddinggemma-2:270m",
        llm_model="gemini-2.5-flash",
    )
    assert key_1 == key_2


def test_scope_key_isolates_corpus_version_doc_scope_mode_top_k_and_models() -> None:
    doc_a = uuid.uuid4()
    base_kwargs = {
        "corpus_version": 1,
        "document_ids": None,
        "top_k": 5,
        "search_mode": "hybrid",
        "embedding_model": "embeddinggemma-2:270m",
        "llm_model": "gemini-2.5-flash",
    }
    base_key = build_cache_scope_key(**base_kwargs)

    assert base_key != build_cache_scope_key(**{**base_kwargs, "corpus_version": 2})
    assert base_key != build_cache_scope_key(**{**base_kwargs, "document_ids": []})
    assert base_key != build_cache_scope_key(**{**base_kwargs, "document_ids": [doc_a]})
    assert base_key != build_cache_scope_key(**{**base_kwargs, "top_k": 3})
    assert base_key != build_cache_scope_key(**{**base_kwargs, "search_mode": "vector"})
    assert base_key != build_cache_scope_key(**{**base_kwargs, "embedding_model": "nomic-embed-text"})
    assert base_key != build_cache_scope_key(**{**base_kwargs, "llm_model": "gemini-2.5-pro"})
    assert base_key != build_cache_scope_key(**{**base_kwargs, "pipeline": "agent_r2"})


def test_cosine_similarity_and_batch_handle_exact_and_zero_vectors() -> None:
    v0 = unit_axis_vector(0, dim=4)
    v1 = unit_axis_vector(1, dim=4)
    zeros = [0.0, 0.0, 0.0, 0.0]

    assert cosine_similarity(v0, v0) == pytest.approx(1.0)
    assert cosine_similarity(v0, v1) == pytest.approx(0.0)
    assert cosine_similarity(v0, zeros) == 0.0
    assert cosine_similarity(v0, [1.0, 0.0]) == 0.0

    sims = batch_cosine_similarities(v0, [v0, v1, zeros])
    assert sims.tolist() == pytest.approx([1.0, 0.0, 0.0])
    assert batch_cosine_similarities(zeros, [v0]).tolist() == [0.0]


async def test_semantic_cache_hits_above_threshold_and_misses_below_threshold() -> None:
    redis = InMemoryRedis()
    cache = SemanticCache(redis=redis, threshold=0.92, ttl_seconds=600)
    doc_id = uuid.uuid4()
    stored = _sample_response()

    base_vec = _angled_vector(0.0)
    await cache.store(
        question="How long is the warranty?",
        query_embedding=base_vec,
        response=stored,
        document_ids=[doc_id],
        top_k=5,
        search_mode="hybrid",
        embedding_model="embeddinggemma-2:270m",
        llm_model="gemini-2.5-flash",
    )

    # cos(0.3 rad) ~= 0.9553 >= 0.92 -> HIT
    paraphrase_vec = _angled_vector(0.3)
    hit = await cache.lookup(
        query_embedding=paraphrase_vec,
        document_ids=[doc_id],
        top_k=5,
        search_mode="hybrid",
        embedding_model="embeddinggemma-2:270m",
        llm_model="gemini-2.5-flash",
    )
    assert hit is not None
    assert hit.response == stored
    assert hit.similarity == pytest.approx(math.cos(0.3), abs=1e-3)
    assert hit.cached_question == "How long is the warranty?"

    # cos(0.5 rad) ~= 0.8776 < 0.92 -> MISS
    unrelated_vec = _angled_vector(0.5)
    miss = await cache.lookup(
        query_embedding=unrelated_vec,
        document_ids=[doc_id],
        top_k=5,
        search_mode="hybrid",
        embedding_model="embeddinggemma-2:270m",
        llm_model="gemini-2.5-flash",
    )
    assert miss is None


async def test_semantic_cache_picks_highest_similarity_entry() -> None:
    redis = InMemoryRedis()
    cache = SemanticCache(redis=redis, threshold=0.90)

    await cache.store(
        question="Closer to 0.35 rad",
        query_embedding=_angled_vector(0.35),
        response=_sample_response("Answer A [1]."),
        document_ids=None,
        top_k=5,
        search_mode="hybrid",
        embedding_model="embeddinggemma-2:270m",
        llm_model="gemini-2.5-flash",
    )
    await cache.store(
        question="Exact match 0.05 rad",
        query_embedding=_angled_vector(0.05),
        response=_sample_response("Answer B [1]."),
        document_ids=None,
        top_k=5,
        search_mode="hybrid",
        embedding_model="embeddinggemma-2:270m",
        llm_model="gemini-2.5-flash",
    )

    hit = await cache.lookup(
        query_embedding=_angled_vector(0.0),
        document_ids=None,
        top_k=5,
        search_mode="hybrid",
        embedding_model="embeddinggemma-2:270m",
        llm_model="gemini-2.5-flash",
    )
    assert hit is not None
    assert hit.response.answer == "Answer B [1]."


async def test_semantic_cache_invalidates_immediately_on_corpus_version_bump() -> None:
    redis = InMemoryRedis()
    cache = SemanticCache(redis=redis, threshold=0.92)
    vec = _angled_vector(0.0)

    await cache.store(
        question="What is E04?",
        query_embedding=vec,
        response=_sample_response("Remove transport clip [1]."),
        document_ids=None,
        top_k=5,
        search_mode="hybrid",
        embedding_model="embeddinggemma-2:270m",
        llm_model="gemini-2.5-flash",
    )

    assert (
        await cache.lookup(
            query_embedding=vec,
            document_ids=None,
            top_k=5,
            search_mode="hybrid",
            embedding_model="embeddinggemma-2:270m",
            llm_model="gemini-2.5-flash",
        )
        is not None
    )

    # Simulate worker finishing a new READY document or DELETE /documents/{id}
    new_version = await bump_corpus_version(redis)
    assert new_version == 1

    # Next lookup must MISS immediately in O(1)
    assert (
        await cache.lookup(
            query_embedding=vec,
            document_ids=None,
            top_k=5,
            search_mode="hybrid",
            embedding_model="embeddinggemma-2:270m",
            llm_model="gemini-2.5-flash",
        )
        is None
    )


async def test_pinned_corpus_version_prevents_in_flight_stale_cache_poisoning() -> None:
    """Regression test: a slow LLM call started at v0 must never poison v1 after a concurrent delete."""
    redis = InMemoryRedis()
    cache = SemanticCache(redis=redis, threshold=0.92)
    vec = _angled_vector(0.0)

    # Request A starts when corpus_version == 0
    snapshot_version = await cache.current_corpus_version()
    assert snapshot_version == 0

    # While Request A is waiting on Gemini, a document is deleted -> corpus_version becomes 1
    await bump_corpus_version(redis)

    # Request A finishes and stores under its pinned `snapshot_version` (v0)
    await cache.store(
        question="Stale answer question",
        query_embedding=vec,
        response=_sample_response("Stale answer from deleted doc [1]."),
        document_ids=None,
        top_k=5,
        search_mode="hybrid",
        embedding_model="embeddinggemma-2:270m",
        llm_model="gemini-2.5-flash",
        corpus_version=snapshot_version,
    )

    # Request B arrives at v1 -> MUST miss instead of receiving Request A's stale answer!
    hit = await cache.lookup(
        query_embedding=vec,
        document_ids=None,
        top_k=5,
        search_mode="hybrid",
        embedding_model="embeddinggemma-2:270m",
        llm_model="gemini-2.5-flash",
    )
    assert hit is None


async def test_semantic_cache_enforces_max_entries_cap_and_ttl() -> None:
    redis = InMemoryRedis()
    cache = SemanticCache(redis=redis, threshold=0.92, ttl_seconds=1234, max_entries_per_scope=2)

    scope_key = ""
    for i in range(4):
        scope_key = await cache.store(
            question=f"Question {i}",
            query_embedding=unit_axis_vector(i, dim=8),
            response=_sample_response(f"Answer {i} [1]."),
            document_ids=None,
            top_k=5,
            search_mode="hybrid",
            embedding_model="embeddinggemma-2:270m",
            llm_model="gemini-2.5-flash",
        )

    assert len(redis.lists[scope_key]) == 2
    assert redis.ttls[scope_key] == 1234


async def test_semantic_cache_skips_corrupted_json_and_dimension_mismatch() -> None:
    redis = InMemoryRedis()
    cache = SemanticCache(redis=redis, threshold=0.92)
    valid_vec = _angled_vector(0.0, dim=8)

    scope_key = await cache.store(
        question="Valid entry",
        query_embedding=valid_vec,
        response=_sample_response("Valid [1]."),
        document_ids=None,
        top_k=5,
        search_mode="hybrid",
        embedding_model="embeddinggemma-2:270m",
        llm_model="gemini-2.5-flash",
    )
    # Inject a corrupted JSON string and a wrong-dimension vector into the same Redis bucket
    redis.lists[scope_key].insert(0, "{not-valid-json")
    redis.lists[scope_key].insert(
        0,
        (
            '{"question": "wrong dim", "embedding": [1.0, 0.0], '
            '"response": {"answer": "bad", "grounded": false, "citations": []}}'
        ),
    )

    hit = await cache.lookup(
        query_embedding=valid_vec,
        document_ids=None,
        top_k=5,
        search_mode="hybrid",
        embedding_model="embeddinggemma-2:270m",
        llm_model="gemini-2.5-flash",
    )
    assert hit is not None
    assert hit.response.answer == "Valid [1]."
