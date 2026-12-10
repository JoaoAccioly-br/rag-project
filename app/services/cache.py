"""Redis Semantic Cache with O(1) `corpus_version` invalidation.

Why a Semantic Cache instead of an exact-string cache?
  In a RAG system, two users rarely type the exact same characters:
    - "How long is the warranty on the Aurora X2?"
    - "What is the Aurora X2 warranty duration?"
  An exact-key cache misses on the second query and pays another full PostgreSQL retrieval +
  Gemini LLM round-trip (~1.5–3 s and API tokens). A semantic cache compares the query's
  embedding vector against cached query vectors in the same scope using cosine similarity:
  if similarity >= `SEMANTIC_CACHE_THRESHOLD` (default 0.92), it returns the cached grounded
  `AskResponse` directly in milliseconds!

Why `corpus_version` in the Redis key?
  Whenever a document becomes `READY` (in `arq_worker.py`) or is `DELETE`d (in `documents.py`),
  we atomically run `INCR rag:corpus_version`. Because every cache bucket key embeds that
  version (`rag:semcache:v{corpus_version}:...`):
    1. Invalidation is O(1) — zero slow `KEYS *` / `SCAN` loops over Redis.
    2. Old version buckets expire naturally via their Redis TTL.
    3. Capturing `corpus_version` BEFORE retrieval and pinning `store(...)` to that same
       snapshot version prevents an in-flight LLM call from poisoning a newer corpus version!

Why plain Redis Lists + NumPy instead of Redis Stack (RediSearch)?
  Our Docker stack uses lightweight `redis:7-alpine`. Scoping by `(corpus_version, search_mode,
  top_k, model_fingerprint, document_ids)` keeps each bucket small (capped at
  `max_entries_per_scope` via `LTRIM`), so vectorized NumPy dot products evaluate 200 cached
  768-dim embeddings in < 0.2 ms with zero extra infrastructure.
"""

from __future__ import annotations

import hashlib
import json
import logging
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import numpy as np
from fastapi import Depends, Request
from redis.asyncio import Redis

from app.core.config import Settings
from app.core.redis import get_corpus_version, get_redis
from app.models.schemas import AskResponse, SearchMode

logger = logging.getLogger(__name__)

SEMANTIC_CACHE_PREFIX = "rag:semcache"


@dataclass(frozen=True, slots=True)
class CacheLookupResult:
    """Returned when a semantically equivalent query hits the Redis cache."""

    response: AskResponse
    similarity: float
    cached_question: str
    corpus_version: int


def normalize_document_scope_tag(document_ids: Sequence[uuid.UUID] | None) -> str:
    """Produce a deterministic, order- and duplicate-independent scope tag for `document_ids`."""
    if document_ids is None:
        return "all"
    if not document_ids:
        return "empty"
    canonical = ",".join(sorted({str(doc_id) for doc_id in document_ids}))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def build_model_fingerprint(embedding_model: str, llm_model: str) -> str:
    """Short deterministic hash so switching embedding or LLM models namespaces cleanly."""
    raw = f"{embedding_model.strip().lower()}|{llm_model.strip().lower()}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]


def build_cache_scope_key(
    *,
    corpus_version: int,
    document_ids: Sequence[uuid.UUID] | None,
    top_k: int,
    search_mode: SearchMode,
    embedding_model: str,
    llm_model: str,
    pipeline: str = "rag",
) -> str:
    """Build the Redis key scoping a semantic cache bucket.

    Two queries can only share a cached answer when they query the exact same corpus snapshot
    (`corpus_version`), pipeline (`rag` vs `agent`), document filter (`document_ids`),
    retrieval mode (`search_mode`), context budget (`top_k`), and AI models.
    """
    docs_tag = normalize_document_scope_tag(document_ids)
    model_tag = build_model_fingerprint(embedding_model, llm_model)
    pipeline_segment = "" if pipeline == "rag" else f":p{pipeline}"
    return (
        f"{SEMANTIC_CACHE_PREFIX}:v{corpus_version}{pipeline_segment}:"
        f"{search_mode}:k{top_k}:m{model_tag}:d{docs_tag}"
    )


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity in [-1.0, 1.0], returning 0.0 if either vector has zero norm."""
    if len(vec_a) != len(vec_b) or not vec_a:
        return 0.0
    a = np.asarray(vec_a, dtype=np.float64)
    b = np.asarray(vec_b, dtype=np.float64)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    sim = float(np.dot(a, b) / denom)
    return max(-1.0, min(1.0, sim))


def batch_cosine_similarities(
    query_embedding: Sequence[float],
    candidate_embeddings: Sequence[Sequence[float]],
) -> np.ndarray:
    """Vectorized cosine similarity between one query vector and N candidate vectors."""
    if not candidate_embeddings or not query_embedding:
        return np.empty(0, dtype=np.float64)

    query = np.asarray(query_embedding, dtype=np.float64)
    query_norm = float(np.linalg.norm(query))
    if query_norm == 0.0:
        return np.zeros(len(candidate_embeddings), dtype=np.float64)

    matrix = np.asarray(candidate_embeddings, dtype=np.float64)
    cand_norms = np.linalg.norm(matrix, axis=1)
    dots = matrix @ query

    sims = np.zeros(len(candidate_embeddings), dtype=np.float64)
    valid = cand_norms > 0.0
    sims[valid] = dots[valid] / (cand_norms[valid] * query_norm)
    return np.clip(sims, -1.0, 1.0)


class SemanticCache:
    """Scoped Redis semantic answer cache with atomic TTL management and version invalidation."""

    def __init__(
        self,
        redis: Redis,
        *,
        threshold: float = 0.92,
        ttl_seconds: int = 3600,
        max_entries_per_scope: int = 200,
    ) -> None:
        self._redis = redis
        self._threshold = threshold
        self._ttl_seconds = ttl_seconds
        self._max_entries_per_scope = max_entries_per_scope

    @property
    def threshold(self) -> float:
        return self._threshold

    async def current_corpus_version(self) -> int:
        """Read the active `rag:corpus_version` counter from Redis."""
        return await get_corpus_version(self._redis)

    async def lookup(
        self,
        *,
        query_embedding: Sequence[float],
        document_ids: Sequence[uuid.UUID] | None,
        top_k: int,
        search_mode: SearchMode,
        embedding_model: str,
        llm_model: str,
        corpus_version: int | None = None,
        pipeline: str = "rag",
    ) -> CacheLookupResult | None:
        """Find the closest cached answer in the matching scope above `self._threshold`."""
        resolved_version = (
            corpus_version if corpus_version is not None else await self.current_corpus_version()
        )
        scope_key = build_cache_scope_key(
            corpus_version=resolved_version,
            document_ids=document_ids,
            top_k=top_k,
            search_mode=search_mode,
            embedding_model=embedding_model,
            llm_model=llm_model,
            pipeline=pipeline,
        )

        raw_entries = await self._redis.lrange(scope_key, 0, -1)
        if not raw_entries:
            return None

        expected_dim = len(query_embedding)
        parsed_entries: list[dict[str, Any]] = []
        candidate_vectors: list[list[float]] = []

        for raw in raw_entries:
            try:
                entry = json.loads(raw)
                emb = entry.get("embedding")
                if not isinstance(emb, list) or len(emb) != expected_dim:
                    continue
                if "response" not in entry:
                    continue
                parsed_entries.append(entry)
                candidate_vectors.append(emb)
            except (TypeError, ValueError, json.JSONDecodeError) as exc:
                logger.warning("Skipping malformed semantic cache entry in %s: %s", scope_key, exc)

        if not parsed_entries:
            return None

        similarities = batch_cosine_similarities(query_embedding, candidate_vectors)
        best_idx = int(np.argmax(similarities))
        best_sim = float(similarities[best_idx])

        if best_sim < self._threshold:
            return None

        best_entry = parsed_entries[best_idx]
        try:
            cached_response = AskResponse.model_validate(best_entry["response"])
        except Exception as exc:
            logger.warning("Skipping incompatible cached response in %s: %s", scope_key, exc)
            return None

        return CacheLookupResult(
            response=cached_response,
            similarity=round(best_sim, 4),
            cached_question=str(best_entry.get("question", "")),
            corpus_version=resolved_version,
        )

    async def store(
        self,
        *,
        question: str,
        query_embedding: Sequence[float],
        response: AskResponse,
        document_ids: Sequence[uuid.UUID] | None,
        top_k: int,
        search_mode: SearchMode,
        embedding_model: str,
        llm_model: str,
        corpus_version: int | None = None,
        pipeline: str = "rag",
    ) -> str:
        """Persist a query embedding + `AskResponse` into the scoped Redis list atomically.

        Always pass the `corpus_version` captured BEFORE retrieval so an in-flight request
        cannot accidentally store stale answers under a newer corpus version.
        """
        resolved_version = (
            corpus_version if corpus_version is not None else await self.current_corpus_version()
        )
        scope_key = build_cache_scope_key(
            corpus_version=resolved_version,
            document_ids=document_ids,
            top_k=top_k,
            search_mode=search_mode,
            embedding_model=embedding_model,
            llm_model=llm_model,
            pipeline=pipeline,
        )

        payload = json.dumps(
            {
                "question": question,
                "embedding": [round(float(x), 6) for x in query_embedding],
                "response": response.model_dump(mode="json"),
                "created_at": datetime.now(UTC).isoformat(),
            },
            ensure_ascii=False,
        )

        # Atomic MULTI/EXEC: prepend newest entry, cap bucket length, and refresh bucket TTL.
        async with self._redis.pipeline(transaction=True) as pipe:
            pipe.lpush(scope_key, payload)
            pipe.ltrim(scope_key, 0, self._max_entries_per_scope - 1)
            pipe.expire(scope_key, self._ttl_seconds)
            await pipe.execute()

        return scope_key


def get_semantic_cache(
    request: Request,
    redis: Redis = Depends(get_redis),  # noqa: B008
) -> SemanticCache:
    """FastAPI dependency constructing a request-bound `SemanticCache` using app settings."""
    settings: Settings = request.app.state.settings
    return SemanticCache(
        redis=redis,
        threshold=settings.semantic_cache_threshold,
        ttl_seconds=settings.semantic_cache_ttl_seconds,
        max_entries_per_scope=settings.semantic_cache_max_entries_per_scope,
    )
