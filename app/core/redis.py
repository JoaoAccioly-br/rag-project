"""Async Redis client, `corpus_version` invalidation helpers, and ARQ job queue wrapper.

System Design notes:
  1. `corpus_version` (`rag:corpus_version`): a monotonic integer counter incremented
     whenever the knowledge base changes (document becomes `READY` or is `DELETE`d).
     Phase 4 embeds this version in semantic cache keys so stale answers invalidate in O(1)
     without expensive `KEYS *` scans.
  2. Lazy `ArqJobQueue`: rather than connecting eagerly during FastAPI startup (which would
     crash the API if Redis is temporarily restarting), the ARQ pool connects lazily on the
     first enqueue and closes cleanly during `lifespan` shutdown.
"""

from __future__ import annotations

import uuid

from arq import create_pool
from arq.connections import ArqRedis, RedisSettings
from fastapi import Request
from redis.asyncio import Redis

CORPUS_VERSION_KEY = "rag:corpus_version"
INGEST_JOB_NAME = "ingest_document_job"


def create_redis_client(redis_url: str) -> Redis:
    """Create an async Redis client with UTF-8 string decoding enabled."""
    return Redis.from_url(
        redis_url,
        decode_responses=True,
        socket_connect_timeout=2,
        socket_timeout=2,
    )


def get_redis(request: Request) -> Redis:
    """FastAPI dependency returning the shared async Redis client from app state."""
    redis: Redis = request.app.state.redis
    return redis


async def get_corpus_version(redis: Redis) -> int:
    """Read the current corpus version counter (0 if never incremented yet)."""
    raw = await redis.get(CORPUS_VERSION_KEY)
    return int(raw) if raw is not None else 0


async def bump_corpus_version(redis: Redis) -> int:
    """Atomically increment `rag:corpus_version` so downstream caches invalidate stale entries."""
    return int(await redis.incr(CORPUS_VERSION_KEY))


def build_arq_redis_settings(redis_url: str) -> RedisSettings:
    """Parse a Redis DSN (`redis://host:port/db`) into ARQ's `RedisSettings`."""
    return RedisSettings.from_dsn(redis_url)


class ArqJobQueue:
    """Thin, testable wrapper around an ARQ Redis pool with lazy connection & idempotent job IDs."""

    def __init__(self, redis_url: str) -> None:
        self._redis_url = redis_url
        self._pool: ArqRedis | None = None

    async def _get_pool(self) -> ArqRedis:
        if self._pool is None:
            self._pool = await create_pool(build_arq_redis_settings(self._redis_url))
        return self._pool

    async def enqueue_ingestion(
        self,
        document_id: uuid.UUID,
        *,
        job_id: str | None = None,
    ) -> str:
        """Enqueue a document ingestion job onto Redis/ARQ.

        Passing a deterministic `_job_id` gives job-level deduplication inside Redis:
        enqueuing the same job ID twice while queued won't spawn duplicate worker tasks.
        """
        pool = await self._get_pool()
        resolved_job_id = job_id or f"ingest:{document_id}"
        job = await pool.enqueue_job(
            INGEST_JOB_NAME,
            str(document_id),
            _job_id=resolved_job_id,
        )
        return job.job_id if job is not None else resolved_job_id

    async def aclose(self) -> None:
        """Close the underlying ARQ connection pool if one was opened."""
        if self._pool is not None:
            await self._pool.aclose()
            self._pool = None


def get_job_queue(request: Request) -> ArqJobQueue:
    """FastAPI dependency returning the shared ARQ job queue wrapper."""
    queue: ArqJobQueue = request.app.state.job_queue
    return queue
