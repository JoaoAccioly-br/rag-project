"""ARQ asynchronous ingestion worker, retry policy, and stuck-document recovery cron.

Run locally in a second terminal alongside FastAPI:
    uv run arq app.workers.arq_worker.WorkerSettings

System Design concepts demonstrated here:
  1. Separate worker process: heavy PDF extraction + CPU Ollama embeddings run completely
     outside the HTTP request cycle, so `POST /documents` returns `202 Accepted` in ~50 ms.
  2. Retryable vs. Non-Retryable errors:
     - Transient errors (Ollama timeout, connection drop) trigger `arq.Retry(defer=...)`
       with increasing backoff up to `worker_max_tries`.
     - Permanent errors (`EmptyDocumentError` on scanned PDF, missing file) immediately
       mark the document `FAILED` without wasting retries.
  3. Crash / Dual-Write Recovery (`recover_stuck_documents` cron):
     - Runs every minute to sweep documents left in `PENDING` (e.g. API crashed between DB
       commit and Redis enqueue) or stale `PROCESSING` (e.g. worker OOM-killed mid-PDF)
       and safely re-enqueues them.
  4. Cache Invalidation Seam:
     - Every transition to `READY` increments `rag:corpus_version` in Redis so Phase 4's
       semantic cache invalidates stale answers automatically.
"""

from __future__ import annotations

import logging
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

from arq import Retry, cron
from sqlalchemy import and_, or_, select

from app.core.config import Settings, get_settings
from app.core.database import create_engine, create_session_factory
from app.core.providers import create_embeddings
from app.core.redis import INGEST_JOB_NAME, build_arq_redis_settings, bump_corpus_version
from app.models.db import Document, DocumentStatus
from app.services.ingestion import (
    EmptyDocumentError,
    UnsupportedFileTypeError,
    mark_document_failed,
    process_document,
)

logger = logging.getLogger(__name__)

# Errors that retrying will NEVER fix (e.g. a blank/scanned PDF or unsupported format).
NON_RETRYABLE_ERRORS = (EmptyDocumentError, UnsupportedFileTypeError, FileNotFoundError)


async def startup(ctx: dict[str, Any]) -> None:
    """Initialize worker-scoped DB engine, session factory, and embeddings client.

    Note: ARQ automatically populates `ctx["redis"]` with its own `ArqRedis` client, so we
    reuse `ctx["redis"]` directly instead of overwriting it.
    """
    settings = get_settings()
    engine = create_engine(settings.database_url)
    ctx["settings"] = settings
    ctx["engine"] = engine
    ctx["session_factory"] = create_session_factory(engine)
    ctx["embeddings"] = create_embeddings(settings)
    logger.info(
        "ARQ worker started (embedding_model=%s, max_tries=%d)",
        settings.embedding_model,
        settings.worker_max_tries,
    )


async def shutdown(ctx: dict[str, Any]) -> None:
    """Release SQLAlchemy connection pool cleanly when the worker exits."""
    engine = ctx.get("engine")
    if engine is not None:
        await engine.dispose()
    logger.info("ARQ worker shut down cleanly.")


async def ingest_document_job(ctx: dict[str, Any], document_id: str) -> dict[str, Any]:
    """Background ARQ job that indexes a single document by UUID."""
    settings: Settings = ctx["settings"]
    session_factory = ctx["session_factory"]
    embedder = ctx["embeddings"]
    redis = ctx["redis"]

    doc_uuid = uuid.UUID(document_id)
    job_try = int(ctx.get("job_try", 1))
    max_tries = settings.worker_max_tries

    async with session_factory() as session:
        document = await session.get(Document, doc_uuid)
        if document is None:
            logger.info("Skipping ingestion: document %s no longer exists.", document_id)
            return {"status": "deleted", "document_id": document_id}

        if document.status == DocumentStatus.READY:
            logger.info("Skipping ingestion: document %s is already READY.", document_id)
            return {"status": "already_ready", "document_id": document_id}

        try:
            result = await process_document(
                db=session,
                document=document,
                embedder=embedder,
                settings=settings,
                mark_failed_on_error=False,
            )
            if result is None:
                return {"status": "deleted", "document_id": document_id}

            _, chunk_count = result
            corpus_version: int | None = None
            try:
                corpus_version = await bump_corpus_version(redis)
            except Exception as exc:
                logger.warning("Document %s is READY, but corpus_version bump failed: %s", document_id, exc)

            logger.info(
                "Document %s indexed (%d chunks, corpus_version=%s).",
                document_id,
                chunk_count,
                corpus_version,
            )
            return {
                "status": "ready",
                "document_id": document_id,
                "chunk_count": chunk_count,
                "corpus_version": corpus_version,
            }

        except NON_RETRYABLE_ERRORS as exc:
            logger.warning("Non-retryable ingestion failure for %s: %s", document_id, exc)
            existing = await session.get(Document, doc_uuid)
            if existing is not None:
                await mark_document_failed(session, existing, str(exc))
            return {"status": "failed", "document_id": document_id, "error": str(exc)}

        except Exception as exc:
            existing = await session.get(Document, doc_uuid)
            if job_try < max_tries:
                backoff_seconds = job_try * 5
                logger.warning(
                    "Transient ingestion error for %s (attempt %d/%d): %s — retrying in %ds.",
                    document_id,
                    job_try,
                    max_tries,
                    exc,
                    backoff_seconds,
                )
                if existing is not None:
                    existing.status = DocumentStatus.PENDING
                    existing.error_message = (
                        f"Attempt {job_try}/{max_tries} failed ({exc}); retrying in {backoff_seconds}s."
                    )
                    await session.commit()
                raise Retry(defer=backoff_seconds) from exc

            logger.error(
                "Ingestion permanently failed for %s after %d attempts: %s", document_id, job_try, exc
            )
            if existing is not None:
                await mark_document_failed(session, existing, f"Failed after {job_try} attempts: {exc}")
            return {"status": "failed", "document_id": document_id, "error": str(exc)}


async def recover_stuck_documents(ctx: dict[str, Any]) -> int:
    """Periodic sweeper that re-enqueues documents orphaned in `PENDING` or stale `PROCESSING`.

    Handles silent failure modes such as:
      - API process killed after committing `PENDING` to Postgres but before calling Redis.
      - Worker OOM-killed mid-PDF while a document was marked `PROCESSING`.
    """
    settings: Settings = ctx["settings"]
    session_factory = ctx["session_factory"]
    redis = ctx["redis"]

    now = datetime.now(UTC)
    pending_cutoff = now - timedelta(seconds=settings.stuck_pending_seconds)
    processing_cutoff = now - timedelta(seconds=settings.stuck_processing_seconds)

    async with session_factory() as session:
        stmt = select(Document).where(
            or_(
                and_(Document.status == DocumentStatus.PENDING, Document.updated_at < pending_cutoff),
                and_(Document.status == DocumentStatus.PROCESSING, Document.updated_at < processing_cutoff),
            )
        )
        stuck_docs = list((await session.execute(stmt)).scalars().all())
        if not stuck_docs:
            return 0

        recovered = 0
        timestamp_token = int(now.timestamp())
        for doc in stuck_docs:
            previous_status = doc.status
            doc.status = DocumentStatus.PENDING
            doc.updated_at = now
            await session.commit()

            await redis.enqueue_job(
                INGEST_JOB_NAME,
                str(doc.id),
                _job_id=f"recover:{doc.id}:{timestamp_token}",
            )
            recovered += 1
            logger.warning(
                "Recovered stuck document %s (was %s) and re-enqueued ingestion.",
                doc.id,
                previous_status,
            )

        return recovered


_settings = get_settings()


class WorkerSettings:
    """ARQ worker entrypoint (`uv run arq app.workers.arq_worker.WorkerSettings`)."""

    functions = [ingest_document_job]
    cron_jobs = [cron(recover_stuck_documents, second=0)]
    on_startup = startup
    on_shutdown = shutdown
    redis_settings = build_arq_redis_settings(_settings.redis_url)
    max_tries = _settings.worker_max_tries
    job_timeout = _settings.worker_job_timeout_seconds
