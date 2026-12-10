"""Unit tests for the ARQ ingestion worker: retries, non-retryable errors, and recovery cron."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, patch

import pytest
from arq import Retry

from app.core.config import Settings
from app.models.db import Document, DocumentStatus
from app.services.ingestion import EmptyDocumentError
from app.workers.arq_worker import ingest_document_job, recover_stuck_documents
from tests.conftest import RecordingFakeEmbeddings


class _FakeWorkerRedis:
    def __init__(self) -> None:
        self.version = 0
        self.enqueued: list[tuple[str, str, str | None]] = []

    async def incr(self, _key: str) -> int:
        self.version += 1
        return self.version

    async def enqueue_job(self, func_name: str, doc_id: str, _job_id: str | None = None) -> None:
        self.enqueued.append((func_name, doc_id, _job_id))


class _FakeSession:
    def __init__(self, docs: dict[uuid.UUID, Document]) -> None:
        self.docs = docs
        self.committed = 0

    async def get(self, _model, pk: uuid.UUID) -> Document | None:
        return self.docs.get(pk)

    async def execute(self, _stmt):
        docs_list = list(self.docs.values())

        class _Result:
            def scalars(self):
                class _Scalars:
                    def all(self):
                        return docs_list

                return _Scalars()

        return _Result()

    def add(self, obj: Document) -> None:
        self.docs[obj.id] = obj

    async def commit(self) -> None:
        self.committed += 1

    async def refresh(self, _obj: Document) -> None:
        return None


def _make_doc(*, status: DocumentStatus = DocumentStatus.PENDING, age_seconds: int = 0) -> Document:
    now = datetime.now(UTC) - timedelta(seconds=age_seconds)
    return Document(
        id=uuid.uuid4(),
        filename="sample.pdf",
        file_hash="a" * 64,
        file_path="/tmp/sample.pdf",
        status=status,
        error_message=None,
        created_at=now,
        updated_at=now,
    )


def _worker_ctx(
    session: _FakeSession,
    redis: _FakeWorkerRedis,
    *,
    job_try: int = 1,
    max_tries: int = 3,
) -> dict:
    @asynccontextmanager
    async def _session_factory():
        yield session

    return {
        "settings": Settings(worker_max_tries=max_tries, stuck_pending_seconds=120),
        "session_factory": _session_factory,
        "embeddings": RecordingFakeEmbeddings(),
        "redis": redis,
        "job_try": job_try,
    }


async def test_ingest_job_marks_ready_and_bumps_corpus_version() -> None:
    doc = _make_doc(status=DocumentStatus.PENDING)
    session = _FakeSession({doc.id: doc})
    redis = _FakeWorkerRedis()
    ctx = _worker_ctx(session, redis)

    with patch(
        "app.workers.arq_worker.process_document",
        new=AsyncMock(return_value=(doc, 7)),
    ):
        result = await ingest_document_job(ctx, str(doc.id))

    assert result["status"] == "ready"
    assert result["chunk_count"] == 7
    assert result["corpus_version"] == 1
    assert redis.version == 1


async def test_ingest_job_skips_deleted_and_already_ready_documents() -> None:
    ready_doc = _make_doc(status=DocumentStatus.READY)
    session = _FakeSession({ready_doc.id: ready_doc})
    redis = _FakeWorkerRedis()
    ctx = _worker_ctx(session, redis)

    deleted_result = await ingest_document_job(ctx, str(uuid.uuid4()))
    ready_result = await ingest_document_job(ctx, str(ready_doc.id))

    assert deleted_result["status"] == "deleted"
    assert ready_result["status"] == "already_ready"
    assert redis.version == 0


async def test_ingest_job_fails_fast_without_retry_on_non_retryable_error() -> None:
    doc = _make_doc(status=DocumentStatus.PENDING)
    session = _FakeSession({doc.id: doc})
    redis = _FakeWorkerRedis()
    ctx = _worker_ctx(session, redis, job_try=1, max_tries=3)

    with patch(
        "app.workers.arq_worker.process_document",
        new=AsyncMock(side_effect=EmptyDocumentError("Scanned PDF with no text")),
    ):
        result = await ingest_document_job(ctx, str(doc.id))

    assert result["status"] == "failed"
    assert doc.status == DocumentStatus.FAILED
    assert "Scanned PDF" in (doc.error_message or "")
    assert redis.version == 0


async def test_ingest_job_retries_on_transient_error_then_fails_on_final_attempt() -> None:
    doc = _make_doc(status=DocumentStatus.PENDING)
    session = _FakeSession({doc.id: doc})
    redis = _FakeWorkerRedis()

    # Attempt 1 of 3 -> raises Retry(defer=5) and resets document to PENDING with attempt note.
    ctx_try_1 = _worker_ctx(session, redis, job_try=1, max_tries=3)
    with (
        patch(
            "app.workers.arq_worker.process_document",
            new=AsyncMock(side_effect=ConnectionError("Ollama down")),
        ),
        pytest.raises(Retry) as exc_info,
    ):
        await ingest_document_job(ctx_try_1, str(doc.id))

    assert exc_info.value.defer_score == 5000  # 5s in milliseconds
    assert doc.status == DocumentStatus.PENDING
    assert "Attempt 1/3" in (doc.error_message or "")

    # Attempt 3 of 3 (final try) -> permanently marks FAILED without raising Retry.
    ctx_try_3 = _worker_ctx(session, redis, job_try=3, max_tries=3)
    with patch(
        "app.workers.arq_worker.process_document", new=AsyncMock(side_effect=ConnectionError("Ollama down"))
    ):
        result = await ingest_document_job(ctx_try_3, str(doc.id))

    assert result["status"] == "failed"
    assert doc.status == DocumentStatus.FAILED
    assert "Failed after 3 attempts" in (doc.error_message or "")


async def test_recover_stuck_documents_re_enqueues_orphaned_rows() -> None:
    stuck_pending = _make_doc(status=DocumentStatus.PENDING, age_seconds=300)
    stuck_processing = _make_doc(status=DocumentStatus.PROCESSING, age_seconds=900)
    session = _FakeSession({stuck_pending.id: stuck_pending, stuck_processing.id: stuck_processing})
    redis = _FakeWorkerRedis()
    ctx = _worker_ctx(session, redis)

    recovered = await recover_stuck_documents(ctx)

    assert recovered == 2
    assert stuck_pending.status == DocumentStatus.PENDING
    assert stuck_processing.status == DocumentStatus.PENDING
    enqueued_doc_ids = {item[1] for item in redis.enqueued}
    assert enqueued_doc_ids == {str(stuck_pending.id), str(stuck_processing.id)}
