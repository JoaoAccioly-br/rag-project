"""FastAPI route unit tests (offline, no Docker or external API calls required)."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from unittest.mock import AsyncMock, patch

import pytest
from httpx import ASGITransport, AsyncClient

from app.core.config import Settings
from app.core.database import get_db
from app.core.providers import get_embeddings, get_llm
from app.core.redis import get_job_queue, get_redis
from app.main import create_app
from app.models.db import Document, DocumentStatus
from app.services.agent_graph import RelevanceGrade
from app.services.ingestion import DocumentNotFoundError, DuplicateDocumentError
from app.services.rag_chain import FALLBACK_ANSWER, GroundedAnswer
from app.services.retrieval import RetrievedChunk
from tests.conftest import InMemoryRedis, RecordingFakeChatModel, RecordingFakeEmbeddings


class _FakeAsyncSession:
    def __init__(self, *, fail_execute: bool = False) -> None:
        self.fail_execute = fail_execute

    async def execute(self, _stmt):  # noqa: ANN001, ANN201
        if self.fail_execute:
            raise ConnectionError("Postgres unreachable")
        return AsyncMock()


class _FakeRedis(InMemoryRedis):
    """Alias for `InMemoryRedis` preserving existing test_api signatures."""


class _FakeJobQueue:
    def __init__(self, *, fail_enqueue: bool = False) -> None:
        self.fail_enqueue = fail_enqueue
        self.enqueued: list[uuid.UUID] = []

    async def enqueue_ingestion(self, document_id: uuid.UUID, *, job_id: str | None = None) -> str:
        if self.fail_enqueue:
            raise ConnectionError("Redis queue unavailable")
        self.enqueued.append(document_id)
        return job_id or f"ingest:{document_id}"


def _sample_document(*, status: DocumentStatus = DocumentStatus.PENDING) -> Document:
    now = datetime.now(UTC)
    return Document(
        id=uuid.uuid4(),
        filename="manual.md",
        file_hash="b" * 64,
        file_path="/tmp/manual.md",
        status=status,
        error_message=None,
        created_at=now,
        updated_at=now,
    )


def _build_test_app(
    *,
    tmp_path,
    db_session: _FakeAsyncSession | None = None,
    redis_client: _FakeRedis | None = None,
    job_queue: _FakeJobQueue | None = None,
    embedder: RecordingFakeEmbeddings | None = None,
    llm: RecordingFakeChatModel | None = None,
    max_upload_mb: int = 1,
):
    settings = Settings(
        google_api_key="test-key",
        storage_dir=tmp_path / "storage",
        max_upload_mb=max_upload_mb,
    )
    app = create_app(settings=settings)
    app.state.settings = settings

    fake_db = db_session or _FakeAsyncSession()
    fake_redis = redis_client or _FakeRedis()
    fake_queue = job_queue or _FakeJobQueue()
    fake_embedder = embedder or RecordingFakeEmbeddings()
    fake_llm = llm or RecordingFakeChatModel(received_messages=[])

    async def _override_db():
        yield fake_db

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_redis] = lambda: fake_redis
    app.dependency_overrides[get_job_queue] = lambda: fake_queue
    app.dependency_overrides[get_embeddings] = lambda: fake_embedder
    app.dependency_overrides[get_llm] = lambda: fake_llm
    return app


async def test_health_returns_200_when_dependencies_are_healthy(tmp_path) -> None:
    app = _build_test_app(tmp_path=tmp_path)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/health")

    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "postgres": "ok", "redis": "ok", "details": {}}


async def test_health_returns_503_when_redis_is_down(tmp_path) -> None:
    app = _build_test_app(tmp_path=tmp_path, redis_client=_FakeRedis(fail_ping=True))
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/health")

    assert resp.status_code == 503
    body = resp.json()
    assert body["status"] == "degraded"
    assert body["postgres"] == "ok"
    assert body["redis"] == "error"
    assert "Redis unreachable" in body["details"]["redis"]


async def test_health_returns_503_when_postgres_is_down(tmp_path) -> None:
    app = _build_test_app(tmp_path=tmp_path, db_session=_FakeAsyncSession(fail_execute=True))
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/health")

    assert resp.status_code == 503
    body = resp.json()
    assert body["status"] == "degraded"
    assert body["postgres"] == "error"
    assert body["redis"] == "ok"


async def test_upload_rejects_unsupported_extension_with_415(tmp_path) -> None:
    app = _build_test_app(tmp_path=tmp_path)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/documents",
            files={"file": ("notes.txt", b"plain text", "text/plain")},
        )

    assert resp.status_code == 415
    assert "Unsupported file type" in resp.json()["detail"]


async def test_upload_rejects_oversized_file_with_413(tmp_path) -> None:
    app = _build_test_app(tmp_path=tmp_path, max_upload_mb=1)
    oversized_bytes = b"a" * (1024 * 1024 + 10)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/documents",
            files={"file": ("huge.md", oversized_bytes, "text/markdown")},
        )

    assert resp.status_code == 413


async def test_upload_rejects_empty_file_with_422(tmp_path) -> None:
    app = _build_test_app(tmp_path=tmp_path)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/documents",
            files={"file": ("empty.md", b"", "text/markdown")},
        )

    assert resp.status_code == 422


async def test_upload_returns_202_and_enqueues_background_job(tmp_path) -> None:
    doc = _sample_document(status=DocumentStatus.PENDING)
    queue = _FakeJobQueue()
    app = _build_test_app(tmp_path=tmp_path, job_queue=queue)

    with patch("app.api.routes.documents.create_document_record", new=AsyncMock(return_value=doc)):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post(
                "/documents",
                files={"file": ("manual.md", b"# Hello", "text/markdown")},
            )

    assert resp.status_code == 202
    body = resp.json()
    assert body["id"] == str(doc.id)
    assert body["status"] == "PENDING"
    assert body["file_hash"] == doc.file_hash
    assert queue.enqueued == [doc.id]


async def test_upload_returns_409_conflict_with_existing_doc_info_on_duplicate(tmp_path) -> None:
    existing = _sample_document(status=DocumentStatus.READY)
    queue = _FakeJobQueue()
    app = _build_test_app(tmp_path=tmp_path, job_queue=queue)

    with patch(
        "app.api.routes.documents.create_document_record",
        new=AsyncMock(side_effect=DuplicateDocumentError(existing)),
    ):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post(
                "/documents",
                files={"file": ("manual.md", b"# Hello", "text/markdown")},
            )

    assert resp.status_code == 409
    detail = resp.json()["detail"]
    assert detail["document_id"] == str(existing.id)
    assert detail["status"] == "READY"
    assert queue.enqueued == []


async def test_upload_returns_503_and_marks_failed_when_queue_enqueue_fails(tmp_path) -> None:
    doc = _sample_document(status=DocumentStatus.PENDING)
    queue = _FakeJobQueue(fail_enqueue=True)
    app = _build_test_app(tmp_path=tmp_path, job_queue=queue)
    mock_mark_failed = AsyncMock(return_value=doc)

    with (
        patch("app.api.routes.documents.create_document_record", new=AsyncMock(return_value=doc)),
        patch("app.api.routes.documents.mark_document_failed", new=mock_mark_failed),
    ):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post(
                "/documents",
                files={"file": ("manual.md", b"# Hello", "text/markdown")},
            )

    assert resp.status_code == 503
    assert "background queue is unavailable" in resp.json()["detail"]
    mock_mark_failed.assert_awaited_once()


async def test_get_document_status_returns_200_and_404(tmp_path) -> None:
    doc = _sample_document(status=DocumentStatus.PROCESSING)
    app = _build_test_app(tmp_path=tmp_path)

    with patch(
        "app.api.routes.documents.get_document_with_chunk_count",
        new=AsyncMock(return_value=(doc, 5)),
    ):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get(f"/documents/{doc.id}/status")

    assert resp.status_code == 200
    assert resp.json()["status"] == "PROCESSING"
    assert resp.json()["chunk_count"] == 5

    missing_id = uuid.uuid4()
    with patch(
        "app.api.routes.documents.get_document_with_chunk_count",
        new=AsyncMock(side_effect=DocumentNotFoundError(missing_id)),
    ):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get(f"/documents/{missing_id}/status")

    assert resp.status_code == 404


async def test_delete_document_returns_204_and_bumps_corpus_version(tmp_path) -> None:
    doc_id = uuid.uuid4()
    fake_redis = _FakeRedis()
    app = _build_test_app(tmp_path=tmp_path, redis_client=fake_redis)

    with patch(
        "app.api.routes.documents.delete_document_and_file",
        new=AsyncMock(return_value=tmp_path / "manual.md"),
    ):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.delete(f"/documents/{doc_id}")

    assert resp.status_code == 204
    assert fake_redis.version == 1


async def test_delete_document_returns_404_when_missing(tmp_path) -> None:
    missing_id = uuid.uuid4()
    app = _build_test_app(tmp_path=tmp_path)

    with patch(
        "app.api.routes.documents.delete_document_and_file",
        new=AsyncMock(side_effect=DocumentNotFoundError(missing_id)),
    ):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.delete(f"/documents/{missing_id}")

    assert resp.status_code == 404


@pytest.mark.parametrize(
    "payload",
    [
        {"question": "   "},
        {"question": "Valid?", "top_k": 0},
        {"question": "Valid?", "top_k": 21},
        {"question": "Valid?", "search_mode": "bm999"},
        {"question": "Valid?", "document_ids": ["not-a-uuid"]},
    ],
)
async def test_ask_rejects_invalid_payloads_with_422(tmp_path, payload: dict) -> None:
    app = _build_test_app(tmp_path=tmp_path)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post("/ask", json=payload)

    assert resp.status_code == 422


async def test_ask_returns_grounded_answer_citations_and_forwards_filters(tmp_path) -> None:
    doc_id = uuid.uuid4()
    retrieved = [
        RetrievedChunk(
            chunk_id=uuid.uuid4(),
            document_id=doc_id,
            filename="aurora_x2_manual.md",
            chunk_index=0,
            content="The Aurora X2 comes with a 26-month warranty.",
            page=None,
            score=0.0328,
            vector_score=0.93,
            fts_score=0.51,
        )
    ]
    fake_llm = RecordingFakeChatModel(
        structured_reply=GroundedAnswer(
            found=True,
            answer="It has a 26-month warranty [1].",
            cited_passages=[1],
        ),
        received_messages=[],
    )
    app = _build_test_app(tmp_path=tmp_path, llm=fake_llm)
    mock_retrieve = AsyncMock(return_value=retrieved)

    with patch("app.api.routes.chat.retrieve_chunks", new=mock_retrieve):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post(
                "/ask",
                json={
                    "question": "How long is the warranty?",
                    "top_k": 3,
                    "document_ids": [str(doc_id)],
                    "search_mode": "hybrid",
                },
            )

    assert resp.status_code == 200
    body = resp.json()
    assert body["grounded"] is True
    assert body["answer"] == "It has a 26-month warranty [1]."
    assert len(body["citations"]) == 1
    assert body["citations"][0]["document_id"] == str(doc_id)
    assert body["citations"][0]["vector_score"] == 0.93
    assert body["citations"][0]["fts_score"] == 0.51
    kwargs = mock_retrieve.await_args.kwargs
    assert kwargs["document_ids"] == [doc_id]
    assert kwargs["search_mode"] == "hybrid"
    assert kwargs["top_k"] == 3


async def test_ask_returns_ungrounded_fallback_when_knowledge_base_is_empty(tmp_path) -> None:
    fake_llm = RecordingFakeChatModel(received_messages=[])
    app = _build_test_app(tmp_path=tmp_path, llm=fake_llm)

    with patch("app.api.routes.chat.retrieve_chunks", new=AsyncMock(return_value=[])):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post("/ask", json={"question": "Anything there?"})

    assert resp.status_code == 200
    assert resp.json() == {"answer": FALLBACK_ANSWER, "grounded": False, "citations": []}
    assert fake_llm.received_messages == []


def _parse_sse_events(body: str) -> list[tuple[str, dict]]:
    """Parse an SSE response payload into `(event_name, parsed_json_data)` pairs."""
    events: list[tuple[str, dict]] = []
    for block in body.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = ""
        data_raw = ""
        for line in block.splitlines():
            if line.startswith("event: "):
                event_name = line[len("event: ") :].strip()
            elif line.startswith("data: "):
                data_raw = line[len("data: ") :].strip()
        if event_name:
            events.append((event_name, json.loads(data_raw)))
    return events


async def test_ask_caches_answer_on_miss_and_hits_on_semantically_equivalent_query(tmp_path) -> None:
    doc_id = uuid.uuid4()
    retrieved = [
        RetrievedChunk(
            chunk_id=uuid.uuid4(),
            document_id=doc_id,
            filename="aurora_x2_manual.md",
            chunk_index=0,
            content="The Aurora X2 comes with a 26-month warranty.",
            page=None,
            score=0.0328,
            vector_score=0.95,
            fts_score=0.61,
        )
    ]
    embedder = RecordingFakeEmbeddings(keyword_axes={"warranty": 7})
    fake_llm = RecordingFakeChatModel(
        structured_reply=GroundedAnswer(
            found=True,
            answer="The warranty lasts 26 months [1].",
            cited_passages=[1],
        ),
        received_messages=[],
    )
    fake_redis = _FakeRedis()
    app = _build_test_app(tmp_path=tmp_path, redis_client=fake_redis, embedder=embedder, llm=fake_llm)
    mock_retrieve = AsyncMock(return_value=retrieved)

    with patch("app.api.routes.chat.retrieve_chunks", new=mock_retrieve):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            first = await client.post(
                "/ask",
                json={"question": "How long is the warranty?", "document_ids": [str(doc_id)]},
            )
            second = await client.post(
                "/ask",
                json={"question": "What is the warranty duration?", "document_ids": [str(doc_id)]},
            )

    # First call: MISS, populates cache, passes pre-computed query_vector to retrieve_chunks.
    assert first.status_code == 200
    assert first.headers["x-cache"] == "MISS"
    assert mock_retrieve.await_count == 1
    assert mock_retrieve.await_args.kwargs["query_vector"] is not None

    # Second call (paraphrase hitting same semantic axis): HIT, skips DB & LLM completely!
    assert second.status_code == 200
    assert second.headers["x-cache"] == "HIT"
    assert float(second.headers["x-cache-similarity"]) == pytest.approx(1.0, abs=1e-4)
    assert second.json() == first.json()
    assert mock_retrieve.await_count == 1
    assert len(fake_llm.received_messages) == 1
    # One embedding call for first query, one for second query (never double-embedded on miss).
    assert len(embedder.queries) == 2


async def test_ask_bypasses_cache_when_use_cache_is_false(tmp_path) -> None:
    retrieved = [
        RetrievedChunk(
            chunk_id=uuid.uuid4(),
            document_id=uuid.uuid4(),
            filename="manual.md",
            chunk_index=0,
            content="Warranty is 26 months.",
            page=None,
            score=0.03,
        )
    ]
    fake_llm = RecordingFakeChatModel(received_messages=[])
    app = _build_test_app(tmp_path=tmp_path, llm=fake_llm)

    with patch("app.api.routes.chat.retrieve_chunks", new=AsyncMock(return_value=retrieved)):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post("/ask", json={"question": "Warranty?", "use_cache": False})

    assert resp.status_code == 200
    assert resp.headers["x-cache"] == "BYPASS"


async def test_ask_invalidates_semantic_cache_after_delete_bumps_corpus_version(tmp_path) -> None:
    doc_id = uuid.uuid4()
    retrieved = [
        RetrievedChunk(
            chunk_id=uuid.uuid4(),
            document_id=doc_id,
            filename="manual.md",
            chunk_index=0,
            content="Error E04 is caused by the transport clip.",
            page=None,
            score=0.03,
        )
    ]
    embedder = RecordingFakeEmbeddings(keyword_axes={"e04": 3})
    fake_llm = RecordingFakeChatModel(received_messages=[])
    fake_redis = _FakeRedis()
    app = _build_test_app(tmp_path=tmp_path, redis_client=fake_redis, embedder=embedder, llm=fake_llm)
    mock_retrieve = AsyncMock(return_value=retrieved)

    with (
        patch("app.api.routes.chat.retrieve_chunks", new=mock_retrieve),
        patch(
            "app.api.routes.documents.delete_document_and_file",
            new=AsyncMock(return_value=tmp_path / "m.md"),
        ),
    ):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            r1 = await client.post("/ask", json={"question": "What is E04?"})
            r2 = await client.post("/ask", json={"question": "Explain error E04?"})
            del_resp = await client.delete(f"/documents/{doc_id}")
            r3 = await client.post("/ask", json={"question": "Explain error E04?"})

    assert r1.headers["x-cache"] == "MISS"
    assert r2.headers["x-cache"] == "HIT"
    assert del_resp.status_code == 204
    assert r3.headers["x-cache"] == "MISS"
    assert mock_retrieve.await_count == 2
    assert len(fake_llm.received_messages) == 2


async def test_ask_fails_open_when_redis_semantic_cache_is_unavailable(tmp_path) -> None:
    """Regression test: a Redis outage must never break POST /ask."""
    retrieved = [
        RetrievedChunk(
            chunk_id=uuid.uuid4(),
            document_id=uuid.uuid4(),
            filename="manual.md",
            chunk_index=0,
            content="Error E04 is the transport clip.",
            page=None,
            score=0.03,
        )
    ]
    fake_redis = _FakeRedis(fail_cache=True)
    fake_llm = RecordingFakeChatModel(received_messages=[])
    app = _build_test_app(tmp_path=tmp_path, redis_client=fake_redis, llm=fake_llm)

    with patch("app.api.routes.chat.retrieve_chunks", new=AsyncMock(return_value=retrieved)):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post("/ask", json={"question": "What causes E04?"})

    assert resp.status_code == 200
    assert resp.headers["x-cache"] == "BYPASS"
    assert resp.json()["grounded"] is True


async def test_ask_stream_emits_sse_tokens_citations_and_caches_for_subsequent_calls(tmp_path) -> None:
    doc_id = uuid.uuid4()
    retrieved = [
        RetrievedChunk(
            chunk_id=uuid.uuid4(),
            document_id=doc_id,
            filename="aurora_x2_manual.md",
            chunk_index=1,
            content="Error E04 occurs when the orange transport clip is installed.",
            page=2,
            score=0.032,
            vector_score=0.94,
            fts_score=0.58,
        )
    ]
    embedder = RecordingFakeEmbeddings(keyword_axes={"e04": 4})
    fake_llm = RecordingFakeChatModel(
        stream_chunks=["Error E04 ", "is caused by ", "the orange transport clip [1]."],
        received_messages=[],
    )
    fake_redis = _FakeRedis()
    app = _build_test_app(tmp_path=tmp_path, redis_client=fake_redis, embedder=embedder, llm=fake_llm)
    mock_retrieve = AsyncMock(return_value=retrieved)

    with patch("app.api.routes.chat.retrieve_chunks", new=mock_retrieve):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            # First call: live SSE stream (MISS)
            resp1 = await client.post("/ask/stream", json={"question": "What causes error E04?"})
            # Second call with paraphrase: SSE cache HIT (zero DB/LLM calls)
            resp2 = await client.post("/ask/stream", json={"question": "Why do I get E04?"})

    assert resp1.status_code == 200
    assert resp1.headers["content-type"].startswith("text/event-stream")
    assert resp1.headers["x-cache"] == "MISS"
    assert resp1.headers["x-accel-buffering"] == "no"
    assert resp1.headers["cache-control"] == "no-cache"

    events1 = _parse_sse_events(resp1.text)
    assert events1[0][0] == "metadata"
    assert events1[0][1]["cache_hit"] is False
    assert events1[0][1]["retrieved_chunks"] == 1

    token_deltas = [data["delta"] for name, data in events1 if name == "token"]
    assert token_deltas == ["Error E04 ", "is caused by ", "the orange transport clip [1]."]

    assert events1[-1][0] == "done"
    done1 = events1[-1][1]
    assert done1["grounded"] is True
    assert done1["answer"] == "Error E04 is caused by the orange transport clip [1]."
    assert len(done1["citations"]) == 1
    assert done1["citations"][0]["document_id"] == str(doc_id)
    assert done1["citations"][0]["page"] == 2

    # Second streamed request hits the semantic cache directly!
    assert resp2.status_code == 200
    assert resp2.headers["x-cache"] == "HIT"
    events2 = _parse_sse_events(resp2.text)
    assert events2[0][1]["cache_hit"] is True
    assert events2[-1][0] == "done"
    assert events2[-1][1]["cache_hit"] is True
    assert events2[-1][1]["answer"] == done1["answer"]
    assert mock_retrieve.await_count == 1
    assert len(fake_llm.received_messages) == 1


async def test_ask_stream_empty_kb_returns_fallback_without_calling_llm(tmp_path) -> None:
    fake_llm = RecordingFakeChatModel(received_messages=[])
    app = _build_test_app(tmp_path=tmp_path, llm=fake_llm)

    with patch("app.api.routes.chat.retrieve_chunks", new=AsyncMock(return_value=[])):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post("/ask/stream", json={"question": "Anything?"})

    assert resp.status_code == 200
    events = _parse_sse_events(resp.text)
    assert events[-1][0] == "done"
    assert events[-1][1]["answer"] == FALLBACK_ANSWER
    assert events[-1][1]["grounded"] is False
    assert events[-1][1]["citations"] == []
    assert fake_llm.received_messages == []


async def test_ask_stream_emits_error_event_on_mid_stream_llm_failure(tmp_path) -> None:
    retrieved = [
        RetrievedChunk(
            chunk_id=uuid.uuid4(),
            document_id=uuid.uuid4(),
            filename="manual.md",
            chunk_index=0,
            content="Some context.",
            page=None,
            score=0.03,
        )
    ]
    fake_llm = RecordingFakeChatModel(fail_stream=True, received_messages=[])
    app = _build_test_app(tmp_path=tmp_path, llm=fake_llm)

    with patch("app.api.routes.chat.retrieve_chunks", new=AsyncMock(return_value=retrieved)):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post("/ask/stream", json={"question": "Will it fail?"})

    assert resp.status_code == 200
    events = _parse_sse_events(resp.text)
    assert events[-1][0] == "error"
    assert "Simulated LLM streaming failure" in events[-1][1]["detail"]


async def test_ask_stream_returns_502_before_opening_stream_when_retrieval_fails(tmp_path) -> None:
    app = _build_test_app(tmp_path=tmp_path)

    with patch("app.api.routes.chat.retrieve_chunks", new=AsyncMock(side_effect=RuntimeError("DB offline"))):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post("/ask/stream", json={"question": "Will DB fail?"})

    assert resp.status_code == 502
    assert "Retrieval failed" in resp.json()["detail"]


async def test_ask_stream_enforces_uncited_guardrail_in_done_event(tmp_path) -> None:
    """Regression test: streamed prose without valid [n] citations must resolve to grounded=False."""
    retrieved = [
        RetrievedChunk(
            chunk_id=uuid.uuid4(),
            document_id=uuid.uuid4(),
            filename="manual.md",
            chunk_index=0,
            content="Aurora X2 warranty is 26 months.",
            page=None,
            score=0.03,
        )
    ]
    fake_llm = RecordingFakeChatModel(
        stream_chunks=["Paris is the capital of France."],
        received_messages=[],
    )
    app = _build_test_app(tmp_path=tmp_path, llm=fake_llm)

    with patch("app.api.routes.chat.retrieve_chunks", new=AsyncMock(return_value=retrieved)):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post("/ask/stream", json={"question": "Capital of France?"})

    events = _parse_sse_events(resp.text)
    done = events[-1][1]
    assert done["grounded"] is False
    assert done["answer"] == FALLBACK_ANSWER
    assert done["citations"] == []


@pytest.mark.parametrize(
    "payload",
    [
        {"question": "Valid?", "max_retries": -1},
        {"question": "Valid?", "max_retries": 6},
    ],
)
async def test_ask_agent_rejects_out_of_bounds_max_retries_with_422(tmp_path, payload: dict) -> None:
    app = _build_test_app(tmp_path=tmp_path)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post("/ask/agent", json=payload)
    assert resp.status_code == 422


async def test_ask_agent_returns_trace_caches_under_agent_namespace_and_isolates_from_ask(tmp_path) -> None:
    doc_id = uuid.uuid4()
    retrieved = [
        RetrievedChunk(
            chunk_id=uuid.uuid4(),
            document_id=doc_id,
            filename="aurora_x2_manual.md",
            chunk_index=0,
            content="The Aurora X2 comes with a 26-month warranty.",
            page=None,
            score=0.032,
            vector_score=0.95,
            fts_score=0.52,
        )
    ]
    embedder = RecordingFakeEmbeddings(keyword_axes={"warranty": 9})
    fake_llm = RecordingFakeChatModel(
        structured_replies_by_schema={
            "RelevanceGrade": [
                RelevanceGrade(relevant=True, relevant_indices=[1], reason="Direct match.")
            ],
            "GroundedAnswer": [
                GroundedAnswer(
                    found=True,
                    answer="The warranty lasts 26 months [1].",
                    cited_passages=[1],
                )
            ],
        },
        received_messages=[],
    )
    fake_redis = _FakeRedis()
    app = _build_test_app(tmp_path=tmp_path, redis_client=fake_redis, embedder=embedder, llm=fake_llm)
    mock_agent_retrieve = AsyncMock(return_value=retrieved)
    mock_linear_retrieve = AsyncMock(return_value=retrieved)

    with (
        patch("app.services.agent_graph.retrieve_chunks", new=mock_agent_retrieve),
        patch("app.api.routes.chat.retrieve_chunks", new=mock_linear_retrieve),
    ):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            agent_1 = await client.post("/ask/agent", json={"question": "How long is the warranty?"})
            agent_2 = await client.post("/ask/agent", json={"question": "What warranty duration applies?"})
            # Linear `/ask` must use its own `rag` cache namespace and NOT collide with `agent_r2`.
            linear = await client.post("/ask", json={"question": "What warranty duration applies?"})

    assert agent_1.status_code == 200
    assert agent_1.headers["x-cache"] == "MISS"
    body1 = agent_1.json()
    assert body1["grounded"] is True
    assert body1["agent_trace"]["visited_nodes"] == [
        "hybrid_retriever",
        "relevance_grader",
        "grounded_generator",
    ]
    assert body1["agent_trace"]["attempts"] == 1
    assert body1["agent_trace"]["rewrites_performed"] == 0

    assert agent_2.status_code == 200
    assert agent_2.headers["x-cache"] == "HIT"
    body2 = agent_2.json()
    assert body2["answer"] == body1["answer"]
    assert body2["agent_trace"]["visited_nodes"] == ["semantic_cache"]
    assert body2["agent_trace"]["attempts"] == 0
    assert mock_agent_retrieve.await_count == 1

    assert linear.status_code == 200
    assert linear.headers["x-cache"] == "MISS"
    assert mock_linear_retrieve.await_count == 1


async def test_ask_agent_never_caches_transient_timeout_abstentions(tmp_path) -> None:
    """Regression test: a timeout abstention must never be stored in Redis semantic cache."""
    from app.models.schemas import AgentAskResponse, AgentExecutionMetadata

    timeout_resp = AgentAskResponse(
        answer=FALLBACK_ANSWER,
        grounded=False,
        citations=[],
        agent_trace=AgentExecutionMetadata(
            visited_nodes=["abstain"],
            step_latencies=[],
            attempts=1,
            rewrites_performed=0,
            queries_tried=["Slow question?"],
            abstained=True,
            abstain_reason="timeout_exceeded",
            total_latency_ms=50.0,
        ),
    )
    embedder = RecordingFakeEmbeddings(keyword_axes={"slow": 12})
    fake_redis = _FakeRedis()
    app = _build_test_app(tmp_path=tmp_path, redis_client=fake_redis, embedder=embedder)
    mock_run_agent = AsyncMock(return_value=timeout_resp)

    with patch("app.api.routes.chat.run_agent_rag", new=mock_run_agent):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            r1 = await client.post("/ask/agent", json={"question": "Slow question?"})
            r2 = await client.post("/ask/agent", json={"question": "Slow question?"})

    assert r1.status_code == 200
    assert r1.headers["x-cache"] == "MISS"
    assert r1.json()["agent_trace"]["abstain_reason"] == "timeout_exceeded"
    # Second request MUST still miss and re-run the agent instead of returning a cached timeout!
    assert r2.status_code == 200
    assert r2.headers["x-cache"] == "MISS"
    assert mock_run_agent.await_count == 2
