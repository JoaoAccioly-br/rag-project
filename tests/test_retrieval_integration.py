"""Integration tests against real Docker PostgreSQL (`pgvector` + `unaccent` FTS) and Redis.

Run with:
    docker compose up -d
    uv run alembic upgrade head
    uv run pytest -m integration

These tests verify real SQL + pgvector `<=>` cosine search, PostgreSQL `public.rag_fts`
accent-insensitive FTS + GIN index, Hybrid RRF fusion, `document_ids` scoping, `READY`-only
filtering, SHA-256 deduplication (`409 Conflict` + `FAILED` retry), ARQ background job
execution, stuck-document recovery, and safe `DELETE /documents/{id}` + `corpus_version`
invalidation — using deterministic fake embeddings/LLM so results are 100% reproducible.
"""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from arq import create_pool
from httpx import ASGITransport, AsyncClient
from sqlalchemy import delete

from app.core.config import Settings, get_settings
from app.core.database import create_engine, create_session_factory
from app.core.providers import format_query_text, get_embeddings, get_llm
from app.core.redis import build_arq_redis_settings, get_corpus_version
from app.main import create_app
from app.models.db import Document, DocumentChunk, DocumentStatus
from app.services.agent_graph import RelevanceGrade, RewrittenQuery
from app.services.ingestion import compute_sha256
from app.services.rag_chain import FALLBACK_ANSWER, GroundedAnswer
from app.services.retrieval import (
    retrieve_chunks,
    retrieve_fts_chunks,
    retrieve_hybrid_chunks,
)
from app.workers.arq_worker import ingest_document_job, recover_stuck_documents
from tests.conftest import RecordingFakeChatModel, RecordingFakeEmbeddings, unit_axis_vector

pytestmark = pytest.mark.integration


def _integration_settings(tmp_path: Path) -> Settings:
    base = get_settings()
    return Settings(
        google_api_key="integration-test-key",
        database_url=base.database_url,
        redis_url=base.redis_url,
        storage_dir=tmp_path / "storage",
        chunk_size=120,
        chunk_overlap=20,
        stuck_pending_seconds=60,
    )


async def test_live_async_upload_dedup_worker_hybrid_ask_and_delete(tmp_path: Path) -> None:
    """Full Phase 3 lifecycle against real PostgreSQL (pgvector + FTS) and Redis/ARQ."""
    settings = _integration_settings(tmp_path)
    embedder = RecordingFakeEmbeddings(
        keyword_axes={
            "error e04": 0,
            "26-month warranty": 1,
            "descaling": 2,
        }
    )
    llm = RecordingFakeChatModel(
        structured_reply=GroundedAnswer(
            found=True,
            answer="Error E04 means the orange transport clip is still installed [1].",
            cited_passages=[1],
        ),
        received_messages=[],
    )

    app = create_app(settings=settings)
    app.dependency_overrides[get_embeddings] = lambda: embedder
    app.dependency_overrides[get_llm] = lambda: llm

    created_doc_id: uuid.UUID | None = None
    try:
        async with (
            app.router.lifespan_context(app),
            AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
        ):
            # 1. Live /health against Docker Postgres & Redis
            health_resp = await client.get("/health")
            assert health_resp.status_code == 200
            assert health_resp.json()["status"] == "ok"

            version_before = await get_corpus_version(app.state.redis)

            # 2. Async upload returns 202 Accepted (PENDING) and enqueues onto Redis/ARQ
            unique_tag = uuid.uuid4().hex[:8]
            markdown = (
                f"Section 1 ({unique_tag}): Error E04 occurs when the orange transport clip is installed.\n\n"
                "Section 2: The Aurora X2 includes a 26-month warranty covering defects.\n\n"
                "Section 3: Run descaling every 240 brewing cycles using DescaleCare."
            ).encode()

            upload_resp = await client.post(
                "/documents",
                files={"file": ("integration_manual.md", markdown, "text/markdown")},
            )
            assert upload_resp.status_code == 202
            uploaded = upload_resp.json()
            created_doc_id = uuid.UUID(uploaded["id"])
            assert uploaded["status"] == "PENDING"
            assert uploaded["file_hash"] == compute_sha256(markdown)
            saved_disk_file = settings.storage_dir / f"{created_doc_id}.md"
            assert saved_disk_file.is_file()

            # 3. Duplicate upload while PENDING immediately returns 409 Conflict
            dup_resp = await client.post(
                "/documents",
                files={"file": ("duplicate_name.md", markdown, "text/markdown")},
            )
            assert dup_resp.status_code == 409
            assert dup_resp.json()["detail"]["document_id"] == uploaded["id"]
            assert dup_resp.json()["detail"]["status"] == "PENDING"

            # 4. Run the ARQ worker job directly against live Postgres + Redis
            worker_ctx = {
                "settings": settings,
                "session_factory": app.state.session_factory,
                "embeddings": embedder,
                "redis": app.state.redis,
                "job_try": 1,
            }
            job_result = await ingest_document_job(worker_ctx, uploaded["id"])
            assert job_result["status"] == "ready"
            assert job_result["chunk_count"] >= 3
            version_after_ready = await get_corpus_version(app.state.redis)
            assert version_after_ready == version_before + 1

            # 5. Polling GET /documents/{id}/status reflects READY + chunk_count
            status_resp = await client.get(f"/documents/{created_doc_id}/status")
            assert status_resp.status_code == 200
            assert status_resp.json()["status"] == "READY"
            assert status_resp.json()["chunk_count"] == job_result["chunk_count"]

            # 6. Duplicate upload while READY also returns 409 Conflict
            dup_ready_resp = await client.post(
                "/documents",
                files={"file": ("integration_manual.md", markdown, "text/markdown")},
            )
            assert dup_ready_resp.status_code == 409
            assert dup_ready_resp.json()["detail"]["status"] == "READY"

            # 7. Hybrid /ask returns grounded answer + both vector_score and fts_score
            ask_resp = await client.post(
                "/ask",
                json={
                    "question": "What causes error E04 and how do I fix it?",
                    "top_k": 2,
                    "document_ids": [uploaded["id"]],
                },
            )
            assert ask_resp.status_code == 200
            ask_body = ask_resp.json()
            assert ask_body["grounded"] is True
            assert len(ask_body["citations"]) == 1
            top_citation = ask_body["citations"][0]
            assert top_citation["vector_score"] == pytest.approx(1.0, abs=1e-3)
            assert top_citation["fts_score"] is not None and top_citation["fts_score"] > 0

            expected_query = format_query_text(
                "What causes error E04 and how do I fix it?",
                embedding_model=settings.embedding_model,
                query_prefix=settings.embedding_query_prefix,
            )
            assert embedder.queries == [expected_query]

            # 8. Explicit empty `document_ids: []` abstains cleanly
            empty_scope_resp = await client.post(
                "/ask",
                json={"question": "What causes error E04?", "document_ids": []},
            )
            assert empty_scope_resp.status_code == 200
            assert empty_scope_resp.json() == {
                "answer": FALLBACK_ANSWER,
                "grounded": False,
                "citations": [],
            }

            # 9. DELETE /documents/{id} removes DB row + chunks + disk file + bumps corpus_version
            del_resp = await client.delete(f"/documents/{created_doc_id}")
            assert del_resp.status_code == 204
            assert not saved_disk_file.exists()
            assert await get_corpus_version(app.state.redis) == version_after_ready + 1

            # Subsequent status check returns 404
            missing_resp = await client.get(f"/documents/{created_doc_id}/status")
            assert missing_resp.status_code == 404
            created_doc_id = None
    finally:
        if created_doc_id is not None:
            engine = create_engine(settings.database_url)
            session_factory = create_session_factory(engine)
            async with session_factory() as session:
                await session.execute(delete(Document).where(Document.id == created_doc_id))
                await session.commit()
            await engine.dispose()


async def test_failed_document_can_be_retried_by_reuploading(tmp_path: Path) -> None:
    """Re-uploading a file whose previous attempt FAILED resets it to PENDING (202)."""
    settings = _integration_settings(tmp_path)
    app = create_app(settings=settings)
    content = f"# Retryable file {uuid.uuid4().hex}".encode()
    file_hash = compute_sha256(content)
    doc_id = uuid.uuid4()

    try:
        async with (
            app.router.lifespan_context(app),
            AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
        ):
            async with app.state.session_factory() as session:
                session.add(
                    Document(
                        id=doc_id,
                        filename="retry.md",
                        file_hash=file_hash,
                        file_path=str(settings.storage_dir / f"{doc_id}.md"),
                        status=DocumentStatus.FAILED,
                        error_message="Previous Ollama timeout",
                    )
                )
                await session.commit()

            resp = await client.post(
                "/documents",
                files={"file": ("retry.md", content, "text/markdown")},
            )
            assert resp.status_code == 202
            body = resp.json()
            assert body["id"] == str(doc_id)
            assert body["status"] == "PENDING"
            assert body["error_message"] is None
    finally:
        engine = create_engine(settings.database_url)
        session_factory = create_session_factory(engine)
        async with session_factory() as session:
            await session.execute(delete(Document).where(Document.id == doc_id))
            await session.commit()
        await engine.dispose()


async def test_recover_stuck_documents_live_postgres_and_redis(tmp_path: Path) -> None:
    """Verify the ARQ cron sweeper finds stale PENDING documents and re-enqueues them."""
    settings = _integration_settings(tmp_path)
    engine = create_engine(settings.database_url)
    session_factory = create_session_factory(engine)
    arq_redis = await create_pool(build_arq_redis_settings(settings.redis_url))

    stuck_id = uuid.uuid4()
    stale_time = datetime.now(UTC) - timedelta(minutes=10)
    try:
        async with session_factory() as session:
            session.add(
                Document(
                    id=stuck_id,
                    filename="stuck.md",
                    file_hash=compute_sha256(f"stuck-{stuck_id}".encode()),
                    file_path=str(tmp_path / "stuck.md"),
                    status=DocumentStatus.PENDING,
                    created_at=stale_time,
                    updated_at=stale_time,
                )
            )
            await session.commit()

        recovered = await recover_stuck_documents(
            {
                "settings": settings,
                "session_factory": session_factory,
                "redis": arq_redis,
            }
        )
        assert recovered >= 1
    finally:
        await arq_redis.aclose()
        async with session_factory() as session:
            await session.execute(delete(Document).where(Document.id == stuck_id))
            await session.commit()
        await engine.dispose()


async def test_fts_accent_insensitive_multilingual_and_punctuation_safe(tmp_path: Path) -> None:
    """Verify `public.rag_fts` (`unaccent` + `simple`) matches PT/ES/DE accents and exact codes."""
    settings = _integration_settings(tmp_path)
    engine = create_engine(settings.database_url)
    session_factory = create_session_factory(engine)

    doc_id = uuid.uuid4()
    try:
        async with session_factory() as session:
            session.add(
                Document(
                    id=doc_id,
                    filename="multilingual.md",
                    file_hash=compute_sha256(f"multi-{doc_id}".encode()),
                    file_path=str(tmp_path / "multilingual.md"),
                    status=DocumentStatus.READY,
                )
            )
            await session.flush()
            session.add_all(
                [
                    DocumentChunk(
                        document_id=doc_id,
                        chunk_index=0,
                        content="Guia PT-BR: Execute a descalcificação usando solução AquaPure.",
                        chunk_metadata={"source": "multilingual.md"},
                        embedding=unit_axis_vector(10),
                    ),
                    DocumentChunk(
                        document_id=doc_id,
                        chunk_index=1,
                        content="Código de error E04: retire la pinza naranja de configuración.",
                        chunk_metadata={"source": "multilingual.md"},
                        embedding=unit_axis_vector(11),
                    ),
                ]
            )
            await session.commit()

            pt_hits = await retrieve_fts_chunks(
                db=session,
                question="Como fazer descalcificacao com solucao?",
                top_k=5,
                document_ids=[doc_id],
            )
            assert len(pt_hits) == 1
            assert pt_hits[0].chunk_index == 0
            assert pt_hits[0].fts_score is not None and pt_hits[0].fts_score > 0

            es_hits = await retrieve_fts_chunks(
                db=session,
                question="error E04 configuracion",
                top_k=5,
                document_ids=[doc_id],
            )
            assert len(es_hits) == 1
            assert es_hits[0].chunk_index == 1

            empty_hits = await retrieve_fts_chunks(
                db=session,
                question="??? !!! ---",
                top_k=5,
                document_ids=[doc_id],
            )
            assert empty_hits == []
    finally:
        async with session_factory() as session:
            await session.execute(delete(Document).where(Document.id == doc_id))
            await session.commit()
        await engine.dispose()


async def test_hybrid_rrf_dual_match_and_document_ids_isolation(tmp_path: Path) -> None:
    """Verify Hybrid RRF boosts dual-hit chunks and `document_ids` isolates multi-doc corpora."""
    settings = _integration_settings(tmp_path)
    engine = create_engine(settings.database_url)
    session_factory = create_session_factory(engine)

    doc_a = uuid.uuid4()
    doc_b = uuid.uuid4()
    try:
        async with session_factory() as session:
            session.add_all(
                [
                    Document(
                        id=doc_a,
                        filename="doc_a.md",
                        file_hash=compute_sha256(f"a-{doc_a}".encode()),
                        file_path=str(tmp_path / "doc_a.md"),
                        status=DocumentStatus.READY,
                    ),
                    Document(
                        id=doc_b,
                        filename="doc_b.md",
                        file_hash=compute_sha256(f"b-{doc_b}".encode()),
                        file_path=str(tmp_path / "doc_b.md"),
                        status=DocumentStatus.READY,
                    ),
                ]
            )
            await session.flush()

            dual_vec = [0.0] * 768
            dual_vec[20] = 0.8
            dual_vec[21] = 0.6

            session.add_all(
                [
                    DocumentChunk(
                        document_id=doc_a,
                        chunk_index=0,
                        content="Purely semantic overview without exact model identifier.",
                        chunk_metadata={"source": "doc_a.md"},
                        embedding=unit_axis_vector(20),
                    ),
                    DocumentChunk(
                        document_id=doc_a,
                        chunk_index=1,
                        content="Diagnostic code QX99 triggers automatic boiler shutdown.",
                        chunk_metadata={"source": "doc_a.md"},
                        embedding=dual_vec,
                    ),
                    DocumentChunk(
                        document_id=doc_b,
                        chunk_index=0,
                        content="Separate manual mentioning QX99 inside doc B.",
                        chunk_metadata={"source": "doc_b.md"},
                        embedding=unit_axis_vector(20),
                    ),
                ]
            )
            await session.commit()

            embedder = RecordingFakeEmbeddings(keyword_axes={"qx99": 20})

            hybrid_a = await retrieve_hybrid_chunks(
                db=session,
                embedder=embedder,
                question="What does QX99 trigger?",
                top_k=5,
                document_ids=[doc_a],
            )
            assert all(c.document_id == doc_a for c in hybrid_a)
            assert hybrid_a[0].chunk_index == 1
            assert hybrid_a[0].vector_score == pytest.approx(0.8, abs=1e-3)
            assert hybrid_a[0].fts_score is not None and hybrid_a[0].fts_score > 0

            vector_only_a = await retrieve_chunks(
                db=session,
                embedder=embedder,
                question="What does QX99 trigger?",
                top_k=5,
                document_ids=[doc_a],
                search_mode="vector",
            )
            assert vector_only_a[0].chunk_index == 0
    finally:
        async with session_factory() as session:
            await session.execute(delete(Document).where(Document.id.in_([doc_a, doc_b])))
            await session.commit()
        await engine.dispose()


async def test_retrieval_excludes_non_ready_documents(tmp_path: Path) -> None:
    """Chunks belonging to FAILED or PENDING documents must never be retrieved in vector or FTS."""
    settings = _integration_settings(tmp_path)
    engine = create_engine(settings.database_url)
    session_factory = create_session_factory(engine)

    ready_doc_id = uuid.uuid4()
    failed_doc_id = uuid.uuid4()
    target_vector = unit_axis_vector(42)

    try:
        async with session_factory() as session:
            session.add_all(
                [
                    Document(
                        id=ready_doc_id,
                        filename="ready.md",
                        file_hash=compute_sha256(f"ready-{ready_doc_id}".encode()),
                        file_path=str(tmp_path / "ready.md"),
                        status=DocumentStatus.READY,
                    ),
                    Document(
                        id=failed_doc_id,
                        filename="failed.md",
                        file_hash=compute_sha256(f"failed-{failed_doc_id}".encode()),
                        file_path=str(tmp_path / "failed.md"),
                        status=DocumentStatus.FAILED,
                        error_message="simulated failure",
                    ),
                ]
            )
            await session.flush()
            session.add_all(
                [
                    DocumentChunk(
                        document_id=ready_doc_id,
                        chunk_index=0,
                        content="Visible chunk about secret_ready_marker.",
                        chunk_metadata={"source": "ready.md"},
                        embedding=target_vector,
                    ),
                    DocumentChunk(
                        document_id=failed_doc_id,
                        chunk_index=0,
                        content="Hidden chunk about secret_ready_marker from failed document.",
                        chunk_metadata={"source": "failed.md"},
                        embedding=target_vector,
                    ),
                ]
            )
            await session.commit()

            embedder = RecordingFakeEmbeddings(keyword_axes={"secret_ready_marker": 42})
            for mode in ("vector", "fts", "hybrid"):
                results = await retrieve_chunks(
                    db=session,
                    embedder=embedder,
                    question="Find secret_ready_marker",
                    top_k=5,
                    document_ids=[ready_doc_id, failed_doc_id],
                    search_mode=mode,
                )
                returned_doc_ids = {r.document_id for r in results}
                assert ready_doc_id in returned_doc_ids
                assert failed_doc_id not in returned_doc_ids
    finally:
        async with session_factory() as session:
            await session.execute(delete(Document).where(Document.id.in_([ready_doc_id, failed_doc_id])))
            await session.commit()
        await engine.dispose()


async def test_live_semantic_cache_hit_invalidation_and_sse_streaming(tmp_path: Path) -> None:
    """Verify Phase 4 Semantic Cache HIT/MISS, corpus_version invalidation, and SSE on Docker."""
    settings = _integration_settings(tmp_path)
    embedder = RecordingFakeEmbeddings(keyword_axes={"warranty": 31})
    llm = RecordingFakeChatModel(
        stream_chunks=["The Aurora X2 ", "includes a 26-month warranty [1]."],
        structured_reply=GroundedAnswer(
            found=True,
            answer="The Aurora X2 includes a 26-month warranty [1].",
            cited_passages=[1],
        ),
        received_messages=[],
    )

    app = create_app(settings=settings)
    app.dependency_overrides[get_embeddings] = lambda: embedder
    app.dependency_overrides[get_llm] = lambda: llm

    created_doc_id: uuid.UUID | None = None
    try:
        async with (
            app.router.lifespan_context(app),
            AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
        ):
            unique_tag = uuid.uuid4().hex[:8]
            markdown = f"Section ({unique_tag}): The Aurora X2 includes a 26-month warranty.".encode()
            upload_resp = await client.post(
                "/documents",
                files={"file": ("cache_test.md", markdown, "text/markdown")},
            )
            assert upload_resp.status_code == 202
            created_doc_id = uuid.UUID(upload_resp.json()["id"])

            worker_ctx = {
                "settings": settings,
                "session_factory": app.state.session_factory,
                "embeddings": embedder,
                "redis": app.state.redis,
                "job_try": 1,
            }
            job_result = await ingest_document_job(worker_ctx, str(created_doc_id))
            assert job_result["status"] == "ready"

            # 1. Cold SSE stream -> MISS + populates Redis semantic cache
            stream_1 = await client.post(
                "/ask/stream",
                json={
                    "question": "How long is the Aurora X2 warranty?",
                    "document_ids": [str(created_doc_id)],
                },
            )
            assert stream_1.status_code == 200
            assert stream_1.headers["x-cache"] == "MISS"
            assert "event: token" in stream_1.text
            assert "event: done" in stream_1.text
            assert len(llm.received_messages) == 1

            # 2. Paraphrase via standard /ask -> HIT from real Redis without calling LLM!
            ask_hit = await client.post(
                "/ask",
                json={
                    "question": "What warranty period comes with the machine?",
                    "document_ids": [str(created_doc_id)],
                },
            )
            assert ask_hit.status_code == 200
            assert ask_hit.headers["x-cache"] == "HIT"
            assert ask_hit.json()["grounded"] is True
            assert len(llm.received_messages) == 1

            # 3. DELETE document -> bumps corpus_version in Redis -> next /ask MUST miss
            del_resp = await client.delete(f"/documents/{created_doc_id}")
            assert del_resp.status_code == 204
            created_doc_id = None

            post_delete = await client.post(
                "/ask",
                json={
                    "question": "What warranty period comes with the machine?",
                    "document_ids": [upload_resp.json()["id"]],
                },
            )
            assert post_delete.status_code == 200
            assert post_delete.headers["x-cache"] == "MISS"
            assert post_delete.json() == {
                "answer": FALLBACK_ANSWER,
                "grounded": False,
                "citations": [],
            }
            # Validate SSE done payload JSON parses cleanly
            done_lines = [line for line in stream_1.text.splitlines() if line.startswith("data: ")]
            done_payload = json.loads(done_lines[-1][len("data: ") :])
            assert done_payload["grounded"] is True
    finally:
        if created_doc_id is not None:
            engine = create_engine(settings.database_url)
            session_factory = create_session_factory(engine)
            async with session_factory() as session:
                await session.execute(delete(Document).where(Document.id == created_doc_id))
                await session.commit()
            await engine.dispose()


async def test_live_agentic_rag_self_correction_and_telemetry(tmp_path: Path) -> None:
    """Verify Phase 5 LangGraph self-correcting retrieval + telemetry against real Postgres & Redis."""
    settings = _integration_settings(tmp_path)
    embedder = RecordingFakeEmbeddings(
        keyword_axes={
            "s-402": 51,
            "flw-hal-09": 51,
            "unrelated": 52,
        }
    )
    llm = RecordingFakeChatModel(
        structured_replies_by_schema={
            "RelevanceGrade": [
                RelevanceGrade(relevant=False, relevant_indices=[], reason="Need code S-402 details."),
                RelevanceGrade(relevant=True, relevant_indices=[1], reason="Found S-402 and FLW-HAL-09."),
            ],
            "RewrittenQuery": [
                RewrittenQuery(
                    rewritten_query="Diagnostic code S-402 sensor FLW-HAL-09",
                    rationale="Add exact service code.",
                )
            ],
            "GroundedAnswer": [
                GroundedAnswer(
                    found=True,
                    answer="Code S-402 indicates flow-meter drift; replace sensor FLW-HAL-09 [1].",
                    cited_passages=[1],
                )
            ],
        },
        received_messages=[],
    )

    app = create_app(settings=settings)
    app.dependency_overrides[get_embeddings] = lambda: embedder
    app.dependency_overrides[get_llm] = lambda: llm

    created_doc_id: uuid.UUID | None = None
    try:
        async with (
            app.router.lifespan_context(app),
            AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
        ):
            unique_tag = uuid.uuid4().hex[:8]
            markdown = (
                f"Section 1 ({unique_tag}): General unrelated overview of casing dimensions.\n\n"
                "Section 2: Service code S-402 indicates flow-meter drift; replace sensor FLW-HAL-09."
            ).encode()
            upload_resp = await client.post(
                "/documents",
                files={"file": ("service_bulletin.md", markdown, "text/markdown")},
            )
            assert upload_resp.status_code == 202
            created_doc_id = uuid.UUID(upload_resp.json()["id"])

            worker_ctx = {
                "settings": settings,
                "session_factory": app.state.session_factory,
                "embeddings": embedder,
                "redis": app.state.redis,
                "job_try": 1,
            }
            job_result = await ingest_document_job(worker_ctx, str(created_doc_id))
            assert job_result["status"] == "ready"

            resp = await client.post(
                "/ask/agent",
                json={
                    "question": "My bench tool reports unrelated flow drift",
                    "document_ids": [str(created_doc_id)],
                    "top_k": 2,
                },
            )
            assert resp.status_code == 200
            assert resp.headers["x-cache"] == "MISS"
            body = resp.json()
            assert body["grounded"] is True
            assert "FLW-HAL-09" in body["answer"]
            trace = body["agent_trace"]
            assert trace["attempts"] == 2
            assert trace["rewrites_performed"] == 1
            assert trace["visited_nodes"] == [
                "hybrid_retriever",
                "relevance_grader",
                "query_rewriter",
                "hybrid_retriever",
                "relevance_grader",
                "grounded_generator",
            ]
    finally:
        if created_doc_id is not None:
            engine = create_engine(settings.database_url)
            session_factory = create_session_factory(engine)
            async with session_factory() as session:
                await session.execute(delete(Document).where(Document.id == created_doc_id))
                await session.commit()
            await engine.dispose()
