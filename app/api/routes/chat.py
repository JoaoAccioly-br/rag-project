"""Question-answering endpoints: standard JSON (`POST /ask`) and SSE streaming (`POST /ask/stream`).

Phase 4 query pipeline:
  1. Single-embed semantic cache lookup (Redis):
     - Embeds `question` once and checks the scoped Redis bucket keyed by
       `(corpus_version, search_mode, top_k, model_fingerprint, sorted document_ids)`.
     - On HIT -> returns immediately with `X-Cache: HIT` & `X-Cache-Similarity`, skipping
       both PostgreSQL retrieval and the Gemini LLM call.
     - On Redis outage -> fails open (logs a warning and falls through to retrieval + LLM).
  2. Hybrid Search (PostgreSQL):
     - Reuses the already-computed `query_vector` so a cache miss never calls Ollama twice.
  3. Grounded Generation:
     - `POST /ask`: Structured Output (`GroundedAnswer`) + deterministic guardrails.
     - `POST /ask/stream`: Server-Sent Events (`metadata` -> `token`... -> `done` | `error`)
       with proxy-safe headers (`Cache-Control: no-cache`, `X-Accel-Buffering: no`) and
       post-stream citation verification.
  4. Snapshot-safe Cache Population:
     - Stores the resolved `AskResponse` under the `corpus_version` captured BEFORE retrieval
       so concurrent uploads/deletes can never be poisoned by in-flight stale answers.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from fastapi.responses import StreamingResponse
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.core.database import get_db
from app.core.providers import get_embeddings, get_llm
from app.models.schemas import (
    AgentAskRequest,
    AgentAskResponse,
    AgentExecutionMetadata,
    AgentStepTelemetry,
    AskRequest,
    AskResponse,
)
from app.services.agent_graph import run_agent_rag
from app.services.cache import CacheLookupResult, SemanticCache, get_semantic_cache
from app.services.rag_chain import (
    FALLBACK_ANSWER,
    generate_answer,
    resolve_streamed_response,
    stream_answer_tokens,
)
from app.services.retrieval import RetrievedChunk, embed_query_text, retrieve_chunks

logger = logging.getLogger(__name__)

router = APIRouter(tags=["chat"])

CacheStatus = Literal["HIT", "MISS", "BYPASS"]


@dataclass(frozen=True, slots=True)
class _PreparedQuery:
    """Result of the pre-generation phase (semantic cache lookup + retrieval on miss)."""

    cache_status: CacheStatus
    cached_result: CacheLookupResult | None
    chunks: list[RetrievedChunk]
    query_vector: list[float] | None
    corpus_version: int | None
    empty_scope: bool = False


def format_sse_event(event: str, data: dict[str, Any]) -> str:
    """Format a single Server-Sent Events frame (`event: ...\\ndata: ...\\n\\n`)."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _apply_cache_headers(headers: dict[str, str] | Any, prepared: _PreparedQuery) -> None:
    """Attach standard `X-Cache` and optional `X-Cache-Similarity` observability headers."""
    headers["X-Cache"] = prepared.cache_status
    if prepared.cached_result is not None:
        headers["X-Cache-Similarity"] = f"{prepared.cached_result.similarity:.4f}"


async def _prepare_query(
    *,
    settings: Settings,
    payload: AskRequest,
    db: AsyncSession,
    embedder: Embeddings,
    cache: SemanticCache,
) -> _PreparedQuery:
    """Execute semantic cache lookup and (on miss) PostgreSQL retrieval before LLM generation."""
    # Short-circuit explicit empty scope (`document_ids: []`) without touching Ollama/Redis/DB.
    if payload.document_ids is not None and not payload.document_ids:
        return _PreparedQuery(
            cache_status="BYPASS",
            cached_result=None,
            chunks=[],
            query_vector=None,
            corpus_version=None,
            empty_scope=True,
        )

    cache_active = settings.semantic_cache_enabled and payload.use_cache
    query_vector: list[float] | None = None
    corpus_version: int | None = None

    if cache_active:
        try:
            query_vector = await embed_query_text(
                embedder,
                payload.question,
                embedding_model=settings.embedding_model,
                query_prefix=settings.embedding_query_prefix,
            )
        except Exception as exc:
            if payload.search_mode == "fts":
                # FTS retrieval does not need embeddings; degrade gracefully by bypassing cache.
                logger.warning("Query embedding failed during FTS cache lookup (failing open): %s", exc)
                cache_active = False
            else:
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail=f"Retrieval failed: {exc}",
                ) from exc

    if cache_active and query_vector is not None:
        try:
            corpus_version = await cache.current_corpus_version()
            cached_hit = await cache.lookup(
                query_embedding=query_vector,
                document_ids=payload.document_ids,
                top_k=payload.top_k,
                search_mode=payload.search_mode,
                embedding_model=settings.embedding_model,
                llm_model=settings.llm_cache_id,
                corpus_version=corpus_version,
            )
            if cached_hit is not None:
                return _PreparedQuery(
                    cache_status="HIT",
                    cached_result=cached_hit,
                    chunks=[],
                    query_vector=query_vector,
                    corpus_version=corpus_version,
                )
        except Exception as exc:
            # Production resilience: a Redis hiccup must never break /ask.
            logger.warning("Semantic cache lookup failed (failing open): %s", exc)
            corpus_version = None

    try:
        chunks = await retrieve_chunks(
            db=db,
            embedder=embedder,
            question=payload.question,
            top_k=payload.top_k,
            document_ids=payload.document_ids,
            search_mode=payload.search_mode,
            rrf_k=settings.rrf_k,
            embedding_model=settings.embedding_model,
            query_prefix=settings.embedding_query_prefix,
            query_vector=query_vector,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Retrieval failed: {exc}",
        ) from exc

    cache_status: CacheStatus = "MISS" if (cache_active and corpus_version is not None) else "BYPASS"
    return _PreparedQuery(
        cache_status=cache_status,
        cached_result=None,
        chunks=chunks,
        query_vector=query_vector,
        corpus_version=corpus_version,
    )


async def _store_in_cache_safely(
    *,
    cache: SemanticCache,
    settings: Settings,
    payload: AskRequest,
    prepared: _PreparedQuery,
    answer: AskResponse,
) -> None:
    """Populate the semantic cache under the pre-retrieval `corpus_version`, ignoring Redis errors."""
    if (
        prepared.cache_status != "MISS"
        or prepared.empty_scope
        or prepared.query_vector is None
        or prepared.corpus_version is None
    ):
        return
    try:
        await cache.store(
            question=payload.question,
            query_embedding=prepared.query_vector,
            response=answer,
            document_ids=payload.document_ids,
            top_k=payload.top_k,
            search_mode=payload.search_mode,
            embedding_model=settings.embedding_model,
            llm_model=settings.llm_cache_id,
            corpus_version=prepared.corpus_version,
        )
    except Exception as exc:
        logger.warning("Semantic cache store failed (ignored): %s", exc)


@router.post("/ask", response_model=AskResponse)
async def ask_question(
    request: Request,
    response: Response,
    payload: AskRequest,
    db: Annotated[AsyncSession, Depends(get_db)],
    embedder: Annotated[Embeddings, Depends(get_embeddings)],
    llm: Annotated[BaseChatModel, Depends(get_llm)],
    cache: Annotated[SemanticCache, Depends(get_semantic_cache)],
) -> AskResponse:
    """Answer a question strictly from indexed knowledge-base documents with semantic caching."""
    settings: Settings = request.app.state.settings
    prepared = await _prepare_query(
        settings=settings,
        payload=payload,
        db=db,
        embedder=embedder,
        cache=cache,
    )
    _apply_cache_headers(response.headers, prepared)

    if prepared.cached_result is not None:
        return prepared.cached_result.response

    try:
        answer = await generate_answer(
            llm=llm,
            question=payload.question,
            chunks=prepared.chunks,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Answer generation failed: {exc}",
        ) from exc

    await _store_in_cache_safely(
        cache=cache,
        settings=settings,
        payload=payload,
        prepared=prepared,
        answer=answer,
    )
    return answer


@router.post("/ask/stream")
async def ask_question_stream(
    request: Request,
    payload: AskRequest,
    db: Annotated[AsyncSession, Depends(get_db)],
    embedder: Annotated[Embeddings, Depends(get_embeddings)],
    llm: Annotated[BaseChatModel, Depends(get_llm)],
    cache: Annotated[SemanticCache, Depends(get_semantic_cache)],
) -> StreamingResponse:
    """Stream a grounded RAG answer over Server-Sent Events (`text/event-stream`).

    SSE event lifecycle:
      1. `metadata` -> `{cache_hit, cache_similarity, search_mode, retrieved_chunks}`
      2. `token`    -> `{delta}` (0..N incremental text chunks as the LLM generates)
      3. `done`     -> `{answer, grounded, citations, cache_hit, cache_similarity}`
      4. `error`    -> `{detail}` (emitted only if an error occurs after streaming begins)
    """
    settings: Settings = request.app.state.settings
    # Perform cache lookup & PostgreSQL retrieval BEFORE opening the HTTP stream so retrieval
    # errors still return proper 502 status codes and `X-Cache` headers are accurate.
    prepared = await _prepare_query(
        settings=settings,
        payload=payload,
        db=db,
        embedder=embedder,
        cache=cache,
    )

    headers: dict[str, str] = {
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
    }
    _apply_cache_headers(headers, prepared)

    async def event_stream() -> AsyncIterator[str]:
        is_hit = prepared.cached_result is not None
        similarity = prepared.cached_result.similarity if prepared.cached_result is not None else None

        yield format_sse_event(
            "metadata",
            {
                "cache_hit": is_hit,
                "cache_similarity": similarity,
                "search_mode": payload.search_mode,
                "retrieved_chunks": len(prepared.chunks),
            },
        )

        # Fast path 1: Semantic cache HIT (zero DB/LLM latency).
        if prepared.cached_result is not None:
            cached = prepared.cached_result.response
            yield format_sse_event("token", {"delta": cached.answer})
            yield format_sse_event(
                "done",
                {
                    **cached.model_dump(mode="json"),
                    "cache_hit": True,
                    "cache_similarity": similarity,
                },
            )
            return

        # Fast path 2: Zero retrieved chunks -> deterministic fallback without calling LLM.
        if not prepared.chunks:
            fallback = AskResponse(answer=FALLBACK_ANSWER, grounded=False, citations=[])
            yield format_sse_event("token", {"delta": fallback.answer})
            await _store_in_cache_safely(
                cache=cache,
                settings=settings,
                payload=payload,
                prepared=prepared,
                answer=fallback,
            )
            yield format_sse_event(
                "done",
                {
                    **fallback.model_dump(mode="json"),
                    "cache_hit": False,
                    "cache_similarity": None,
                },
            )
            return

        # Live streaming path: emit token deltas as they arrive, then validate citations & cache.
        collected: list[str] = []
        try:
            async for delta in stream_answer_tokens(
                llm=llm,
                question=payload.question,
                chunks=prepared.chunks,
            ):
                collected.append(delta)
                yield format_sse_event("token", {"delta": delta})
        except Exception as exc:
            logger.error("Error while streaming LLM response: %s", exc)
            yield format_sse_event("error", {"detail": f"Answer generation failed: {exc}"})
            return

        resolved = resolve_streamed_response("".join(collected), prepared.chunks)
        await _store_in_cache_safely(
            cache=cache,
            settings=settings,
            payload=payload,
            prepared=prepared,
            answer=resolved,
        )
        yield format_sse_event(
            "done",
            {
                **resolved.model_dump(mode="json"),
                "cache_hit": False,
                "cache_similarity": None,
            },
        )

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers=headers,
    )


@router.post("/ask/agent", response_model=AgentAskResponse)
async def ask_question_agentic(
    request: Request,
    response: Response,
    payload: AgentAskRequest,
    db: Annotated[AsyncSession, Depends(get_db)],
    embedder: Annotated[Embeddings, Depends(get_embeddings)],
    llm: Annotated[BaseChatModel, Depends(get_llm)],
    cache: Annotated[SemanticCache, Depends(get_semantic_cache)],
) -> AgentAskResponse:
    """Answer a question via the Phase 5 LangGraph self-correcting Agentic RAG state machine.

    Graph nodes:
      `hybrid_retriever` -> `relevance_grader` -> (`grounded_generator` | `query_rewriter` | `abstain`)

    Integrates with the Redis semantic cache under a dedicated `agent` pipeline namespace so
    linear `/ask` and agentic `/ask/agent` answers never collide. Transient timeout abstentions
    are never cached.
    """
    started_at = time.perf_counter()
    settings: Settings = request.app.state.settings
    effective_max_retries = (
        settings.agent_max_retries if payload.max_retries is None else payload.max_retries
    )
    pipeline_tag = f"agent_r{effective_max_retries}"

    empty_scope = payload.document_ids is not None and not payload.document_ids
    cache_active = settings.semantic_cache_enabled and payload.use_cache and not empty_scope
    query_vector: list[float] | None = None
    corpus_version: int | None = None

    if cache_active:
        try:
            query_vector = await embed_query_text(
                embedder,
                payload.question,
                embedding_model=settings.embedding_model,
                query_prefix=settings.embedding_query_prefix,
            )
        except Exception as exc:
            if payload.search_mode == "fts":
                logger.warning("Query embedding failed during agent FTS cache lookup: %s", exc)
                cache_active = False
            else:
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail=f"Retrieval failed: {exc}",
                ) from exc

    if cache_active and query_vector is not None:
        try:
            corpus_version = await cache.current_corpus_version()
            cached_hit = await cache.lookup(
                query_embedding=query_vector,
                document_ids=payload.document_ids,
                top_k=payload.top_k,
                search_mode=payload.search_mode,
                embedding_model=settings.embedding_model,
                llm_model=settings.llm_cache_id,
                corpus_version=corpus_version,
                pipeline=pipeline_tag,
            )
            if cached_hit is not None:
                total_ms = round((time.perf_counter() - started_at) * 1000.0, 2)
                response.headers["X-Cache"] = "HIT"
                response.headers["X-Cache-Similarity"] = f"{cached_hit.similarity:.4f}"
                cached = cached_hit.response
                return AgentAskResponse(
                    answer=cached.answer,
                    grounded=cached.grounded,
                    citations=cached.citations,
                    agent_trace=AgentExecutionMetadata(
                        visited_nodes=["semantic_cache"],
                        step_latencies=[
                            AgentStepTelemetry(
                                node="semantic_cache",
                                attempt=0,
                                latency_ms=total_ms,
                                detail=f"semantic cache HIT (similarity={cached_hit.similarity:.4f})",
                            )
                        ],
                        attempts=0,
                        rewrites_performed=0,
                        queries_tried=[payload.question],
                        abstained=not cached.grounded,
                        abstain_reason=None if cached.grounded else "cached_abstention",
                        total_latency_ms=total_ms,
                    ),
                )
        except Exception as exc:
            logger.warning("Agent semantic cache lookup failed (failing open): %s", exc)
            corpus_version = None

    cache_status: CacheStatus = "MISS" if (cache_active and corpus_version is not None) else "BYPASS"
    response.headers["X-Cache"] = cache_status

    try:
        agent_result = await run_agent_rag(
            db=db,
            embedder=embedder,
            llm=llm,
            settings=settings,
            question=payload.question,
            top_k=payload.top_k,
            document_ids=payload.document_ids,
            search_mode=payload.search_mode,
            max_retries=effective_max_retries,
            initial_query_vector=query_vector,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Agentic RAG execution failed: {exc}",
        ) from exc

    # Never cache transient timeout fallbacks — only cache completed graph outcomes.
    if (
        cache_status == "MISS"
        and query_vector is not None
        and corpus_version is not None
        and agent_result.agent_trace.abstain_reason != "timeout_exceeded"
    ):
        try:
            await cache.store(
                question=payload.question,
                query_embedding=query_vector,
                response=AskResponse(
                    answer=agent_result.answer,
                    grounded=agent_result.grounded,
                    citations=agent_result.citations,
                ),
                document_ids=payload.document_ids,
                top_k=payload.top_k,
                search_mode=payload.search_mode,
                embedding_model=settings.embedding_model,
                llm_model=settings.llm_cache_id,
                corpus_version=corpus_version,
                pipeline=pipeline_tag,
            )
        except Exception as exc:
            logger.warning("Agent semantic cache store failed (ignored): %s", exc)

    return agent_result
