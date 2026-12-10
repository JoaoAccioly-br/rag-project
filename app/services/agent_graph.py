"""LangGraph Agentic RAG state machine with self-correcting retrieval & guardrails (Phase 5).

Graph topology:
    START
      │
      ▼
    hybrid_retriever ◄───────────────────┐
      │                                  │
      ▼                                  │
    relevance_grader                     │
      ├── relevant chunks found ──► grounded_generator ──► END
      ├── low relevance & retries < max_retries ──► query_rewriter ─┘
      └── low relevance & retries >= max_retries ──► abstain ──► END

Why an explicit LangGraph state machine instead of an open-ended tool-calling loop?
  1. Predictable control flow: every state transition is visible, unit-testable, and
     bounded by `max_retries` (default 2) plus a wall-clock `timeout_seconds` guardrail.
  2. Cost efficiency: clear questions succeed on attempt 1 without paying for a rewrite
     LLM call; empty retrievals skip the LLM relevance grader entirely.
  3. Anti-hallucination defense in depth: `relevance_grader` filters out noisy passages
     before generation, `grounded_generator` reuses Phase 2's structured-output guardrails,
     and exhausted/timed-out runs route to deterministic `abstain` instead of guessing.
  4. Full observability: every node records wall-clock latency, query rewrites, and
     visited-node telemetry returned in `AgentAskResponse.agent_trace` and logged cleanly.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import Sequence
from typing import Literal, TypedDict

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.models.schemas import (
    AgentAskResponse,
    AgentExecutionMetadata,
    AgentStepTelemetry,
    AskResponse,
    SearchMode,
)
from app.services.rag_chain import FALLBACK_ANSWER, format_context, generate_answer
from app.services.retrieval import RetrievedChunk, retrieve_chunks

logger = logging.getLogger(__name__)

RouteDecision = Literal["grounded_generator", "query_rewriter", "abstain"]


class RelevanceGrade(BaseModel):
    """Structured output schema used by `relevance_grader` to judge retrieved passages."""

    relevant: bool = Field(
        description=(
            "True ONLY if at least one numbered passage contains concrete factual evidence "
            "that directly helps answer the user's original question; otherwise False."
        )
    )
    relevant_indices: list[int] = Field(
        default_factory=list,
        description=(
            "1-based passage numbers from Context that contain relevant evidence. "
            "Must be empty when `relevant` is False."
        ),
    )
    reason: str = Field(
        default="",
        description=(
            "Short diagnostic explanation of what evidence was found or what specific "
            "information is still missing (used to guide query rewriting if needed)."
        ),
    )


class RewrittenQuery(BaseModel):
    """Structured output schema used by `query_rewriter` to sharpen search recall."""

    rewritten_query: str = Field(
        description=(
            "A concise, search-optimized rewrite of the user's question that adds relevant "
            "technical terms, synonyms, or error/part terminology without inventing facts."
        )
    )
    rationale: str = Field(
        default="",
        description="Brief note explaining how this rewrite differs from previous attempts.",
    )


GRADE_SYSTEM_PROMPT = """You are a strict retrieval relevance grader for a grounded RAG system.
Evaluate whether the numbered context passages contain enough factual evidence to answer the
user's ORIGINAL question.

Rules:
- Set `relevant = true` ONLY when one or more passages directly contain facts answering the
  question, and list ONLY those 1-based passage numbers in `relevant_indices`.
- If the passages are off-topic, too vague, or only share superficial keywords without
  actually answering the question, set `relevant = false`, `relevant_indices = []`, and
  explain briefly in `reason` what information is missing.
- Never assume facts that are not written in the passages.

Context:
{context}"""

GRADE_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", GRADE_SYSTEM_PROMPT),
        ("human", "Original question: {question}"),
    ]
)

REWRITE_SYSTEM_PROMPT = """You are a search query optimizer for a hybrid RAG retriever
(PostgreSQL pgvector semantic search + Full-Text Search).

Previous search attempts did not retrieve passages with enough evidence to answer the user's
question. Rewrite the query to maximize retrieval recall:
- Preserve the user's exact intent and any product names, error codes, or SKUs mentioned.
- Expand ambiguous or colloquial phrasing into clear technical/manual search terms.
- Do NOT repeat a query that was already tried.
- Output a single concise search query (no quotes or bullet points)."""

REWRITE_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", REWRITE_SYSTEM_PROMPT),
        (
            "human",
            "Original question: {question}\n"
            "Previous queries tried: {previous_queries}\n"
            "Grader feedback on what was missing: {feedback}",
        ),
    ]
)


class AgentGraphState(TypedDict, total=False):
    """Explicit state carried across all nodes of the LangGraph Agentic RAG workflow."""

    question: str
    current_query: str
    queries_tried: list[str]
    retrieved_chunks: list[RetrievedChunk]
    relevant_chunks: list[RetrievedChunk]
    any_chunks_ever_retrieved: bool
    is_relevant: bool
    grade_reason: str
    retries: int
    max_retries: int
    visited_nodes: list[str]
    step_latencies: list[AgentStepTelemetry]
    response: AskResponse
    abstained: bool
    abstain_reason: str | None


def validate_relevant_indices(indices: Sequence[int], chunk_count: int) -> list[int]:
    """Keep only deduplicated, in-range 1-based passage indices in original order."""
    valid: list[int] = []
    seen: set[int] = set()
    for idx in indices:
        if 1 <= idx <= chunk_count and idx not in seen:
            seen.add(idx)
            valid.append(idx)
    return valid


def route_after_grading(state: AgentGraphState) -> RouteDecision:
    """Conditional edge deciding whether to generate, rewrite & retry, or abstain."""
    if state.get("is_relevant") and state.get("relevant_chunks"):
        return "grounded_generator"

    retries = int(state.get("retries", 0))
    max_retries = int(state.get("max_retries", 0))
    if retries < max_retries:
        return "query_rewriter"
    return "abstain"


def build_agent_graph(
    *,
    db: AsyncSession,
    embedder: Embeddings,
    llm: BaseChatModel,
    settings: Settings,
    top_k: int = 5,
    document_ids: Sequence[uuid.UUID] | None = None,
    search_mode: SearchMode = "hybrid",
    initial_query_vector: Sequence[float] | None = None,
    telemetry_sink: list[AgentStepTelemetry] | None = None,
    queries_sink: list[str] | None = None,
) -> CompiledStateGraph:
    """Construct and compile the Phase 5 LangGraph Agentic RAG state machine."""
    grade_chain = GRADE_PROMPT | llm.with_structured_output(RelevanceGrade)
    rewrite_chain = REWRITE_PROMPT | llm.with_structured_output(RewrittenQuery)

    def _record_step(
        state: AgentGraphState,
        *,
        node: str,
        attempt: int,
        started_at: float,
        detail: str | None = None,
    ) -> tuple[list[str], list[AgentStepTelemetry]]:
        step = AgentStepTelemetry(
            node=node,
            attempt=attempt,
            latency_ms=round((time.perf_counter() - started_at) * 1000.0, 2),
            detail=detail,
        )
        if telemetry_sink is not None:
            telemetry_sink.append(step)
        visited = [*state.get("visited_nodes", []), node]
        latencies = [*state.get("step_latencies", []), step]
        return visited, latencies

    async def hybrid_retriever(state: AgentGraphState) -> AgentGraphState:
        started_at = time.perf_counter()
        retries = int(state.get("retries", 0))
        attempt = retries + 1
        query = state["current_query"]

        # Reuse pre-computed query embedding on attempt 1 (e.g. from semantic cache lookup)
        # so we never double-call Ollama for the original question.
        cached_vec = initial_query_vector if retries == 0 else None
        chunks = await retrieve_chunks(
            db=db,
            embedder=embedder,
            question=query,
            top_k=top_k,
            document_ids=document_ids,
            search_mode=search_mode,
            rrf_k=settings.rrf_k,
            embedding_model=settings.embedding_model,
            query_prefix=settings.embedding_query_prefix,
            query_vector=cached_vec,
        )

        queries_tried = [*state.get("queries_tried", []), query]
        if queries_sink is not None:
            queries_sink.append(query)

        visited, latencies = _record_step(
            state,
            node="hybrid_retriever",
            attempt=attempt,
            started_at=started_at,
            detail=f"retrieved {len(chunks)} chunks (mode={search_mode})",
        )
        return {
            "retrieved_chunks": chunks,
            "any_chunks_ever_retrieved": bool(state.get("any_chunks_ever_retrieved", False) or chunks),
            "queries_tried": queries_tried,
            "visited_nodes": visited,
            "step_latencies": latencies,
        }

    async def relevance_grader(state: AgentGraphState) -> AgentGraphState:
        started_at = time.perf_counter()
        attempt = int(state.get("retries", 0)) + 1
        chunks = state.get("retrieved_chunks", [])

        # Fast path: zero chunks -> skip paying an LLM grading call.
        if not chunks:
            reason = "No chunks retrieved for query."
            visited, latencies = _record_step(
                state,
                node="relevance_grader",
                attempt=attempt,
                started_at=started_at,
                detail="relevant=False (0 chunks retrieved; skipped LLM call)",
            )
            return {
                "is_relevant": False,
                "relevant_chunks": [],
                "grade_reason": reason,
                "visited_nodes": visited,
                "step_latencies": latencies,
            }

        raw_grade = await grade_chain.ainvoke(
            {
                "context": format_context(chunks),
                "question": state["question"],
            }
        )
        grade = (
            raw_grade
            if isinstance(raw_grade, RelevanceGrade)
            else RelevanceGrade.model_validate(raw_grade)
        )

        valid_indices = validate_relevant_indices(grade.relevant_indices, len(chunks))
        # Deterministic guardrail: `relevant=True` with zero valid passage indices is rejected.
        is_relevant = bool(grade.relevant and valid_indices)
        relevant_chunks = [chunks[idx - 1] for idx in valid_indices] if is_relevant else []
        reason = grade.reason.strip() or (
            "Relevant evidence confirmed."
            if is_relevant
            else "Retrieved passages did not contain valid supporting evidence."
        )

        visited, latencies = _record_step(
            state,
            node="relevance_grader",
            attempt=attempt,
            started_at=started_at,
            detail=f"relevant={is_relevant} ({len(relevant_chunks)}/{len(chunks)} passages kept)",
        )
        return {
            "is_relevant": is_relevant,
            "relevant_chunks": relevant_chunks,
            "grade_reason": reason,
            "visited_nodes": visited,
            "step_latencies": latencies,
        }

    async def query_rewriter(state: AgentGraphState) -> AgentGraphState:
        started_at = time.perf_counter()
        next_retries = int(state.get("retries", 0)) + 1
        previous_queries = state.get("queries_tried", [state["question"]])

        raw_rewrite = await rewrite_chain.ainvoke(
            {
                "question": state["question"],
                "previous_queries": " | ".join(previous_queries),
                "feedback": state.get("grade_reason", "Low retrieval relevance."),
            }
        )
        rewritten = (
            raw_rewrite
            if isinstance(raw_rewrite, RewrittenQuery)
            else RewrittenQuery.model_validate(raw_rewrite)
        )
        cleaned_query = rewritten.rewritten_query.strip() or state["current_query"]

        visited, latencies = _record_step(
            state,
            node="query_rewriter",
            attempt=next_retries,
            started_at=started_at,
            detail=rewritten.rationale.strip() or f"rewrote query -> '{cleaned_query[:80]}'",
        )
        return {
            "current_query": cleaned_query,
            "retries": next_retries,
            "visited_nodes": visited,
            "step_latencies": latencies,
        }

    async def grounded_generator(state: AgentGraphState) -> AgentGraphState:
        started_at = time.perf_counter()
        attempt = int(state.get("retries", 0)) + 1
        validated_chunks = state.get("relevant_chunks", [])

        answer = await generate_answer(
            llm=llm,
            question=state["question"],
            chunks=validated_chunks,
        )
        abstained = not answer.grounded
        abstain_reason = "generator_abstained" if abstained else None

        visited, latencies = _record_step(
            state,
            node="grounded_generator",
            attempt=attempt,
            started_at=started_at,
            detail=f"grounded={answer.grounded} ({len(answer.citations)} citations)",
        )
        return {
            "response": answer,
            "abstained": abstained,
            "abstain_reason": abstain_reason,
            "visited_nodes": visited,
            "step_latencies": latencies,
        }

    async def abstain(state: AgentGraphState) -> AgentGraphState:
        started_at = time.perf_counter()
        attempt = int(state.get("retries", 0)) + 1
        reason = (
            "max_retries_exhausted"
            if state.get("any_chunks_ever_retrieved", False)
            else "no_chunks_found"
        )

        visited, latencies = _record_step(
            state,
            node="abstain",
            attempt=attempt,
            started_at=started_at,
            detail=f"explicit abstention ({reason})",
        )
        return {
            "response": AskResponse(answer=FALLBACK_ANSWER, grounded=False, citations=[]),
            "abstained": True,
            "abstain_reason": reason,
            "visited_nodes": visited,
            "step_latencies": latencies,
        }

    graph = StateGraph(AgentGraphState)
    graph.add_node("hybrid_retriever", hybrid_retriever)
    graph.add_node("relevance_grader", relevance_grader)
    graph.add_node("query_rewriter", query_rewriter)
    graph.add_node("grounded_generator", grounded_generator)
    graph.add_node("abstain", abstain)

    graph.add_edge(START, "hybrid_retriever")
    graph.add_edge("hybrid_retriever", "relevance_grader")
    graph.add_conditional_edges(
        "relevance_grader",
        route_after_grading,
        {
            "grounded_generator": "grounded_generator",
            "query_rewriter": "query_rewriter",
            "abstain": "abstain",
        },
    )
    graph.add_edge("query_rewriter", "hybrid_retriever")
    graph.add_edge("grounded_generator", END)
    graph.add_edge("abstain", END)

    return graph.compile()


async def run_agent_rag(
    *,
    db: AsyncSession,
    embedder: Embeddings,
    llm: BaseChatModel,
    settings: Settings,
    question: str,
    top_k: int = 5,
    document_ids: Sequence[uuid.UUID] | None = None,
    search_mode: SearchMode = "hybrid",
    max_retries: int | None = None,
    timeout_seconds: float | None = None,
    initial_query_vector: Sequence[float] | None = None,
) -> AgentAskResponse:
    """Execute the LangGraph Agentic RAG pipeline with retry + timeout guardrails and telemetry."""
    total_start = time.perf_counter()
    effective_max_retries = settings.agent_max_retries if max_retries is None else max_retries
    effective_timeout = (
        settings.agent_timeout_seconds if timeout_seconds is None else timeout_seconds
    )

    # Short-circuit explicit empty `document_ids: []` without burning any LLM or DB calls.
    if document_ids is not None and not document_ids:
        total_ms = round((time.perf_counter() - total_start) * 1000.0, 2)
        trace = AgentExecutionMetadata(
            visited_nodes=["abstain"],
            step_latencies=[
                AgentStepTelemetry(
                    node="abstain",
                    attempt=0,
                    latency_ms=total_ms,
                    detail="explicit abstention (empty_document_scope)",
                )
            ],
            attempts=0,
            rewrites_performed=0,
            queries_tried=[],
            abstained=True,
            abstain_reason="empty_document_scope",
            total_latency_ms=total_ms,
        )
        return AgentAskResponse(
            answer=FALLBACK_ANSWER,
            grounded=False,
            citations=[],
            agent_trace=trace,
        )

    telemetry_sink: list[AgentStepTelemetry] = []
    queries_sink: list[str] = []
    compiled = build_agent_graph(
        db=db,
        embedder=embedder,
        llm=llm,
        settings=settings,
        top_k=top_k,
        document_ids=document_ids,
        search_mode=search_mode,
        initial_query_vector=initial_query_vector,
        telemetry_sink=telemetry_sink,
        queries_sink=queries_sink,
    )

    initial_state: AgentGraphState = {
        "question": question,
        "current_query": question,
        "queries_tried": [],
        "retrieved_chunks": [],
        "relevant_chunks": [],
        "any_chunks_ever_retrieved": False,
        "is_relevant": False,
        "grade_reason": "",
        "retries": 0,
        "max_retries": effective_max_retries,
        "visited_nodes": [],
        "step_latencies": [],
        "abstained": False,
        "abstain_reason": None,
    }
    recursion_limit = max(15, (effective_max_retries + 2) * 4)

    try:
        final_state = await asyncio.wait_for(
            compiled.ainvoke(initial_state, config={"recursion_limit": recursion_limit}),
            timeout=effective_timeout,
        )
    except TimeoutError:
        total_ms = round((time.perf_counter() - total_start) * 1000.0, 2)
        visited = [step.node for step in telemetry_sink]
        attempts = sum(1 for step in telemetry_sink if step.node == "hybrid_retriever")
        rewrites = sum(1 for step in telemetry_sink if step.node == "query_rewriter")
        logger.warning(
            "Agentic RAG timed out after %.1fms (limit=%.1fs, visited=%s, attempts=%d, rewrites=%d)",
            total_ms,
            effective_timeout,
            visited,
            attempts,
            rewrites,
        )
        trace = AgentExecutionMetadata(
            visited_nodes=[*visited, "abstain"],
            step_latencies=[
                *telemetry_sink,
                AgentStepTelemetry(
                    node="abstain",
                    attempt=attempts,
                    latency_ms=0.0,
                    detail=f"timeout_exceeded ({effective_timeout:.1f}s limit)",
                ),
            ],
            attempts=attempts,
            rewrites_performed=rewrites,
            queries_tried=list(queries_sink),
            abstained=True,
            abstain_reason="timeout_exceeded",
            total_latency_ms=total_ms,
        )
        return AgentAskResponse(
            answer=FALLBACK_ANSWER,
            grounded=False,
            citations=[],
            agent_trace=trace,
        )

    total_ms = round((time.perf_counter() - total_start) * 1000.0, 2)
    response: AskResponse = final_state.get(
        "response",
        AskResponse(answer=FALLBACK_ANSWER, grounded=False, citations=[]),
    )
    visited_nodes = list(final_state.get("visited_nodes", []))
    step_latencies = list(final_state.get("step_latencies", []))
    queries_tried = list(final_state.get("queries_tried", []))
    attempts = sum(1 for node in visited_nodes if node == "hybrid_retriever")
    rewrites = sum(1 for node in visited_nodes if node == "query_rewriter")
    abstained = bool(final_state.get("abstained", not response.grounded))
    abstain_reason = final_state.get("abstain_reason")

    trace = AgentExecutionMetadata(
        visited_nodes=visited_nodes,
        step_latencies=step_latencies,
        attempts=attempts,
        rewrites_performed=rewrites,
        queries_tried=queries_tried,
        abstained=abstained,
        abstain_reason=abstain_reason,
        total_latency_ms=total_ms,
    )
    logger.info(
        "Agentic RAG completed: grounded=%s abstained=%s attempts=%d rewrites=%d "
        "visited=%s total_ms=%.1f",
        response.grounded,
        abstained,
        attempts,
        rewrites,
        visited_nodes,
        total_ms,
    )
    return AgentAskResponse(
        answer=response.answer,
        grounded=response.grounded,
        citations=response.citations,
        agent_trace=trace,
    )
