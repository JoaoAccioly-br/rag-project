"""Pydantic v2 request and response schemas (the public HTTP contract).

Keeping Pydantic schemas separate from SQLAlchemy ORM models (`app/models/db.py`) ensures
that internal database columns (like local disk `file_path` or raw 768-float embeddings)
never accidentally leak into API responses.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.models.db import DocumentStatus

SearchMode = Literal["hybrid", "vector", "fts"]


class HealthResponse(BaseModel):
    """Returned by `GET /health` with individual dependency probe statuses."""

    status: Literal["ok", "degraded"]
    postgres: Literal["ok", "error"]
    redis: Literal["ok", "error"]
    details: dict[str, str] = Field(default_factory=dict)


class DocumentResponse(BaseModel):
    """Public representation of an uploaded document."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    filename: str
    file_hash: str
    status: DocumentStatus
    chunk_count: int | None = None
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime


class DocumentStatusResponse(BaseModel):
    """Polling response for `GET /documents/{id}/status` during async ingestion."""

    id: uuid.UUID
    filename: str
    status: DocumentStatus
    chunk_count: int
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime


class DocumentListResponse(BaseModel):
    """Paginated-ready wrapper for `GET /documents`."""

    items: list[DocumentResponse]
    total: int


class AskRequest(BaseModel):
    """Payload for `POST /ask` and `POST /ask/stream`."""

    question: str = Field(..., min_length=1, max_length=2000, description="Natural-language question")
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of top-ranked chunks to pass as LLM context",
    )
    document_ids: list[uuid.UUID] | None = Field(
        default=None,
        description="Optional list of document IDs to scope retrieval; omit to search all READY documents",
    )
    search_mode: SearchMode = Field(
        default="hybrid",
        description="Retrieval strategy: 'hybrid' (RRF of vector + FTS), 'vector', or 'fts'",
    )
    use_cache: bool = Field(
        default=True,
        description="Check/populate the Redis semantic cache (set false to force fresh generation)",
    )

    @field_validator("question")
    @classmethod
    def strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("question must not be blank")
        return cleaned


class Citation(BaseModel):
    """Exact source reference corresponding to `[index]` inside the generated answer."""

    index: int = Field(..., ge=1, description="1-based citation number matching [n] in the answer")
    document_id: uuid.UUID
    filename: str
    page: int | None = Field(default=None, description="1-based PDF page number, or null for Markdown")
    chunk_index: int = Field(..., ge=0)
    score: float = Field(
        ...,
        description="Primary ranking score (RRF in hybrid, cosine similarity in vector, ts_rank_cd in fts)",
    )
    vector_score: float | None = Field(
        default=None,
        description="Cosine similarity in [-1, 1] from pgvector, if vector search matched this chunk",
    )
    fts_score: float | None = Field(
        default=None,
        description="Lexical rank from PostgreSQL FTS (ts_rank_cd), if full-text search matched this chunk",
    )
    excerpt: str = Field(..., description="Short preview of the retrieved passage")


class AskResponse(BaseModel):
    """Grounded answer plus the exact cited passages used to generate it."""

    answer: str
    grounded: bool = Field(
        ...,
        description="True if the answer is backed by cited passages; False when abstaining with fallback",
    )
    citations: list[Citation]


class AgentAskRequest(AskRequest):
    """Payload for `POST /ask/agent` (Phase 5: LangGraph Agentic RAG with optional retry override)."""

    max_retries: int | None = Field(
        default=None,
        ge=0,
        le=5,
        description="Optional override for max query-rewrite retries (defaults to AGENT_MAX_RETRIES)",
    )


class AgentStepTelemetry(BaseModel):
    """Execution timing and diagnostic note for a single LangGraph node invocation."""

    node: str = Field(..., description="LangGraph node name")
    attempt: int = Field(..., ge=0, description="1-based retrieval attempt number (0 for cache/guardrail)")
    latency_ms: float = Field(..., ge=0.0, description="Wall-clock duration of this node in milliseconds")
    detail: str | None = Field(default=None, description="Optional diagnostic summary for observability")


class AgentExecutionMetadata(BaseModel):
    """Structured telemetry describing the LangGraph execution path and guardrails."""

    visited_nodes: list[str] = Field(
        default_factory=list,
        description="Ordered sequence of graph nodes executed during this request",
    )
    step_latencies: list[AgentStepTelemetry] = Field(
        default_factory=list,
        description="Per-node latency measurements and diagnostic notes",
    )
    attempts: int = Field(..., ge=0, description="Number of hybrid retrieval attempts executed")
    rewrites_performed: int = Field(..., ge=0, description="Number of query rewrites performed")
    queries_tried: list[str] = Field(
        default_factory=list,
        description="Original question followed by each rewritten search query attempted",
    )
    abstained: bool = Field(
        ...,
        description="True when the agent explicitly abstained (no evidence, retries exhausted, or timeout)",
    )
    abstain_reason: str | None = Field(
        default=None,
        description="Machine-readable abstention reason when `abstained` is true",
    )
    total_latency_ms: float = Field(..., ge=0.0, description="Total end-to-end agent execution time (ms)")


class AgentAskResponse(AskResponse):
    """Grounded answer plus citations and full LangGraph execution telemetry (`POST /ask/agent`)."""

    agent_trace: AgentExecutionMetadata
