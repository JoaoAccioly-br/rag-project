"""Lightweight Inspector Web UI routes (`/`, `/ui`, `/ui/info`).

Serves a zero-build single-page developer workbench from `app/static/` directly inside
FastAPI so users can test async uploads, SSE token streaming, semantic caching, citations,
and LangGraph execution traces without running a separate frontend container.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, RedirectResponse
from pydantic import BaseModel

from app.core.config import Settings

STATIC_DIR = Path(__file__).resolve().parents[2] / "static"

router = APIRouter(tags=["ui"])


class RuntimeInfoResponse(BaseModel):
    """Non-secret runtime metadata displayed in the Inspector UI header."""

    llm_provider: str
    llm_model: str
    embedding_model: str
    agent_max_retries: int
    max_upload_mb: int
    semantic_cache_enabled: bool


@router.get("/", include_in_schema=False)
async def root_redirect() -> RedirectResponse:
    """Redirect bare root requests to the RAG Inspector UI."""
    return RedirectResponse(url="/ui")


@router.get("/ui", include_in_schema=False)
async def serve_inspector_ui() -> FileResponse:
    """Serve the RAG & Agentic RAG Inspector single-page workbench."""
    return FileResponse(STATIC_DIR / "index.html", media_type="text/html")


@router.get("/ui/info", response_model=RuntimeInfoResponse, include_in_schema=False)
async def get_runtime_info(request: Request) -> RuntimeInfoResponse:
    """Expose non-secret model and capability settings for the UI header."""
    settings: Settings = request.app.state.settings
    return RuntimeInfoResponse(
        llm_provider=settings.llm_provider,
        llm_model=settings.llm_model,
        embedding_model=settings.embedding_model,
        agent_max_retries=settings.agent_max_retries,
        max_upload_mb=settings.max_upload_mb,
        semantic_cache_enabled=settings.semantic_cache_enabled,
    )
