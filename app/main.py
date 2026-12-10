"""FastAPI application entrypoint and resource lifespan management.

Using an `app` factory (`create_app`) plus FastAPI's `lifespan` context manager is the
recommended production pattern:
  - Resources (DB connection pool, Redis client, ARQ job queue, embeddings client) are
    initialized on startup and cleanly closed on shutdown.
  - Tests can construct isolated app instances with custom `Settings` without mutating
    process-wide globals.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.api.routes import chat, documents, health, ui
from app.core.config import Settings, get_settings
from app.core.database import create_engine, create_session_factory
from app.core.providers import create_embeddings
from app.core.redis import ArqJobQueue, create_redis_client


def create_app(settings: Settings | None = None) -> FastAPI:
    """Construct and configure the FastAPI application."""
    resolved_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Startup: wire shared connection pools and clients onto `app.state`.
        engine = create_engine(resolved_settings.database_url)
        redis = create_redis_client(resolved_settings.redis_url)
        job_queue = ArqJobQueue(resolved_settings.redis_url)

        app.state.settings = resolved_settings
        app.state.engine = engine
        app.state.session_factory = create_session_factory(engine)
        app.state.redis = redis
        app.state.job_queue = job_queue
        app.state.embeddings = create_embeddings(resolved_settings)
        app.state.llm = None  # created lazily on first /ask so /health works without GOOGLE_API_KEY

        try:
            yield
        finally:
            # Shutdown: always release network sockets and connection pools cleanly.
            await job_queue.aclose()
            await redis.aclose()
            await engine.dispose()

    app = FastAPI(
        title="RAG Knowledge Base API",
        description="Incremental RAG & Agentic RAG platform (Phase 5: Agentic RAG with LangGraph).",
        version="0.5.0",
        lifespan=lifespan,
    )

    app.include_router(health.router)
    app.include_router(documents.router)
    app.include_router(chat.router)
    app.include_router(ui.router)

    static_dir = Path(__file__).resolve().parent / "static"
    if static_dir.is_dir():
        app.mount("/static", StaticFiles(directory=static_dir), name="static")

    return app


app = create_app()
