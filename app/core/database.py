"""Async PostgreSQL connection management with SQLAlchemy 2.0 + psycopg v3.

Key production lessons demonstrated here:
  - `pool_pre_ping=True`: tests idle connections before handing them to a request,
    preventing `OperationalError` if Postgres restarts or closes an idle socket.
  - `expire_on_commit=False`: REQUIRED in async SQLAlchemy. By default, SQLAlchemy
    expires attributes after `commit()` so reading `doc.id` triggers a hidden
    synchronous SELECT — which crashes in asyncio with `MissingGreenlet`.
  - Lifecycle on `app.state`: instead of creating a global engine at import time, we
    create and dispose of the engine inside FastAPI's `lifespan`. This prevents
    cross-event-loop bugs in async tests and ensures clean shutdowns.
"""

from __future__ import annotations

from collections.abc import AsyncIterator

from fastapi import Request
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    """Shared declarative base for all SQLAlchemy ORM models (and Alembic autogenerate)."""


def create_engine(database_url: str) -> AsyncEngine:
    """Create an async SQLAlchemy engine configured for connection health."""
    return create_async_engine(
        database_url,
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=10,
    )


def create_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    """Build a session factory bound to the given engine."""
    return async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )


async def get_db(request: Request) -> AsyncIterator[AsyncSession]:
    """FastAPI dependency that yields one AsyncSession per HTTP request."""
    session_factory: async_sessionmaker[AsyncSession] = request.app.state.session_factory
    async with session_factory() as session:
        yield session
