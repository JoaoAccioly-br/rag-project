"""Alembic migration environment.

Why `psycopg` v3 shines here:
  Our app uses `postgresql+psycopg://...` asynchronously via `AsyncEngine`, and Alembic
  uses the exact same URL synchronously here via `create_engine` — no need to install a
  second driver like `psycopg2` just for migrations (unlike `asyncpg`).
"""

from __future__ import annotations

from logging.config import fileConfig

from sqlalchemy import create_engine, pool

from alembic import context
from app.core.config import get_settings
from app.core.database import Base

# Import ORM models so their tables register on `Base.metadata` for autogenerate.
from app.models import db as _models  # noqa: F401

config = context.config
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def get_database_url() -> str:
    """Resolve DATABASE_URL from app Settings (which reads `.env` and env vars)."""
    return get_settings().database_url


def run_migrations_offline() -> None:
    """Emit SQL scripts without connecting to the database (`alembic upgrade head --sql`)."""
    context.configure(
        url=get_database_url(),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations directly against the configured PostgreSQL database."""
    connectable = create_engine(get_database_url(), poolclass=pool.NullPool)
    with connectable.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
