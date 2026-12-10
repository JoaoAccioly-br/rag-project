# Multi-stage production Dockerfile for the FastAPI API, Alembic migrations, and ARQ worker.
#
# Stage 1 (`builder`): installs exact locked runtime dependencies from `uv.lock` into
# `/app/.venv` using `uv` (no dev tools like pytest/ruff in the final image).
# Stage 2 (`runtime`): minimal `python:3.12-slim-bookworm` image running as a non-root user.

FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS builder

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# Install dependencies first in a separate layer for fast Docker cache reuse.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project


FROM python:3.12-slim-bookworm AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Create a dedicated non-root user and prepare the shared upload storage directory.
RUN groupadd --gid 1000 appuser \
    && useradd --uid 1000 --gid 1000 --shell /usr/sbin/nologin --create-home appuser \
    && mkdir -p /app/storage

# Copy only the locked runtime virtualenv and application code needed at runtime.
COPY --from=builder --chown=appuser:appuser /app/.venv /app/.venv
COPY --chown=appuser:appuser alembic.ini ./
COPY --chown=appuser:appuser alembic ./alembic
COPY --chown=appuser:appuser app ./app

RUN chown appuser:appuser /app/storage

USER appuser

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
