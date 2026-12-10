"""Infrastructure readiness probe (`GET /health`).

Returns HTTP 200 when both PostgreSQL and Redis respond, or HTTP 503 (`degraded`) when
either dependency is unreachable. Orchestrators (Docker, Kubernetes, load balancers) use
this status code to decide whether to route traffic to an instance.
"""

from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Response, status
from redis.asyncio import Redis
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import get_db
from app.core.redis import get_redis
from app.models.schemas import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health_check(
    response: Response,
    db: Annotated[AsyncSession, Depends(get_db)],
    redis: Annotated[Redis, Depends(get_redis)],
) -> HealthResponse:
    """Verify connectivity to PostgreSQL and Redis."""
    details: dict[str, str] = {}

    postgres_status: Literal["ok", "error"] = "ok"
    try:
        await db.execute(text("SELECT 1"))
    except Exception as exc:
        postgres_status = "error"
        details["postgres"] = str(exc)

    redis_status: Literal["ok", "error"] = "ok"
    try:
        pong = await redis.ping()
        if not pong:
            redis_status = "error"
            details["redis"] = "PING returned falsy response"
    except Exception as exc:
        redis_status = "error"
        details["redis"] = str(exc)

    overall: Literal["ok", "degraded"] = (
        "ok" if postgres_status == "ok" and redis_status == "ok" else "degraded"
    )
    if overall != "ok":
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    return HealthResponse(
        status=overall,
        postgres=postgres_status,
        redis=redis_status,
        details=details,
    )
