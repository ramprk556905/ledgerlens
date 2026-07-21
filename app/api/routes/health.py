"""Health-check endpoints.

Provides a lightweight liveness probe that performs no I/O, a readiness probe
that verifies the database, upload directory, pgvector, and provider
configuration (without any external network call), and a legacy ``/health``
alias for backward compatibility. Health endpoints are public (never protected
by authentication) so orchestrators can probe them.
"""

from fastapi import APIRouter, Depends, Response, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings, get_settings
from app.database.session import get_session
from app.schemas.health import HealthResponse, LivenessResponse, ReadinessResponse
from app.services.health_service import HealthService

router = APIRouter(prefix="/health", tags=["health"])


@router.get("", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Return the service liveness status (legacy alias)."""
    return HealthResponse(status="healthy")


@router.get("/live", response_model=LivenessResponse)
async def liveness(settings: Settings = Depends(get_settings)) -> LivenessResponse:
    """Return liveness without touching the database or any provider."""
    return LivenessResponse(status="alive", version=settings.app_version)


@router.get("/ready", response_model=ReadinessResponse)
async def readiness(
    response: Response,
    session: AsyncSession = Depends(get_session),
    settings: Settings = Depends(get_settings),
) -> ReadinessResponse:
    """Return readiness, or ``503`` when a required dependency is unavailable."""
    ready, checks = await HealthService(session, settings).readiness()
    if not ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return ReadinessResponse(status="ready" if ready else "not_ready", checks=checks)
