"""Health-check endpoint.

Kept intentionally dependency-free so it can act as a lightweight liveness
probe that does not require external services to be available.
"""

from fastapi import APIRouter

from app.schemas.health import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Return the service liveness status."""
    return HealthResponse(status="healthy")
