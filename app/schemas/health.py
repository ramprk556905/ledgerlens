"""Schemas for the health-check endpoints."""

from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Response model for the legacy ``/health`` liveness alias."""

    status: str


class LivenessResponse(BaseModel):
    """Response model for the liveness probe."""

    status: str
    version: str


class ReadinessResponse(BaseModel):
    """Response model for the readiness probe."""

    status: str
    checks: dict[str, str]
