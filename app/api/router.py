"""Central API v1 router.

Aggregates all route modules under a single router that is mounted with the
``/api/v1`` prefix in :mod:`app.main`.
"""

from fastapi import APIRouter

from app.api.routes import documents, health, questions, search

api_router = APIRouter()
api_router.include_router(health.router)
api_router.include_router(documents.router)
api_router.include_router(search.router)
api_router.include_router(questions.router)
