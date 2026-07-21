"""Central API v1 router.

Aggregates all route modules under a single router that is mounted with the
``/api/v1`` prefix in :mod:`app.main`. The document, search, and question
routers require a valid API key when authentication is enabled; the health
router is always public so orchestrators can probe liveness and readiness.
"""

from fastapi import APIRouter, Depends

from app.api.routes import documents, health, questions, search
from app.security.api_key import require_api_key

api_router = APIRouter()
api_router.include_router(health.router)

_protected = [Depends(require_api_key)]
api_router.include_router(documents.router, dependencies=_protected)
api_router.include_router(search.router, dependencies=_protected)
api_router.include_router(questions.router, dependencies=_protected)
