"""FastAPI application factory and entrypoint.

Wires together configuration, logging, exception handling, and the versioned
API router. Run locally with::

    uvicorn app.main:app --reload
"""

from fastapi import FastAPI

from app.api.router import api_router
from app.config import get_settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import get_logger, setup_logging


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    settings = get_settings()
    setup_logging(settings.log_level)
    logger = get_logger(__name__)

    app = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        debug=settings.app_debug,
    )

    register_exception_handlers(app)
    app.include_router(api_router, prefix=settings.api_v1_prefix)

    logger.info("%s application initialized (env=%s)", settings.app_name, settings.app_env)
    return app


app = create_app()
