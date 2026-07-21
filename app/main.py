"""FastAPI application factory and entrypoint.

Wires together configuration, logging, exception handling, security middleware,
and the versioned API router. Run locally with::

    uvicorn app.main:app --reload
"""

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from starlette.middleware.cors import CORSMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware

from app.api.router import api_router
from app.config import Settings, get_settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import get_logger, setup_logging
from app.middleware.body_size import BodySizeLimitMiddleware
from app.middleware.logging import RequestLoggingMiddleware
from app.middleware.rate_limit import RateLimitMiddleware
from app.middleware.request_id import RequestIDMiddleware
from app.middleware.security_headers import SecurityHeadersMiddleware


def _configure_middleware(app: FastAPI, settings: Settings) -> None:
    """Add middleware so the outer-to-inner order is host, CORS, id, log, headers, size, limit."""
    # add_middleware wraps each layer as the new outermost, so these are added
    # inner-first: the last call becomes the outermost layer.
    app.add_middleware(RateLimitMiddleware, settings=settings)
    app.add_middleware(BodySizeLimitMiddleware, settings=settings)
    app.add_middleware(SecurityHeadersMiddleware, settings=settings)
    app.add_middleware(RequestLoggingMiddleware)
    app.add_middleware(RequestIDMiddleware, settings=settings)
    if settings.cors_enabled and settings.cors_origins_list:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins_list,
            allow_credentials=settings.cors_allow_credentials,
            allow_methods=settings.cors_methods_list,
            allow_headers=settings.cors_headers_list,
        )
    if settings.trusted_hosts_list:
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=settings.trusted_hosts_list)


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    settings = get_settings()
    setup_logging(settings.log_level, log_format=settings.log_format, environment=settings.app_env)
    logger = get_logger(__name__)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        os.makedirs(settings.upload_directory, exist_ok=True)
        logger.info(
            "application startup",
            extra={"environment": settings.app_env, "version": settings.app_version},
        )
        yield
        from app.database.session import engine

        await engine.dispose()
        logger.info("application shutdown")

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        debug=settings.app_debug,
        docs_url="/docs" if settings.docs_enabled else None,
        redoc_url="/redoc" if settings.docs_enabled else None,
        openapi_url="/openapi.json" if settings.docs_enabled else None,
        lifespan=lifespan,
    )

    register_exception_handlers(app)
    _configure_middleware(app, settings)
    app.include_router(api_router, prefix=settings.api_v1_prefix)

    logger.info("%s application initialized (env=%s)", settings.app_name, settings.app_env)
    return app


app = create_app()
