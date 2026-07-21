"""Async SQLAlchemy engine and session management.

Provides a single async engine, a session factory, and a FastAPI-friendly
dependency (:func:`get_session`) that yields a scoped ``AsyncSession``. The
engine is configured with a production-grade connection pool for server
databases (PostgreSQL); pool sizing is skipped for SQLite so the in-memory test
database keeps working with its default pool.
"""

from collections.abc import AsyncIterator
from typing import Any

from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.config import Settings, get_settings


def build_engine(settings: Settings) -> AsyncEngine:
    """Create an async engine, applying pool settings only for server databases."""
    url = make_url(settings.database_url)
    kwargs: dict[str, Any] = {
        "echo": settings.database_echo or settings.app_debug,
        "future": True,
    }
    if url.get_backend_name() != "sqlite":
        kwargs.update(
            pool_pre_ping=True,
            pool_size=settings.database_pool_size,
            max_overflow=settings.database_max_overflow,
            pool_timeout=settings.database_pool_timeout_seconds,
            pool_recycle=settings.database_pool_recycle_seconds,
        )
    return create_async_engine(settings.database_url, **kwargs)


_settings = get_settings()

engine: AsyncEngine = build_engine(_settings)

async_session_factory: async_sessionmaker[AsyncSession] = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autoflush=False,
)


async def get_session() -> AsyncIterator[AsyncSession]:
    """Yield an async database session for a single request scope.

    The session is closed automatically when the request finishes. On an
    unhandled exception the transaction is rolled back before re-raising.
    """
    async with async_session_factory() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise
