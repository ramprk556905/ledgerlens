"""Shared pytest fixtures.

Sets safe default environment variables before the application settings are
imported so tests never depend on a developer's local ``.env`` or a live
database. Integration tests run against an in-memory async SQLite database and
an isolated temporary upload directory via dependency overrides.
"""

import asyncio
import os
import sys
from collections.abc import AsyncIterator

import pytest

# On Windows the default asyncio proactor loop is incompatible with psycopg's
# async mode; select the selector loop so the ``postgres``-marked tests can talk
# to a real PostgreSQL. SQLite-backed tests work on either loop, and this is a
# no-op on Linux/macOS (including CI).
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

# Ensure a deterministic, dependency-free configuration for the test process.
os.environ.setdefault(
    "DATABASE_URL",
    "postgresql+psycopg://postgres:postgres@localhost:5432/ledgerlens_test",
)
os.environ.setdefault("APP_ENV", "test")
os.environ.setdefault("APP_DEBUG", "false")
# Environment variables take precedence over the .env file in pydantic-settings,
# so this keeps provider-backed clients disabled by default even when a
# developer's local .env configures a real key.
os.environ.setdefault("OPENAI_API_KEY", "")


@pytest.fixture()
def app():
    """Return a freshly created FastAPI application instance."""
    from app.config import get_settings
    from app.main import create_app

    get_settings.cache_clear()
    return create_app()


@pytest.fixture()
def client(app):
    """Return a synchronous test client bound to the application."""
    from fastapi.testclient import TestClient

    return TestClient(app)


# --------------------------------------------------------------------------- #
# Async database + upload fixtures (Phase 2 document tests)
# --------------------------------------------------------------------------- #


@pytest.fixture()
def upload_dir(tmp_path, monkeypatch) -> str:
    """Point the application's upload directory at an isolated temp folder."""
    from app.config import get_settings

    settings = get_settings()
    target = tmp_path / "uploads"
    target.mkdir()
    monkeypatch.setattr(settings, "upload_directory", str(target))
    return str(target)


@pytest.fixture()
async def db_engine() -> AsyncIterator[object]:
    """Create an in-memory async SQLite engine with the schema created."""
    from sqlalchemy.ext.asyncio import create_async_engine
    from sqlalchemy.pool import StaticPool

    import app.models  # noqa: F401  (register models on Base.metadata)
    from app.database.base import Base

    engine = create_async_engine(
        "sqlite+aiosqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        future=True,
    )
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield engine
    await engine.dispose()


@pytest.fixture()
def session_factory(db_engine):
    """Return an async session factory bound to the test engine."""
    from sqlalchemy.ext.asyncio import async_sessionmaker

    return async_sessionmaker(db_engine, expire_on_commit=False)


@pytest.fixture()
async def api_client(session_factory, upload_dir) -> AsyncIterator[object]:
    """Yield an httpx AsyncClient with DB and upload dependencies overridden."""
    from httpx import ASGITransport, AsyncClient

    from app.database.session import get_session
    from app.main import create_app

    application = create_app()

    async def override_get_session() -> AsyncIterator[object]:
        async with session_factory() as session:
            yield session

    application.dependency_overrides[get_session] = override_get_session

    transport = ASGITransport(app=application)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        yield client
    application.dependency_overrides.clear()


@pytest.fixture()
def pdf_bytes() -> bytes:
    """Return minimal valid PDF byte content."""
    return b"%PDF-1.4\n1 0 obj<<>>endobj\ntrailer<<>>\n%%EOF\n"


@pytest.fixture()
def make_upload():
    """Return a factory that builds Starlette ``UploadFile`` objects for tests."""
    import io

    from starlette.datastructures import Headers, UploadFile

    def _factory(
        content: bytes,
        filename: str = "report.pdf",
        content_type: str = "application/pdf",
    ) -> UploadFile:
        headers = Headers({"content-type": content_type})
        return UploadFile(file=io.BytesIO(content), filename=filename, headers=headers)

    return _factory
