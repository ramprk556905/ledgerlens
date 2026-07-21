"""Helper to build a configured test app with overridable settings.

Monkeypatches attributes on the cached :class:`Settings` instance (reverted
automatically by the ``monkeypatch`` fixture) and overrides the database session
with the in-memory SQLite test session, so security and health behaviour can be
exercised without a live database.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any


@asynccontextmanager
async def build_client(session_factory, monkeypatch, **settings_overrides: Any) -> AsyncIterator:
    """Yield an AsyncClient for an app configured with the given settings."""
    from httpx import ASGITransport, AsyncClient

    from app.config import get_settings
    from app.database.session import get_session
    from app.main import create_app

    settings = get_settings()
    for key, value in settings_overrides.items():
        monkeypatch.setattr(settings, key, value)

    application = create_app()

    async def override_get_session() -> AsyncIterator:
        async with session_factory() as session:
            yield session

    application.dependency_overrides[get_session] = override_get_session
    transport = ASGITransport(app=application)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        yield client
    application.dependency_overrides.clear()
