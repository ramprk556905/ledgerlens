"""Unit tests for the readiness health service and request-id sanitization."""

import pytest

from app.config import get_settings
from app.middleware.request_id import RequestIDMiddleware
from app.services.health_service import HealthService


@pytest.fixture()
def settings():
    return get_settings()


class _FakeDialect:
    name = "sqlite"


class _FakeBind:
    dialect = _FakeDialect()


class _FailingSession:
    bind = _FakeBind()

    async def execute(self, *args, **kwargs):
        raise RuntimeError("database down")


async def test_readiness_ok_on_sqlite(session_factory, settings, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(settings, "upload_directory", str(tmp_path))
    async with session_factory() as session:
        ready, checks = await HealthService(session, settings).readiness()
    assert ready is True
    assert checks["database"] == "ok"
    assert checks["upload_directory"] == "ok"
    assert checks["pgvector"] == "skipped"


async def test_readiness_database_failure(settings, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(settings, "upload_directory", str(tmp_path))
    ready, checks = await HealthService(_FailingSession(), settings).readiness()  # type: ignore[arg-type]
    assert ready is False
    assert checks["database"] == "error"


async def test_readiness_upload_directory_failure(session_factory, settings, monkeypatch) -> None:
    monkeypatch.setattr(settings, "upload_directory", "/nonexistent/path/xyz")
    async with session_factory() as session:
        ready, checks = await HealthService(session, settings).readiness()
    assert ready is False
    assert checks["upload_directory"] == "error"


async def test_readiness_reports_provider_configuration(
    session_factory, settings, tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(settings, "upload_directory", str(tmp_path))
    monkeypatch.setattr(settings, "openai_api_key", "sk-test")
    async with session_factory() as session:
        _, checks = await HealthService(session, settings).readiness()
    assert checks["embedding_provider"] == "configured"
    assert checks["answer_provider"] == "configured"


def test_request_id_resolution(settings) -> None:
    middleware = RequestIDMiddleware(app=None, settings=settings)  # type: ignore[arg-type]
    assert len(middleware._resolve(None)) == 32  # generated uuid hex
    assert middleware._resolve("abc-123_ID.1") == "abc-123_ID.1"
    assert middleware._resolve("bad\nvalue\r\x00") == "badvalue"
    assert middleware._resolve("!!!") != "!!!"  # unsafe -> regenerated
    assert len(middleware._resolve("x" * 500)) <= settings.max_request_id_length
