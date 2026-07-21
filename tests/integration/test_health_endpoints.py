"""Integration tests for the health endpoints."""

from tests.fixtures.app_builder import build_client

LIVE_URL = "/api/v1/health/live"
READY_URL = "/api/v1/health/ready"
HEALTH_URL = "/api/v1/health"


async def test_liveness_ok_without_database(session_factory, monkeypatch) -> None:
    async with build_client(session_factory, monkeypatch) as client:
        response = await client.get(LIVE_URL)
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "alive"
    assert body["version"]


async def test_readiness_ok_with_test_database(session_factory, monkeypatch, upload_dir) -> None:
    async with build_client(session_factory, monkeypatch) as client:
        response = await client.get(READY_URL)
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ready"
    assert body["checks"]["database"] == "ok"
    assert body["checks"]["upload_directory"] == "ok"
    assert body["checks"]["pgvector"] == "skipped"


async def test_readiness_reports_unconfigured_providers(
    session_factory, monkeypatch, upload_dir
) -> None:
    async with build_client(session_factory, monkeypatch, openai_api_key="") as client:
        response = await client.get(READY_URL)
    checks = response.json()["checks"]
    assert checks["embedding_provider"] == "not_configured"
    assert checks["answer_provider"] == "not_configured"


async def test_readiness_fails_when_upload_dir_missing(session_factory, monkeypatch) -> None:
    async with build_client(
        session_factory, monkeypatch, upload_directory="/nonexistent/xyz"
    ) as client:
        response = await client.get(READY_URL)
    assert response.status_code == 503
    assert response.json()["status"] == "not_ready"


async def test_readiness_response_has_no_secrets(session_factory, monkeypatch, upload_dir) -> None:
    async with build_client(
        session_factory, monkeypatch, openai_api_key="sk-should-not-leak"
    ) as client:
        response = await client.get(READY_URL)
    assert "sk-should-not-leak" not in response.text
    assert "postgresql" not in response.text.lower()


async def test_legacy_health_alias(session_factory, monkeypatch) -> None:
    async with build_client(session_factory, monkeypatch) as client:
        response = await client.get(HEALTH_URL)
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
