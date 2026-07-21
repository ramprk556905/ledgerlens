"""Integration tests for security middleware and authentication."""

from tests.fixtures.app_builder import build_client

DOCUMENTS_URL = "/api/v1/documents"
LIVE_URL = "/api/v1/health/live"
HEALTH_URL = "/api/v1/health"
HYBRID_URL = "/api/v1/search/hybrid"


async def test_missing_api_key_rejected(session_factory, monkeypatch) -> None:
    async with build_client(
        session_factory, monkeypatch, auth_enabled=True, api_keys="secret-key"
    ) as client:
        response = await client.get(DOCUMENTS_URL)
    assert response.status_code == 401
    body = response.json()
    assert body["error"]["code"] == "AUTHENTICATION_REQUIRED"
    assert body["error"]["request_id"] is not None


async def test_invalid_api_key_rejected(session_factory, monkeypatch) -> None:
    async with build_client(
        session_factory, monkeypatch, auth_enabled=True, api_keys="secret-key"
    ) as client:
        response = await client.get(DOCUMENTS_URL, headers={"X-API-Key": "wrong"})
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "INVALID_API_KEY"


async def test_valid_api_key_accepted(session_factory, monkeypatch) -> None:
    async with build_client(
        session_factory, monkeypatch, auth_enabled=True, api_keys="secret-key"
    ) as client:
        response = await client.get(DOCUMENTS_URL, headers={"X-API-Key": "secret-key"})
    assert response.status_code == 200


async def test_auth_disabled_allows_access(session_factory, monkeypatch) -> None:
    async with build_client(session_factory, monkeypatch, auth_enabled=False) as client:
        response = await client.get(DOCUMENTS_URL)
    assert response.status_code == 200


async def test_health_public_when_auth_enabled(session_factory, monkeypatch) -> None:
    async with build_client(
        session_factory, monkeypatch, auth_enabled=True, api_keys="secret-key"
    ) as client:
        response = await client.get(LIVE_URL)
    assert response.status_code == 200


async def test_request_id_generated_and_returned(session_factory, monkeypatch) -> None:
    async with build_client(session_factory, monkeypatch) as client:
        response = await client.get(LIVE_URL)
    assert response.headers.get("X-Request-ID")


async def test_request_id_propagated_when_valid(session_factory, monkeypatch) -> None:
    async with build_client(session_factory, monkeypatch) as client:
        response = await client.get(LIVE_URL, headers={"X-Request-ID": "trace-abc-123"})
    assert response.headers["X-Request-ID"] == "trace-abc-123"


async def test_request_id_replaced_when_invalid(session_factory, monkeypatch) -> None:
    async with build_client(session_factory, monkeypatch) as client:
        response = await client.get(LIVE_URL, headers={"X-Request-ID": "!!!"})
    assert response.headers["X-Request-ID"] != "!!!"


async def test_security_headers_present(session_factory, monkeypatch) -> None:
    async with build_client(session_factory, monkeypatch) as client:
        response = await client.get(LIVE_URL)
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert response.headers["X-Frame-Options"] == "DENY"
    assert response.headers["Referrer-Policy"] == "no-referrer"
    assert response.headers["Content-Security-Policy"] == "default-src 'none'"


async def test_trusted_host_rejected(session_factory, monkeypatch) -> None:
    async with build_client(session_factory, monkeypatch) as client:
        response = await client.get(LIVE_URL, headers={"Host": "evil.example.com"})
    assert response.status_code == 400


async def test_cors_allows_configured_origin(session_factory, monkeypatch) -> None:
    async with build_client(
        session_factory,
        monkeypatch,
        cors_enabled=True,
        cors_allowed_origins="https://ok.example",
    ) as client:
        response = await client.get(LIVE_URL, headers={"Origin": "https://ok.example"})
    assert response.headers.get("access-control-allow-origin") == "https://ok.example"


async def test_cors_rejects_unknown_origin(session_factory, monkeypatch) -> None:
    async with build_client(
        session_factory,
        monkeypatch,
        cors_enabled=True,
        cors_allowed_origins="https://ok.example",
    ) as client:
        response = await client.get(LIVE_URL, headers={"Origin": "https://evil.example"})
    assert response.headers.get("access-control-allow-origin") != "https://evil.example"


async def test_rate_limit_rejects_after_limit(session_factory, monkeypatch) -> None:
    async with build_client(
        session_factory,
        monkeypatch,
        rate_limit_enabled=True,
        rate_limit_requests=2,
        rate_limit_window_seconds=60,
    ) as client:
        first = await client.get(HEALTH_URL)
        second = await client.get(HEALTH_URL)
        third = await client.get(HEALTH_URL)
    assert first.status_code == 200
    assert second.status_code == 200
    assert third.status_code == 429
    assert third.json()["error"]["code"] == "RATE_LIMIT_EXCEEDED"
    assert third.headers.get("Retry-After") is not None
    assert third.headers.get("X-RateLimit-Limit") == "2"
    assert third.headers.get("X-RateLimit-Remaining") == "0"


async def test_rate_limit_exempts_liveness(session_factory, monkeypatch) -> None:
    async with build_client(
        session_factory,
        monkeypatch,
        rate_limit_enabled=True,
        rate_limit_requests=1,
        rate_limit_window_seconds=60,
    ) as client:
        for _ in range(3):
            response = await client.get(LIVE_URL)
            assert response.status_code == 200


async def test_body_size_limit_rejects_large_payload(session_factory, monkeypatch) -> None:
    async with build_client(session_factory, monkeypatch, max_request_body_mb=1) as client:
        payload = {
            "document_id": "00000000-0000-0000-0000-000000000000",
            "query": "x" * (2 * 1024 * 1024),
        }
        response = await client.post(HYBRID_URL, json=payload)
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "REQUEST_TOO_LARGE"
