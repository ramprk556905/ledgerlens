"""Integration tests for the health-check endpoint."""


def test_health_check_returns_healthy(client):
    """GET /api/v1/health should return status healthy."""
    response = client.get("/api/v1/health")

    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_unknown_route_returns_error_envelope(client):
    """Unknown routes should return the standard error envelope."""
    response = client.get("/api/v1/does-not-exist")

    assert response.status_code == 404
    body = response.json()
    assert "error" in body
    assert body["error"]["code"] == "HTTP_ERROR"
