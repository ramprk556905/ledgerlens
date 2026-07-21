"""Security-headers middleware.

Adds conservative security response headers. A strict
``Content-Security-Policy`` is applied to API responses but skipped for the
OpenAPI documentation routes so Swagger UI and ReDoc keep working.
``Strict-Transport-Security`` is only added in production, where HTTPS is
expected to be terminated by a reverse proxy.
"""

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response

from app.config import Settings

_DOCS_PATHS = ("/docs", "/redoc", "/openapi.json")

_BASE_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "geolocation=(), microphone=(), camera=()",
}


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Applies security headers to every response."""

    def __init__(self, app: object, *, settings: Settings) -> None:
        super().__init__(app)  # type: ignore[arg-type]
        self.settings = settings

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        response = await call_next(request)
        for header, value in _BASE_HEADERS.items():
            response.headers.setdefault(header, value)
        if not any(request.url.path.startswith(path) for path in _DOCS_PATHS):
            response.headers.setdefault("Content-Security-Policy", "default-src 'none'")
        if self.settings.is_production:
            response.headers.setdefault(
                "Strict-Transport-Security", "max-age=63072000; includeSubDomains"
            )
        return response
