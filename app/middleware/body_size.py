"""Request-body size-limit middleware.

Rejects requests whose declared ``Content-Length`` exceeds the configured limit
with a controlled ``413`` response, protecting non-file JSON endpoints from
extreme payloads. File uploads have their own streaming size check; this guard
is a coarse, cheap upper bound based on the request header and does not buffer
the body.
"""

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from app.config import Settings
from app.core.context import get_request_id


class BodySizeLimitMiddleware(BaseHTTPMiddleware):
    """Rejects over-large request bodies based on the ``Content-Length`` header."""

    def __init__(self, app: object, *, settings: Settings) -> None:
        super().__init__(app)  # type: ignore[arg-type]
        self.settings = settings

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        content_length = request.headers.get("content-length")
        if content_length is not None:
            try:
                declared = int(content_length)
            except ValueError:
                declared = 0
            if declared > self.settings.max_request_body_bytes:
                return JSONResponse(
                    status_code=413,
                    content={
                        "error": {
                            "code": "REQUEST_TOO_LARGE",
                            "message": "The request body is too large.",
                            "details": None,
                            "request_id": get_request_id(),
                        }
                    },
                )
        return await call_next(request)
