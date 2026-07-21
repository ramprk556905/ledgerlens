"""Request-ID middleware.

Assigns a stable identifier to every request. A safe incoming value on the
configured header is reused; otherwise a new UUID is generated. The identifier
is stored in a context variable (for logging and error envelopes) and echoed on
the response. Incoming values are sanitized to prevent header/log injection.
"""

import re
from uuid import uuid4

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response

from app.config import Settings
from app.core.context import set_request_id

_UNSAFE_CHARS = re.compile(r"[^A-Za-z0-9._-]")


class RequestIDMiddleware(BaseHTTPMiddleware):
    """Ensures every request has a sanitized request id in context and headers."""

    def __init__(self, app: object, *, settings: Settings) -> None:
        super().__init__(app)  # type: ignore[arg-type]
        self.settings = settings

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        request_id = self._resolve(request.headers.get(self.settings.request_id_header))
        set_request_id(request_id)
        try:
            response = await call_next(request)
        finally:
            set_request_id(None)
        response.headers[self.settings.request_id_header] = request_id
        return response

    def _resolve(self, incoming: str | None) -> str:
        if not incoming:
            return uuid4().hex
        sanitized = _UNSAFE_CHARS.sub("", incoming.strip())[: self.settings.max_request_id_length]
        return sanitized or uuid4().hex
