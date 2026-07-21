"""In-memory rate limiting.

Provides a fixed-window rate limiter and the middleware that applies it. The
limiter is per-process and per-worker: it is suitable for a single-instance
deployment but is **not** a distributed limiter. For multi-instance deployments
use a shared store (e.g. Redis) or a gateway-level limiter instead.

The clock is injectable so tests are deterministic. The liveness probe is
exempt so orchestrator health checks are never rate limited.
"""

import math
import threading
from collections.abc import Callable
from dataclasses import dataclass
from time import monotonic

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from app.config import Settings
from app.core.context import get_request_id


@dataclass(frozen=True)
class RateLimitResult:
    """The outcome of a single rate-limit check."""

    allowed: bool
    limit: int
    remaining: int
    reset: float


class FixedWindowRateLimiter:
    """A thread-safe fixed-window counter keyed by an arbitrary identifier."""

    def __init__(
        self, limit: int, window_seconds: int, *, clock: Callable[[], float] = monotonic
    ) -> None:
        self._limit = limit
        self._window = window_seconds
        self._clock = clock
        self._lock = threading.Lock()
        self._buckets: dict[str, tuple[int, float]] = {}

    def check(self, key: str) -> RateLimitResult:
        """Record a hit for ``key`` and return whether it is within the limit."""
        now = self._clock()
        with self._lock:
            count, start = self._buckets.get(key, (0, now))
            if now - start >= self._window:
                count, start = 0, now
            count += 1
            self._buckets[key] = (count, start)
            remaining = max(0, self._limit - count)
            reset = start + self._window
        return RateLimitResult(count <= self._limit, self._limit, remaining, reset)


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Applies a per-key fixed-window limit, exempting the liveness probe."""

    def __init__(
        self,
        app: object,
        *,
        settings: Settings,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        super().__init__(app)  # type: ignore[arg-type]
        self.settings = settings
        self._clock = clock
        self._limiter = FixedWindowRateLimiter(
            settings.rate_limit_requests,
            settings.rate_limit_window_seconds,
            clock=clock,
        )

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        if not self.settings.rate_limit_enabled or request.url.path.endswith("/health/live"):
            return await call_next(request)

        result = self._limiter.check(self._client_key(request))
        if not result.allowed:
            return self._rejection(result)

        response = await call_next(request)
        self._apply_headers(response, result)
        return response

    def _client_key(self, request: Request) -> str:
        if self.settings.auth_enabled:
            provided = request.headers.get(self.settings.api_key_header_name)
            if provided:
                return f"key:{provided}"
        client = request.client.host if request.client else "unknown"
        return f"ip:{client}"

    def _rejection(self, result: RateLimitResult) -> JSONResponse:
        retry_after = max(0, math.ceil(result.reset - self._clock()))
        response = JSONResponse(
            status_code=429,
            content={
                "error": {
                    "code": "RATE_LIMIT_EXCEEDED",
                    "message": "Too many requests. Please retry later.",
                    "details": None,
                    "request_id": get_request_id(),
                }
            },
        )
        response.headers["Retry-After"] = str(retry_after)
        self._apply_headers(response, result)
        return response

    @staticmethod
    def _apply_headers(response: Response, result: RateLimitResult) -> None:
        response.headers["X-RateLimit-Limit"] = str(result.limit)
        response.headers["X-RateLimit-Remaining"] = str(result.remaining)
        response.headers["X-RateLimit-Reset"] = str(int(result.reset))
