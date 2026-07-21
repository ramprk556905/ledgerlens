"""API-key authentication.

Implements a simple, single-service API-key layer suitable for protecting the
write and retrieval endpoints. Keys are compared in constant time and multiple
active keys are supported for rotation. Authentication is opt-in via
``AUTH_ENABLED``; when disabled the dependency is a no-op so local development
and the test suite work without credentials. Keys are never logged or returned.
"""

import secrets

from fastapi import Depends, Request, Security
from fastapi.security import APIKeyHeader

from app.config import Settings, get_settings
from app.core.exceptions import AppException

# Declared for OpenAPI so protected endpoints advertise the security scheme.
# The actual header lookup uses the configured header name at request time.
api_key_scheme = APIKeyHeader(name="X-API-Key", auto_error=False)


def _matches_any(provided: str, keys: frozenset[str]) -> bool:
    """Return whether ``provided`` matches any configured key (constant time)."""
    matched = False
    for key in keys:
        # Evaluate every key (no early return) to avoid leaking timing signal.
        if secrets.compare_digest(provided, key):
            matched = True
    return matched


async def require_api_key(
    request: Request,
    _scheme: str | None = Security(api_key_scheme),
    settings: Settings = Depends(get_settings),
) -> None:
    """Reject requests lacking a valid API key when authentication is enabled.

    Raises:
        AppException: ``AUTHENTICATION_REQUIRED`` (401) when no key is supplied,
            or ``INVALID_API_KEY`` (401) when the key is not recognized.
    """
    if not settings.auth_enabled:
        return
    provided = request.headers.get(settings.api_key_header_name)
    if not provided:
        raise AppException(
            code="AUTHENTICATION_REQUIRED",
            message="A valid API key is required.",
            status_code=401,
        )
    if not _matches_any(provided, settings.api_key_set):
        raise AppException(
            code="INVALID_API_KEY",
            message="A valid API key is required.",
            status_code=401,
        )
