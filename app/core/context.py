"""Request-scoped context.

Holds a per-request identifier in a :class:`contextvars.ContextVar` so that
logging and error responses can include a stable request id without threading it
through every function call. The value is set by the request-id middleware and
read by the logging formatter and exception handlers.
"""

from contextvars import ContextVar

_request_id: ContextVar[str | None] = ContextVar("request_id", default=None)


def set_request_id(request_id: str | None) -> None:
    """Store the current request id in the context."""
    _request_id.set(request_id)


def get_request_id() -> str | None:
    """Return the current request id, or ``None`` when unset."""
    return _request_id.get()
