"""Application logging configuration.

Supports two formats selected by configuration:

* ``text`` — a human-readable single-line format for local development.
* ``json`` — a structured line-per-record format for production log pipelines.

A :class:`RedactionFilter` masks sensitive values (API keys, tokens, passwords,
database URLs, authorization headers) in structured metadata so credentials are
never written to logs. Callers must still avoid passing document text, table
contents, prompts, or full answers into log messages; this module only guards
known-sensitive field names.
"""

import json
import logging
from logging.config import dictConfig
from typing import Any

from app.core.context import get_request_id

_TEXT_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"

# Field-name fragments whose values must never appear in logs.
_SENSITIVE_FIELDS = frozenset(
    {
        "authorization",
        "api_key",
        "apikey",
        "x-api-key",
        "password",
        "secret",
        "token",
        "openai_api_key",
        "database_url",
        "credentials",
    }
)
_REDACTED = "***redacted***"

# Standard ``LogRecord`` attributes; anything else is treated as caller-supplied
# structured metadata ("extra").
_STANDARD_ATTRS = frozenset(
    logging.makeLogRecord({}).__dict__.keys() | {"message", "asctime", "taskName"}
)

# Safe metadata keys promoted to top-level JSON fields when present.
_PROMOTED_FIELDS = (
    "method",
    "path",
    "status_code",
    "duration_ms",
    "document_id",
    "error_code",
)


def _is_sensitive(key: str) -> bool:
    lowered = key.lower()
    return any(fragment in lowered for fragment in _SENSITIVE_FIELDS)


def _redact(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: (_REDACTED if _is_sensitive(str(k)) else _redact(v)) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_redact(item) for item in value]
    return value


class RedactionFilter(logging.Filter):
    """Masks sensitive values in a record's structured metadata."""

    def filter(self, record: logging.LogRecord) -> bool:
        for key, value in list(record.__dict__.items()):
            if key in _STANDARD_ATTRS:
                continue
            if _is_sensitive(key):
                record.__dict__[key] = _REDACTED
            else:
                record.__dict__[key] = _redact(value)
        return True


class JsonFormatter(logging.Formatter):
    """Serializes log records as single-line JSON with safe fields only."""

    def __init__(self, environment: str) -> None:
        super().__init__()
        self._environment = environment

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "environment": self._environment,
        }
        request_id = record.__dict__.get("request_id") or get_request_id()
        if request_id:
            payload["request_id"] = request_id
        for key in _PROMOTED_FIELDS:
            if key in record.__dict__ and record.__dict__[key] is not None:
                payload[key] = record.__dict__[key]
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def setup_logging(
    level: str = "INFO", *, log_format: str = "text", environment: str = "development"
) -> None:
    """Configure root logging handlers, format, and redaction.

    Args:
        level: Logging level name (e.g. ``"INFO"``).
        log_format: ``"text"`` or ``"json"``.
        environment: Deployment environment name, included in JSON logs.
    """
    handler: dict[str, Any] = {
        "class": "logging.StreamHandler",
        "filters": ["redaction"],
    }
    if log_format.lower() == "json":
        formatters: dict[str, Any] = {
            "json": {"()": JsonFormatter, "environment": environment},
        }
        handler["formatter"] = "json"
    else:
        formatters = {
            "default": {"format": _TEXT_FORMAT, "datefmt": "%Y-%m-%dT%H:%M:%S%z"},
        }
        handler["formatter"] = "default"

    dictConfig(
        {
            "version": 1,
            "disable_existing_loggers": False,
            "filters": {"redaction": {"()": RedactionFilter}},
            "formatters": formatters,
            "handlers": {"console": handler},
            "root": {"level": level.upper(), "handlers": ["console"]},
        }
    )


def get_logger(name: str) -> logging.Logger:
    """Return a named logger instance."""
    return logging.getLogger(name)
