"""Unit tests for structured logging and sensitive-field redaction."""

import json
import logging

from app.core.context import set_request_id
from app.core.logging import JsonFormatter, RedactionFilter


def _record(**extra) -> logging.LogRecord:
    record = logging.LogRecord(
        name="app.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="event",
        args=(),
        exc_info=None,
    )
    record.__dict__.update(extra)
    return record


def test_redaction_masks_sensitive_fields() -> None:
    record = _record(api_key="sk-123", authorization="Bearer x", document_id="doc-1")
    RedactionFilter().filter(record)
    assert record.__dict__["api_key"] == "***redacted***"
    assert record.__dict__["authorization"] == "***redacted***"
    assert record.__dict__["document_id"] == "doc-1"


def test_redaction_masks_nested_dict() -> None:
    record = _record(context={"openai_api_key": "sk-x", "count": 3})
    RedactionFilter().filter(record)
    assert record.__dict__["context"] == {"openai_api_key": "***redacted***", "count": 3}


def test_json_formatter_emits_safe_fields() -> None:
    set_request_id("req-123")
    record = _record(method="POST", path="/api/v1/questions", status_code=200, duration_ms=12.5)
    payload = json.loads(JsonFormatter(environment="production").format(record))
    set_request_id(None)
    assert payload["level"] == "INFO"
    assert payload["message"] == "event"
    assert payload["environment"] == "production"
    assert payload["request_id"] == "req-123"
    assert payload["method"] == "POST"
    assert payload["path"] == "/api/v1/questions"
    assert payload["status_code"] == 200


def test_json_formatter_omits_unknown_extras() -> None:
    record = _record(secret_value="should-not-appear", note="safe")
    payload = json.loads(JsonFormatter(environment="test").format(record))
    # Only promoted safe fields appear; arbitrary extras are not serialized.
    assert "secret_value" not in payload
    assert "note" not in payload
