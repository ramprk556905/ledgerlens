"""Unit tests for the answer-provider abstraction."""

import pytest

from app.config import get_settings
from app.services.answer_client import (
    AnswerClientError,
    OpenAIAnswerClient,
    TransientAnswerError,
    build_answer_client,
)


class _Exc(Exception):
    def __init__(self, status_code=None) -> None:
        super().__init__("boom")
        if status_code is not None:
            self.status_code = status_code


@pytest.fixture()
def settings():
    get_settings.cache_clear()
    return get_settings()


def test_build_returns_none_without_api_key(settings) -> None:
    # The test environment configures no OpenAI API key.
    assert build_answer_client(settings) is None


def test_build_returns_none_for_unsupported_provider(settings, monkeypatch) -> None:
    monkeypatch.setattr(settings, "answer_provider", "anthropic")
    monkeypatch.setattr(settings, "openai_api_key", "sk-test")
    assert build_answer_client(settings) is None


def test_build_returns_client_when_configured(settings, monkeypatch) -> None:
    monkeypatch.setattr(settings, "openai_api_key", "sk-test")
    client = build_answer_client(settings)
    assert isinstance(client, OpenAIAnswerClient)


def test_parse_structured_json() -> None:
    result = OpenAIAnswerClient._parse(
        '{"answer": "Revenue rose [SOURCE 1].", "cited_source_numbers": [1], '
        '"insufficient_evidence": false}'
    )
    assert result.answer_text == "Revenue rose [SOURCE 1]."
    assert result.cited_source_numbers == [1]
    assert result.insufficient_evidence is False


def test_parse_non_json_falls_back_to_text() -> None:
    result = OpenAIAnswerClient._parse("Just prose [SOURCE 2].")
    assert result.answer_text == "Just prose [SOURCE 2]."
    assert result.cited_source_numbers == []


def test_parse_insufficient_flag() -> None:
    result = OpenAIAnswerClient._parse('{"answer": "x", "insufficient_evidence": true}')
    assert result.insufficient_evidence is True


def test_classify_auth_error() -> None:
    with pytest.raises(AnswerClientError) as exc:
        OpenAIAnswerClient._raise_classified(_Exc(status_code=401))
    assert exc.value.code == "ANSWER_AUTH_FAILED"


def test_classify_rate_limit_is_transient() -> None:
    with pytest.raises(TransientAnswerError) as exc:
        OpenAIAnswerClient._raise_classified(_Exc(status_code=429))
    assert exc.value.code == "ANSWER_RATE_LIMITED"


def test_classify_server_error_is_transient() -> None:
    with pytest.raises(TransientAnswerError):
        OpenAIAnswerClient._raise_classified(_Exc(status_code=503))


def test_classify_timeout_by_name() -> None:
    class TimeoutError_(Exception):
        pass

    with pytest.raises(TransientAnswerError) as exc:
        OpenAIAnswerClient._raise_classified(TimeoutError_("t"))
    assert exc.value.code == "ANSWER_TIMEOUT"


def test_classify_unknown_is_fatal() -> None:
    with pytest.raises(AnswerClientError) as exc:
        OpenAIAnswerClient._raise_classified(_Exc(status_code=400))
    assert exc.value.code == "ANSWER_REQUEST_FAILED"
