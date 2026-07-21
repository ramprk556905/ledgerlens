"""Unit tests for the embedding client abstraction and error classification."""

import pytest

from app.config import get_settings
from app.services.embedding_client import (
    EmbeddingClientError,
    OpenAIEmbeddingClient,
    TransientEmbeddingError,
    build_embedding_client,
)


class _StatusError(Exception):
    def __init__(self, status_code: int) -> None:
        super().__init__(f"status {status_code}")
        self.status_code = status_code


class _TimeoutError(Exception):
    """Name-based transient classification (contains 'timeout')."""


def test_build_client_none_without_api_key():
    settings = get_settings()
    assert build_embedding_client(settings) is None


def test_build_client_none_for_unsupported_provider(monkeypatch):
    settings = get_settings().model_copy(
        update={"embedding_provider": "acme", "openai_api_key": "k"}
    )
    assert build_embedding_client(settings) is None


def test_build_client_returns_openai_client_with_key():
    settings = get_settings().model_copy(update={"openai_api_key": "test-key"})
    client = build_embedding_client(settings)
    assert isinstance(client, OpenAIEmbeddingClient)


def test_embed_empty_returns_empty_without_network():
    client = OpenAIEmbeddingClient(api_key="k", model="m", timeout=1.0)
    assert client.embed([]) == []


def test_classify_auth_status_is_fatal():
    with pytest.raises(EmbeddingClientError) as exc:
        OpenAIEmbeddingClient._raise_classified(_StatusError(401))
    assert exc.value.code == "EMBEDDING_AUTH_FAILED"


def test_classify_rate_limit_is_transient():
    with pytest.raises(TransientEmbeddingError):
        OpenAIEmbeddingClient._raise_classified(_StatusError(429))


def test_classify_server_error_is_transient():
    with pytest.raises(TransientEmbeddingError):
        OpenAIEmbeddingClient._raise_classified(_StatusError(503))


def test_classify_timeout_by_name_is_transient():
    with pytest.raises(TransientEmbeddingError):
        OpenAIEmbeddingClient._raise_classified(_TimeoutError())


def test_classify_unknown_is_fatal_request_failed():
    with pytest.raises(EmbeddingClientError) as exc:
        OpenAIEmbeddingClient._raise_classified(ValueError("bad request"))
    assert exc.value.code == "EMBEDDING_REQUEST_FAILED"
