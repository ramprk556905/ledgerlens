"""Embedding-provider abstraction.

Defines a minimal :class:`EmbeddingClient` protocol so business logic never
depends on a specific provider SDK, plus a lazily-loaded OpenAI-backed
implementation. Provider errors are classified into a retryable
:class:`TransientEmbeddingError` (timeouts, rate limits, temporary upstream
failures) and a non-retryable :class:`EmbeddingClientError` (authentication,
configuration, and request-shape problems). The concrete client is optional:
when the provider package or API key is unavailable, :func:`build_embedding_client`
returns ``None`` and the application still starts. Tests inject deterministic
fake clients and never perform real network calls.
"""

from typing import NoReturn, Protocol, runtime_checkable

from app.config import Settings
from app.core.logging import get_logger

logger = get_logger(__name__)

# HTTP status codes that indicate a transient upstream condition worth retrying.
_TRANSIENT_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}
# HTTP status codes that indicate an authentication/authorization failure.
_AUTH_STATUS = {401, 403}


class TransientEmbeddingError(Exception):
    """A temporary provider failure that may succeed if retried."""


class EmbeddingClientError(Exception):
    """A non-retryable provider failure (auth, configuration, or bad request).

    Carries a machine-readable ``code`` used to build the API error envelope.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@runtime_checkable
class EmbeddingClient(Protocol):
    """A batch text-embedding client."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one embedding vector per input text, in order."""
        ...


class OpenAIEmbeddingClient:
    """OpenAI-backed :class:`EmbeddingClient`.

    The ``openai`` package is imported lazily so the dependency remains optional
    and no network client is constructed at module import time. Errors are
    translated into :class:`TransientEmbeddingError` or
    :class:`EmbeddingClientError` so the caller can apply a retry policy.
    """

    def __init__(self, api_key: str, model: str, timeout: float) -> None:
        self._api_key = api_key
        self._model = model
        self._timeout = timeout

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts with a single provider request."""
        if not texts:
            return []
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover - exercised only without openai
            raise EmbeddingClientError(
                code="EMBEDDING_PROVIDER_UNAVAILABLE",
                message="The embedding provider is not available.",
            ) from exc

        try:
            client = OpenAI(api_key=self._api_key, timeout=self._timeout)
            response = client.embeddings.create(model=self._model, input=texts)
            # Preserve request order using each item's index.
            ordered = sorted(response.data, key=lambda item: item.index)
            return [list(item.embedding) for item in ordered]
        except (TransientEmbeddingError, EmbeddingClientError):
            raise
        except Exception as exc:  # noqa: BLE001 - normalize SDK/transport errors
            self._raise_classified(exc)

    @staticmethod
    def _raise_classified(exc: Exception) -> NoReturn:
        """Translate a provider exception into a transient or fatal error."""
        status = getattr(exc, "status_code", None)
        if status in _AUTH_STATUS:
            raise EmbeddingClientError(
                code="EMBEDDING_AUTH_FAILED",
                message="Embedding provider authentication failed.",
            ) from exc
        if status in _TRANSIENT_STATUS:
            raise TransientEmbeddingError(str(exc)) from exc
        # Timeouts and connection errors are transient; identify by class name to
        # avoid importing provider-specific exception types.
        name = type(exc).__name__.lower()
        if "timeout" in name or "connection" in name or "apierror" in name:
            raise TransientEmbeddingError(str(exc)) from exc
        raise EmbeddingClientError(
            code="EMBEDDING_REQUEST_FAILED",
            message="The embedding request failed.",
        ) from exc


def build_embedding_client(settings: Settings) -> EmbeddingClient | None:
    """Construct an :class:`EmbeddingClient` from settings, or ``None``.

    Returns ``None`` when the provider is unsupported or its API key is missing,
    allowing the application to start without embedding credentials.
    """
    if settings.embedding_provider.lower() != "openai":
        logger.info(
            "Unsupported embedding provider %r; embedding features are disabled.",
            settings.embedding_provider,
        )
        return None
    if not settings.openai_api_key:
        logger.info("No OpenAI API key configured; embedding features are disabled.")
        return None
    return OpenAIEmbeddingClient(
        api_key=settings.openai_api_key,
        model=settings.embedding_model,
        timeout=settings.embedding_request_timeout_seconds,
    )
