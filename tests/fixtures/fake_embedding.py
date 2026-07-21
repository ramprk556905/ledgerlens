"""Deterministic fake embedding clients for tests (no network calls).

``BagOfWordsEmbeddingClient`` produces a stable bag-of-words vector for each
text so cosine similarity reflects token overlap, giving predictable search
ordering. The error-injecting fakes exercise the service retry and failure
paths without contacting any provider.
"""

import re

from app.services.embedding_client import EmbeddingClientError, TransientEmbeddingError

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class BagOfWordsEmbeddingClient:
    """Maps text to a sparse bag-of-words vector of a fixed dimension."""

    def __init__(self, dimension: int = 1536) -> None:
        self.dimension = dimension
        self.calls = 0

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [self._vector(text) for text in texts]

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        for token in _TOKEN_RE.findall(text.lower()):
            vector[hash(token) % self.dimension] += 1.0
        return vector


class TransientThenSucceedClient:
    """Raises a transient error a fixed number of times, then succeeds."""

    def __init__(self, failures: int, dimension: int = 1536) -> None:
        self._remaining = failures
        self._delegate = BagOfWordsEmbeddingClient(dimension)
        self.calls = 0

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        if self._remaining > 0:
            self._remaining -= 1
            raise TransientEmbeddingError("temporary provider failure")
        return self._delegate.embed(texts)


class AlwaysTransientClient:
    """Always raises a transient error."""

    def __init__(self) -> None:
        self.calls = 0

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        raise TransientEmbeddingError("temporary provider failure")


class AuthErrorClient:
    """Always raises a non-retryable authentication error."""

    def __init__(self) -> None:
        self.calls = 0

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        raise EmbeddingClientError(code="EMBEDDING_AUTH_FAILED", message="authentication failed")


class WrongDimensionClient:
    """Returns vectors of an incorrect dimension."""

    def __init__(self, dimension: int) -> None:
        self._dimension = dimension
        self.calls = 0

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [[0.0] * self._dimension for _ in texts]
