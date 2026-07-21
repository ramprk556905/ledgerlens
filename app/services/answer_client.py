"""Answer-provider abstraction for grounded question answering.

Defines a minimal :class:`AnswerClient` protocol so business logic never depends
on a specific provider SDK, plus a lazily-loaded OpenAI-backed implementation.
Provider errors are classified into a retryable :class:`TransientAnswerError`
(timeouts, rate limits, temporary upstream failures) and a non-retryable
:class:`AnswerClientError` (authentication and request-shape problems). The
concrete client is optional: when the provider package or API key is
unavailable, :func:`build_answer_client` returns ``None`` and the application
still starts. Tests inject deterministic fake clients and never call the network.

The client method is synchronous, matching the existing embedding and
table-summary client abstractions; the calling service is asynchronous and owns
the retry policy.
"""

import json
from dataclasses import dataclass, field
from typing import NoReturn, Protocol, runtime_checkable

from app.config import Settings
from app.core.logging import get_logger

logger = get_logger(__name__)

# HTTP status codes that indicate a transient upstream condition worth retrying.
_TRANSIENT_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}
_AUTH_STATUS = {401, 403}


class TransientAnswerError(Exception):
    """A temporary provider failure that may succeed if retried.

    ``code`` carries the API error code to surface if retries are exhausted.
    """

    def __init__(self, message: str, *, code: str = "ANSWER_REQUEST_FAILED") -> None:
        super().__init__(message)
        self.code = code


class AnswerClientError(Exception):
    """A non-retryable provider failure (auth or bad request)."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class AnswerProviderResult:
    """A structured answer-provider response."""

    answer_text: str
    cited_source_numbers: list[int] = field(default_factory=list)
    insufficient_evidence: bool = False


@runtime_checkable
class AnswerClient(Protocol):
    """A grounded-answer generation client."""

    def generate_answer(
        self, *, system_prompt: str, user_prompt: str, max_output_tokens: int
    ) -> AnswerProviderResult:
        """Return a structured answer for the given prompts."""
        ...


class OpenAIAnswerClient:
    """OpenAI-backed :class:`AnswerClient` using the Chat Completions API.

    The ``openai`` package is imported lazily so the dependency stays optional
    and no network client is created at import time. The model is asked to return
    a small JSON object; if parsing fails, the raw text is used as the answer and
    citation markers are recovered downstream from the prose.
    """

    def __init__(self, api_key: str, model: str, temperature: float, timeout: float) -> None:
        self._api_key = api_key
        self._model = model
        self._temperature = temperature
        self._timeout = timeout

    def generate_answer(
        self, *, system_prompt: str, user_prompt: str, max_output_tokens: int
    ) -> AnswerProviderResult:
        """Call the chat-completions endpoint and return a structured result."""
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover - exercised only without openai
            raise AnswerClientError(
                code="ANSWER_PROVIDER_UNAVAILABLE",
                message="The answer provider is not available.",
            ) from exc

        try:
            client = OpenAI(api_key=self._api_key, timeout=self._timeout)
            response = client.chat.completions.create(
                model=self._model,
                temperature=self._temperature,
                max_tokens=max_output_tokens,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            content = response.choices[0].message.content or ""
            return self._parse(content)
        except (TransientAnswerError, AnswerClientError):
            raise
        except Exception as exc:  # noqa: BLE001 - normalize SDK/transport errors
            self._raise_classified(exc)

    @staticmethod
    def _parse(content: str) -> AnswerProviderResult:
        """Parse the provider's JSON payload, tolerating non-JSON responses."""
        text = content.strip()
        try:
            payload = json.loads(text)
        except (json.JSONDecodeError, ValueError):
            return AnswerProviderResult(answer_text=text)
        if not isinstance(payload, dict):
            return AnswerProviderResult(answer_text=text)
        answer = str(payload.get("answer", "")).strip()
        raw_numbers = payload.get("cited_source_numbers", [])
        cited = [
            int(n) for n in raw_numbers if isinstance(n, int | float | str) and str(n).isdigit()
        ]
        insufficient = bool(payload.get("insufficient_evidence", False))
        return AnswerProviderResult(
            answer_text=answer,
            cited_source_numbers=cited,
            insufficient_evidence=insufficient,
        )

    @staticmethod
    def _raise_classified(exc: Exception) -> NoReturn:
        """Translate a provider exception into a transient or fatal error."""
        status = getattr(exc, "status_code", None)
        if status in _AUTH_STATUS:
            raise AnswerClientError(
                code="ANSWER_AUTH_FAILED",
                message="Answer provider authentication failed.",
            ) from exc
        if status == 429:
            raise TransientAnswerError(str(exc), code="ANSWER_RATE_LIMITED") from exc
        if status in _TRANSIENT_STATUS:
            raise TransientAnswerError(str(exc)) from exc
        name = type(exc).__name__.lower()
        if "timeout" in name:
            raise TransientAnswerError(str(exc), code="ANSWER_TIMEOUT") from exc
        if "connection" in name or "apierror" in name:
            raise TransientAnswerError(str(exc)) from exc
        raise AnswerClientError(
            code="ANSWER_REQUEST_FAILED",
            message="The answer request failed.",
        ) from exc


def build_answer_client(settings: Settings) -> AnswerClient | None:
    """Construct an :class:`AnswerClient` from settings, or ``None``.

    Returns ``None`` when the provider is unsupported or its API key is missing,
    allowing the application to start without answer-generation credentials.
    """
    if settings.answer_provider.lower() != "openai":
        logger.info(
            "Unsupported answer provider %r; question answering is disabled.",
            settings.answer_provider,
        )
        return None
    if not settings.openai_api_key:
        logger.info("No OpenAI API key configured; question answering is disabled.")
        return None
    return OpenAIAnswerClient(
        api_key=settings.openai_api_key,
        model=settings.answer_model,
        temperature=settings.answer_temperature,
        timeout=settings.answer_request_timeout_seconds,
    )
