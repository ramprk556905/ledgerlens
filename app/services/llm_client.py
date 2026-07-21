"""Language-model client abstraction.

Defines a minimal :class:`LLMClient` protocol so that business logic never
depends on a specific provider SDK, and provides a lazily-loaded OpenAI-backed
implementation. The concrete client is optional: when the provider package or
API key is unavailable, :func:`build_llm_client` returns ``None`` and callers
fall back to deterministic behavior. This mirrors the optional-dependency
pattern used for the Camelot table backend and keeps the system fully testable
offline (tests inject a fake client).
"""

from typing import Protocol, runtime_checkable

from app.config import Settings
from app.core.exceptions import AppException
from app.core.logging import get_logger

logger = get_logger(__name__)


@runtime_checkable
class LLMClient(Protocol):
    """A minimal text-completion client."""

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float,
        max_output_tokens: int,
    ) -> str:
        """Return the model's text response for the given prompts."""
        ...


class OpenAILLMClient:
    """OpenAI-backed :class:`LLMClient` using the Chat Completions API.

    The ``openai`` package is imported lazily so the dependency remains optional.
    Any transport or API error is surfaced as an :class:`AppException` with a
    safe message; the calling service is responsible for retry and fallback.
    """

    def __init__(self, api_key: str, model: str) -> None:
        self._api_key = api_key
        self._model = model

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float,
        max_output_tokens: int,
    ) -> str:
        """Call the chat-completions endpoint and return the response text."""
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover - exercised only without openai
            raise AppException(
                code="LLM_UNAVAILABLE",
                message="The language-model provider is not available.",
                status_code=503,
            ) from exc

        try:
            client = OpenAI(api_key=self._api_key)
            response = client.chat.completions.create(
                model=self._model,
                temperature=temperature,
                max_tokens=max_output_tokens,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            content = response.choices[0].message.content or ""
            return content.strip()
        except AppException:
            raise
        except Exception as exc:  # noqa: BLE001 - normalize SDK/transport errors
            logger.warning("LLM completion failed: %s", type(exc).__name__)
            raise AppException(
                code="LLM_REQUEST_FAILED",
                message="The language-model request failed.",
                status_code=502,
            ) from exc


def build_llm_client(settings: Settings) -> LLMClient | None:
    """Construct an :class:`LLMClient` from settings, or ``None`` if unavailable.

    Returns ``None`` when the configured provider is unsupported or its API key
    is missing, allowing callers to fall back to deterministic summaries.
    """
    if settings.llm_provider.lower() != "openai":
        logger.info(
            "Unsupported LLM provider %r; summaries will use the deterministic fallback.",
            settings.llm_provider,
        )
        return None
    if not settings.openai_api_key:
        logger.info("No OpenAI API key configured; summaries will use the deterministic fallback.")
        return None
    return OpenAILLMClient(api_key=settings.openai_api_key, model=settings.llm_model)
