"""Deterministic fake answer providers for offline tests.

These stand in for :class:`~app.services.answer_client.AnswerClient` so tests can
exercise the full question-answering pipeline without any network access. They
record the prompts they receive so tests can assert that complete paragraphs and
complete tables were actually supplied to the provider.
"""

from app.services.answer_client import (
    AnswerClientError,
    AnswerProviderResult,
    TransientAnswerError,
)


class RecordingAnswerClient:
    """A configurable fake that records prompts and returns a fixed result."""

    def __init__(
        self,
        result: AnswerProviderResult | None = None,
        *,
        error: Exception | None = None,
        transient_before_success: int = 0,
    ) -> None:
        self._result = result or AnswerProviderResult(
            answer_text="Revenue increased [SOURCE 1].",
            cited_source_numbers=[1],
        )
        self._error = error
        self._transient_before = transient_before_success
        self.calls = 0
        self.prompts: list[tuple[str, str, int]] = []

    def generate_answer(
        self, *, system_prompt: str, user_prompt: str, max_output_tokens: int
    ) -> AnswerProviderResult:
        self.calls += 1
        self.prompts.append((system_prompt, user_prompt, max_output_tokens))
        if self._transient_before >= self.calls:
            raise TransientAnswerError("temporary failure")
        if self._error is not None:
            raise self._error
        return self._result

    @property
    def last_user_prompt(self) -> str:
        return self.prompts[-1][1] if self.prompts else ""


def cited_answer_client(text: str = "Revenue increased [SOURCE 1].", numbers=(1,)):
    """Return a fake that answers and cites the given source numbers."""
    return RecordingAnswerClient(
        AnswerProviderResult(answer_text=text, cited_source_numbers=list(numbers))
    )


def no_answer_client():
    """Return a fake that reports insufficient evidence."""
    from app.prompts.answer_prompt import NO_ANSWER_TEXT

    return RecordingAnswerClient(
        AnswerProviderResult(answer_text=NO_ANSWER_TEXT, insufficient_evidence=True)
    )


def invalid_citation_client():
    """Return a fake that cites a source marker that does not exist."""
    return RecordingAnswerClient(
        AnswerProviderResult(
            answer_text="Revenue increased [SOURCE 99].", cited_source_numbers=[99]
        )
    )


def auth_error_client():
    """Return a fake that raises a non-retryable authentication error."""
    return RecordingAnswerClient(
        error=AnswerClientError(code="ANSWER_AUTH_FAILED", message="bad key")
    )


def always_transient_client():
    """Return a fake that always raises a transient error."""
    return RecordingAnswerClient(transient_before_success=1_000)
