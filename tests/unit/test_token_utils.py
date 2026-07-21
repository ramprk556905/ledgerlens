"""Unit tests for token estimation."""

from app.utils.token_utils import estimate_tokens


def test_estimate_tokens_counts_words() -> None:
    assert estimate_tokens("one two three") == 3


def test_estimate_tokens_empty() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("   ") == 0
