"""Tokenizer abstraction.

Provides a small ``Tokenizer`` protocol and a deterministic, dependency-free
default implementation (``RegexWordTokenizer``). The abstraction allows a real
subword tokenizer (for example ``tiktoken``) to be plugged in later without
changing chunking logic.

The default tokenizer is an *approximation*: it counts word and punctuation
units using a regular expression. It is deterministic, requires no network
access, and is suitable for local development and tests. Financial content
(digits, decimals, percentages, currency symbols, negative signs) is preserved
because tokens are derived directly from the source characters.
"""

import re
from functools import lru_cache
from typing import Protocol, runtime_checkable

# Word runs (including underscores/digits) OR a single non-space punctuation
# character. This mirrors the granularity of common subword tokenizers closely
# enough for budgeting while remaining fully deterministic.
_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


@runtime_checkable
class Tokenizer(Protocol):
    """Counts and locates tokens within text."""

    name: str

    def count(self, text: str) -> int:
        """Return the number of tokens in ``text``."""
        ...

    def token_spans(self, text: str) -> list[tuple[int, int]]:
        """Return ``(start, end)`` character spans for each token in ``text``."""
        ...


class RegexWordTokenizer:
    """Deterministic word/punctuation tokenizer (an approximation)."""

    name = "regex_word"

    def token_spans(self, text: str) -> list[tuple[int, int]]:
        """Return character spans of every token match in ``text``."""
        return [(m.start(), m.end()) for m in _TOKEN_RE.finditer(text)]

    def count(self, text: str) -> int:
        """Return the number of token matches in ``text``."""
        if not text:
            return 0
        return sum(1 for _ in _TOKEN_RE.finditer(text))


@lru_cache
def get_default_tokenizer() -> Tokenizer:
    """Return the shared deterministic default tokenizer."""
    return RegexWordTokenizer()


def get_tokenizer(name: str = "regex_word", encoding: str = "cl100k_base") -> Tokenizer:
    """Return a tokenizer for the given configuration name.

    Args:
        name: Tokenizer identifier (``"regex_word"`` is the offline default).
        encoding: Encoding name reserved for a future ``tiktoken`` backend.

    Returns:
        A :class:`Tokenizer` implementation. Unknown names fall back to the
        deterministic default so the application never fails to start.
    """
    if name == "regex_word":
        return get_default_tokenizer()
    # Placeholder for a future pluggable backend (e.g. tiktoken). The default
    # keeps behavior deterministic and offline until one is wired in.
    return get_default_tokenizer()
