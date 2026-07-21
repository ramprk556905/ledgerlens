"""Text normalization and hyphenation helpers.

These functions preserve financial meaning: currency symbols, percentages,
negative signs, parentheses, decimals, and year values are never stripped.
Only unsafe whitespace and confident line-wrap hyphenation are altered.
"""

import re
import unicodedata

# A line-wrapped word: letters, then a hyphen at end of a line, then a
# lowercase continuation on the next line (e.g. "inter-\nnational").
_WRAP_HYPHEN_RE = re.compile(r"([A-Za-z]{2,})-\n([a-z]{2,})")

# Collapse runs of spaces/tabs but keep newlines intact.
_INLINE_WS_RE = re.compile(r"[ \t]+")


def normalize_unicode(text: str) -> str:
    """Apply NFKC Unicode normalization without dropping symbols."""
    return unicodedata.normalize("NFKC", text)


def normalize_inline_whitespace(text: str) -> str:
    """Collapse repeated spaces/tabs while preserving newlines and content."""
    lines = normalize_unicode(text).split("\n")
    cleaned = [_INLINE_WS_RE.sub(" ", line).strip() for line in lines]
    return "\n".join(cleaned)


def dehyphenate(text: str) -> str:
    """Merge confident line-wrap hyphenation only.

    Merges ``inter-\\nnational`` into ``international`` but leaves meaningful
    hyphens such as ``year-over-year``, ``non-GAAP``, and ``10-K`` untouched
    because those are not followed by a newline break within a word.
    """
    return _WRAP_HYPHEN_RE.sub(r"\1\2", text)


def join_paragraph_lines(text: str) -> str:
    """Join the lines of a single paragraph block into flowing text.

    Applies confident dehyphenation first, then replaces remaining internal
    newlines with single spaces and normalizes inline whitespace.
    """
    merged = dehyphenate(text)
    merged = merged.replace("\n", " ")
    return _INLINE_WS_RE.sub(" ", normalize_unicode(merged)).strip()


def normalize_for_repetition(text: str) -> str:
    """Normalize text for header/footer repetition comparison.

    Lowercases, replaces digit runs with a placeholder (so ``Page 12`` and
    ``Page 13`` compare equal), and collapses whitespace.
    """
    lowered = normalize_unicode(text).lower()
    digitless = re.sub(r"\d+", "#", lowered)
    return re.sub(r"\s+", " ", digitless).strip()
