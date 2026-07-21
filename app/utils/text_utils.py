"""General text utilities shared across services.

Currently provides ``build_search_text``: a light normalization used to create
a retrieval-friendly form of chunk text. It intentionally preserves all
financially meaningful characters (digits, decimals, percentages, currency
symbols, negative signs, parentheses, and abbreviations).
"""

import re
import unicodedata

_WHITESPACE_RE = re.compile(r"\s+")


def build_search_text(text: str) -> str:
    """Return a lightly normalized, retrieval-friendly version of ``text``.

    Normalization is limited to Unicode NFKC, whitespace collapsing, and
    lowercasing. No stemming, stop-word removal, or symbol stripping is
    performed, so numeric and financial content is retained verbatim.
    """
    normalized = unicodedata.normalize("NFKC", text)
    collapsed = _WHITESPACE_RE.sub(" ", normalized).strip()
    return collapsed.lower()
