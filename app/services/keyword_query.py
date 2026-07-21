"""Query normalization and parsing for keyword (lexical) search.

This module contains the pure, deterministic, offline text processing used by
keyword search. It is intentionally free of any database, network, or embedding
dependency so it can be unit-tested in isolation and reused by both the
PostgreSQL and SQLite code paths.

The normalizer preserves financial signals that a naive text cleaner would
destroy: years, decimals, percentages, currency amounts, hyphenated terms,
parenthetical negatives, and explicit quoted phrases. Parsing extracts the
distinct signal categories (word tokens, quoted phrases, years, and numeric
cores) that ranking and match-type classification depend on.
"""

import re
import unicodedata
from dataclasses import dataclass

# A deliberately small English stop-word set. Keeping it minimal avoids dropping
# financially meaningful terms while still preventing trivial words from
# dominating token-overlap scoring.
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "is",
        "of",
        "on",
        "or",
        "the",
        "to",
        "was",
        "were",
        "with",
    }
)

# Smart quotes and other unicode punctuation normalized to ASCII equivalents so
# that quoted-phrase detection and token matching behave predictably.
_SMART_QUOTES = {
    "\u201c": '"',
    "\u201d": '"',
    "\u2018": "'",
    "\u2019": "'",
    "\u2032": "'",
    "\u2033": '"',
    "\u2013": "-",
    "\u2014": "-",
}

_WHITESPACE_RE = re.compile(r"\s+")
_QUOTED_PHRASE_RE = re.compile(r'"([^"]+)"')
_WORD_TOKEN_RE = re.compile(r"[a-z][a-z0-9]*(?:-[a-z0-9]+)*")
_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_NUMERIC_RE = re.compile(
    r"""
    \(?                     # optional opening paren (parenthetical negative)
    [$\u20ac\u00a3]?        # optional currency symbol ($, EUR, GBP)
    \s?
    \d[\d,]*                # integer part with optional thousands separators
    (?:\.\d+)?              # optional decimal part
    %?                      # optional percent sign
    \)?                     # optional closing paren
    """,
    re.VERBOSE,
)
_NUMERIC_CORE_STRIP_RE = re.compile(r"[^\d.]")

# Minimum length for a word token to be eligible for prefix matching, so that
# very short fragments do not match an overly broad set of terms.
_MIN_PREFIX_LENGTH = 4


@dataclass(frozen=True)
class ParsedQuery:
    """A validated, normalized keyword query split into signal categories."""

    normalized: str
    tokens: tuple[str, ...] = ()
    phrases: tuple[str, ...] = ()
    years: tuple[str, ...] = ()
    numeric_cores: tuple[str, ...] = ()
    prefix_tokens: tuple[str, ...] = ()


def normalize_query(raw: str) -> str:
    """Return a cleaned query string with financial signals preserved.

    Applies Unicode NFKC normalization, maps smart quotes and dashes to ASCII,
    collapses runs of whitespace to a single space, and trims. Years, decimals,
    percentages, currency symbols, hyphens, parentheses, and quoted phrases are
    intentionally left intact.
    """
    text = unicodedata.normalize("NFKC", raw)
    text = "".join(_SMART_QUOTES.get(char, char) for char in text)
    text = _WHITESPACE_RE.sub(" ", text)
    return text.strip()


def _numeric_core(value: str) -> str:
    """Return the comparable digits-and-decimal core of a numeric token."""
    core = _NUMERIC_CORE_STRIP_RE.sub("", value)
    # Collapse a trailing decimal point left by stripping (e.g. "12." -> "12").
    core = core.rstrip(".")
    return core


def numeric_cores_in_text(text: str) -> set[str]:
    """Return the set of normalized numeric cores appearing in ``text``."""
    cores: set[str] = set()
    for match in _NUMERIC_RE.finditer(text):
        core = _numeric_core(match.group(0))
        if core:
            cores.add(core)
    return cores


def years_in_text(text: str) -> set[str]:
    """Return the set of four-digit years appearing in ``text``."""
    return set(_YEAR_RE.findall(text))


def tokenize(text: str) -> list[str]:
    """Return lowercase word tokens from ``text`` (hyphenated terms preserved)."""
    return _WORD_TOKEN_RE.findall(text.lower())


def parse_query(normalized: str) -> ParsedQuery:
    """Split a normalized query into its distinct search-signal categories."""
    lowered = normalized.lower()

    phrases: list[str] = []
    seen_phrases: set[str] = set()
    for match in _QUOTED_PHRASE_RE.finditer(lowered):
        phrase = _WHITESPACE_RE.sub(" ", match.group(1)).strip()
        if phrase and phrase not in seen_phrases:
            seen_phrases.add(phrase)
            phrases.append(phrase)

    tokens: list[str] = []
    seen_tokens: set[str] = set()
    for token in tokenize(lowered):
        if token in _STOPWORDS or token in seen_tokens:
            continue
        seen_tokens.add(token)
        tokens.append(token)

    years: list[str] = []
    seen_years: set[str] = set()
    for year in _YEAR_RE.findall(normalized):
        if year not in seen_years:
            seen_years.add(year)
            years.append(year)

    numeric_cores: list[str] = []
    seen_cores: set[str] = set()
    for match in _NUMERIC_RE.finditer(normalized):
        core = _numeric_core(match.group(0))
        # Years are tracked separately; treating them as generic numbers too
        # would double-count the same token in ranking.
        if core and core not in seen_cores and core not in seen_years:
            seen_cores.add(core)
            numeric_cores.append(core)

    prefix_tokens = tuple(token for token in tokens if len(token) >= _MIN_PREFIX_LENGTH)

    return ParsedQuery(
        normalized=normalized,
        tokens=tuple(tokens),
        phrases=tuple(phrases),
        years=tuple(years),
        numeric_cores=tuple(numeric_cores),
        prefix_tokens=prefix_tokens,
    )


def lexical_base_score(parsed: ParsedQuery, searchable_text: str) -> float:
    """Return a deterministic token-overlap base score in ``[0, 1]``.

    This is the SQLite-only lexical approximation used by the test suite. It is
    the fraction of distinct query word tokens that appear in the searchable
    text. It is **not** equivalent to PostgreSQL's ``ts_rank_cd`` and exists
    solely so keyword search can be exercised offline without a live database.
    """
    if not parsed.tokens:
        return 0.0
    text_tokens = set(tokenize(searchable_text))
    matched = sum(1 for token in parsed.tokens if token in text_tokens)
    return matched / len(parsed.tokens)
