"""Deterministic query-feature extraction for classification and re-ranking.

Pure, offline text analysis with no database, network, embedding, or LLM
dependency. Reuses the Phase 8 keyword-query normalizer and parser for shared
tokenization, then layers on financial-domain signals: years, numbers,
percentages, currency values, a focused financial-term dictionary, and
query-intent marker phrases. All regular expressions and phrase tables are
module-level (compiled once) so extraction runs in linear time.
"""

import re
from dataclasses import dataclass

from app.services.keyword_query import normalize_query, parse_query, tokenize

# A focused, testable financial-term dictionary. It is intentionally not
# exhaustive; it covers the common metrics and statement concepts used to bias
# retrieval and re-ranking. Multi-word phrases are matched as whole phrases.
FINANCIAL_TERMS: tuple[str, ...] = (
    "cash and cash equivalents",
    "free cash flow",
    "cash flow",
    "net income",
    "gross profit",
    "gross margin",
    "operating income",
    "operating margin",
    "operating expenses",
    "earnings per share",
    "capital expenditure",
    "interest expense",
    "tax expense",
    "accounts receivable",
    "risk factors",
    "deferred revenue",
    "net sales",
    "revenue",
    "liabilities",
    "assets",
    "equity",
    "expenses",
    "liquidity",
    "inventory",
    "debt",
    "goodwill",
    "dividends",
    "profitability",
)

# Intent-marker phrases per query category. Order within a category does not
# matter; matching is whole-phrase and case-insensitive.
_MARKERS: dict[str, tuple[str, ...]] = {
    "comparison": (
        "compare",
        "comparison",
        "versus",
        "vs",
        "between",
        "difference",
        "compared to",
        "higher than",
        "lower than",
        "increase from",
        "decrease from",
    ),
    "calculation": (
        "calculate",
        "calculation",
        "percentage",
        "percent",
        "ratio",
        "growth rate",
        "growth percentage",
        "how many times",
        "what percentage",
    ),
    "trend": (
        "trend",
        "over time",
        "historical",
        "year over year",
        "year-over-year",
        "increased",
        "decreased",
        "grew",
        "declined",
        "rising",
        "falling",
    ),
    "definition": (
        "define",
        "definition",
        "meaning",
        "means",
        "refers to",
        "what is",
        "what are",
        "what does",
    ),
    "risk": (
        "risk factors",
        "risks",
        "risk",
        "uncertainty",
        "exposure",
        "threat",
    ),
    "summary": (
        "summarize",
        "summary",
        "overview",
        "key points",
        "highlights",
        "main findings",
    ),
    "table_lookup": (
        "what was",
        "how much",
        "how many",
        "total",
        "amount of",
    ),
}

_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_PERCENT_RE = re.compile(r"\d+(?:\.\d+)?\s*%")
_CURRENCY_RE = re.compile(r"[$\u20ac\u00a3]\s?\d[\d,]*(?:\.\d+)?")
_NUMBER_RE = re.compile(r"\b\d[\d,]*(?:\.\d+)?\b")

_FINANCIAL_TERM_RES: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (term, re.compile(rf"(?<!\w){re.escape(term)}(?!\w)")) for term in FINANCIAL_TERMS
)
_MARKER_RES: dict[str, tuple[tuple[str, re.Pattern[str]], ...]] = {
    category: tuple(
        (marker, re.compile(rf"(?<!\w){re.escape(marker)}(?!\w)")) for marker in markers
    )
    for category, markers in _MARKERS.items()
}


@dataclass(frozen=True)
class QueryFeatures:
    """Deterministic financial-query features extracted from raw text."""

    normalized: str
    tokens: tuple[str, ...]
    phrases: tuple[str, ...]
    years: tuple[int, ...]
    numbers: tuple[str, ...]
    percentages: tuple[str, ...]
    currency_values: tuple[str, ...]
    financial_terms: tuple[str, ...]
    comparison_markers: tuple[str, ...]
    calculation_markers: tuple[str, ...]
    trend_markers: tuple[str, ...]
    definition_markers: tuple[str, ...]
    risk_markers: tuple[str, ...]
    summary_markers: tuple[str, ...]
    table_lookup_markers: tuple[str, ...]


def _matched(patterns: tuple[tuple[str, re.Pattern[str]], ...], text: str) -> tuple[str, ...]:
    """Return the labels whose compiled pattern matches ``text`` (stable order)."""
    return tuple(label for label, pattern in patterns if pattern.search(text))


def extract_financial_terms(normalized_lower: str) -> tuple[str, ...]:
    """Return the financial dictionary terms present in the normalized query."""
    return _matched(_FINANCIAL_TERM_RES, normalized_lower)


def extract_query_features(query: str) -> QueryFeatures:
    """Return the deterministic feature set for a raw query string."""
    normalized = normalize_query(query)
    lowered = normalized.lower()
    parsed = parse_query(normalized)

    years = tuple(int(match) for match in _YEAR_RE.findall(normalized))
    percentages = tuple(_PERCENT_RE.findall(normalized))
    currency_values = tuple(match.strip() for match in _CURRENCY_RE.findall(normalized))

    # Numbers exclude years and the numeric parts of percentages/currency values.
    without_pct_currency = _CURRENCY_RE.sub(" ", _PERCENT_RE.sub(" ", normalized))
    year_strings = {str(year) for year in years}
    numbers = tuple(
        token.replace(",", "")
        for token in _NUMBER_RE.findall(without_pct_currency)
        if token not in year_strings
    )

    markers = {category: _matched(patterns, lowered) for category, patterns in _MARKER_RES.items()}

    return QueryFeatures(
        normalized=normalized,
        tokens=tuple(parsed.tokens),
        phrases=tuple(parsed.phrases),
        years=years,
        numbers=numbers,
        percentages=percentages,
        currency_values=currency_values,
        financial_terms=extract_financial_terms(lowered),
        comparison_markers=markers["comparison"],
        calculation_markers=markers["calculation"],
        trend_markers=markers["trend"],
        definition_markers=markers["definition"],
        risk_markers=markers["risk"],
        summary_markers=markers["summary"],
        table_lookup_markers=markers["table_lookup"],
    )


def tokens_in(text: str) -> set[str]:
    """Return the lowercase word-token set of ``text`` (re-exported for callers)."""
    return set(tokenize(text))
