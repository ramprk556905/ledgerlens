"""Deterministic, rule-based query classification.

Classifies a financial question into one of the supported :class:`QueryType`
values using the features extracted by :mod:`app.services.query_features`. The
rules are applied in a fixed priority order so overlapping signals resolve
deterministically, and confidence is a rule-based score (not a calibrated
probability). No LLM or network access is involved; the classifier is a pure
function of the query text.
"""

from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from app.services.query_features import QueryFeatures, extract_query_features


class QueryType(StrEnum):
    """The supported financial query intents."""

    NARRATIVE = "narrative"
    TABLE_LOOKUP = "table_lookup"
    COMPARISON = "comparison"
    CALCULATION = "calculation"
    TREND = "trend"
    DEFINITION = "definition"
    RISK_ANALYSIS = "risk_analysis"
    SUMMARY = "summary"


# Result types that should prefer table summaries and receive numeric bonuses.
_TABLE_ORIENTED = {
    QueryType.TABLE_LOOKUP,
    QueryType.COMPARISON,
    QueryType.CALCULATION,
    QueryType.TREND,
}

_STRONG_BASE = 0.85
_SUPPORT_STEP = 0.05
_MAX_CONFIDENCE = 0.95
_FALLBACK_CONFIDENCE = 0.5


@dataclass(frozen=True)
class QueryClassification:
    """The deterministic outcome of classifying a query."""

    query_type: QueryType
    confidence: float
    years: tuple[int, ...]
    numbers: tuple[str, ...]
    percentages: tuple[str, ...]
    currency_values: tuple[str, ...]
    financial_terms: tuple[str, ...]
    requires_table: bool
    requires_calculation: bool
    matched_indicators: tuple[str, ...]


class QueryClassifier(Protocol):
    """Interface for query classifiers (rule-based today, model-based later)."""

    def classify(self, query: str) -> QueryClassification: ...


def _confidence(strong: bool, supporting: int) -> float:
    """Return a clamped rule-based confidence in ``[0, 1]``."""
    if not strong:
        return _FALLBACK_CONFIDENCE
    return min(_MAX_CONFIDENCE, _STRONG_BASE + _SUPPORT_STEP * max(0, supporting))


class RuleBasedQueryClassifier:
    """Classify queries with a fixed-priority set of deterministic rules.

    Priority (first match wins): calculation, comparison, trend, risk_analysis,
    summary, definition, table_lookup, narrative. This ordering ensures, for
    example, that "What was the percentage increase in revenue between 2024 and
    2025?" classifies as ``calculation`` rather than ``comparison`` or
    ``table_lookup``.
    """

    def classify(self, query: str) -> QueryClassification:
        features = extract_query_features(query)
        query_type, matched, strong, supporting = self._decide(features)
        return QueryClassification(
            query_type=query_type,
            confidence=_confidence(strong, supporting),
            years=features.years,
            numbers=features.numbers,
            percentages=features.percentages,
            currency_values=features.currency_values,
            financial_terms=features.financial_terms,
            requires_table=query_type in _TABLE_ORIENTED,
            requires_calculation=query_type is QueryType.CALCULATION,
            matched_indicators=matched,
        )

    def _decide(self, features: QueryFeatures) -> tuple[QueryType, tuple[str, ...], bool, int]:
        has_number = bool(features.years or features.numbers)
        has_numeric_signal = bool(
            features.years or features.numbers or features.percentages or features.currency_values
        )

        if features.calculation_markers:
            supporting = (
                len(features.financial_terms) + len(features.percentages) + len(features.years)
            )
            matched = (*features.calculation_markers, *features.financial_terms)
            return QueryType.CALCULATION, matched, True, supporting

        if features.comparison_markers or len(features.years) >= 2:
            matched = (
                *features.comparison_markers,
                *([f"{len(features.years)}_years"] if len(features.years) >= 2 else []),
                *features.financial_terms,
            )
            supporting = len(features.years) + len(features.financial_terms)
            return QueryType.COMPARISON, matched, True, supporting

        if features.trend_markers:
            supporting = len(features.financial_terms) + len(features.years)
            matched = (*features.trend_markers, *features.financial_terms)
            return QueryType.TREND, matched, True, supporting

        if features.risk_markers:
            supporting = len(features.risk_markers) - 1
            return QueryType.RISK_ANALYSIS, features.risk_markers, True, supporting

        if features.summary_markers:
            supporting = len(features.summary_markers) - 1
            return QueryType.SUMMARY, features.summary_markers, True, supporting

        # Definition, but not a metric lookup dressed up as "what is ...".
        if features.definition_markers and not (features.financial_terms and has_number):
            supporting = len(features.financial_terms)
            return QueryType.DEFINITION, features.definition_markers, True, supporting

        if features.table_lookup_markers or (features.financial_terms and has_numeric_signal):
            matched = (*features.table_lookup_markers, *features.financial_terms)
            supporting = (
                len(features.years)
                + len(features.numbers)
                + len(features.percentages)
                + len(features.currency_values)
                + len(features.financial_terms)
            )
            return QueryType.TABLE_LOOKUP, matched, True, supporting

        return QueryType.NARRATIVE, (), False, 0
