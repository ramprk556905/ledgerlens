"""Unit tests for the rule-based query classifier."""

from app.services.query_classifier import QueryType, RuleBasedQueryClassifier

classifier = RuleBasedQueryClassifier()


def _type(query: str) -> QueryType:
    return classifier.classify(query).query_type


def test_table_lookup() -> None:
    assert _type("What was revenue in 2025?") is QueryType.TABLE_LOOKUP


def test_comparison() -> None:
    assert _type("Compare revenue in 2024 and 2025.") is QueryType.COMPARISON


def test_comparison_via_multiple_years_without_marker() -> None:
    assert _type("revenue 2024 2025") is QueryType.COMPARISON


def test_calculation() -> None:
    assert _type("What was the revenue growth percentage?") is QueryType.CALCULATION


def test_trend() -> None:
    assert _type("What is the revenue trend?") is QueryType.TREND


def test_definition() -> None:
    assert _type("What is deferred revenue?") is QueryType.DEFINITION
    assert _type("Define goodwill.") is QueryType.DEFINITION


def test_risk_analysis() -> None:
    assert _type("What are the main business risks?") is QueryType.RISK_ANALYSIS


def test_summary() -> None:
    assert _type("Summarize the liquidity section.") is QueryType.SUMMARY


def test_narrative_default() -> None:
    assert _type("Why did operating expenses grow so much") is QueryType.NARRATIVE


def test_priority_calculation_beats_comparison_and_lookup() -> None:
    query = "What was the percentage increase in revenue between 2024 and 2025?"
    assert _type(query) is QueryType.CALCULATION


def test_metric_lookup_not_classified_as_definition() -> None:
    # "What is ... 2025?" is a metric lookup, not a definition.
    assert _type("What is revenue in 2025?") is QueryType.TABLE_LOOKUP


def test_trend_beats_definition_for_what_is_trend() -> None:
    assert _type("What is the revenue trend over time?") is QueryType.TREND


def test_requires_table_flags() -> None:
    assert classifier.classify("What was revenue in 2025?").requires_table is True
    assert classifier.classify("Compare 2024 and 2025 revenue").requires_table is True
    assert classifier.classify("Calculate operating margin").requires_table is True
    assert classifier.classify("What is goodwill?").requires_table is False


def test_requires_calculation_flag() -> None:
    assert classifier.classify("Calculate operating margin").requires_calculation is True
    assert classifier.classify("What was revenue in 2025?").requires_calculation is False


def test_confidence_range_and_strength() -> None:
    strong = classifier.classify("Compare revenue in 2024 and 2025.")
    weak = classifier.classify("Why did operating expenses grow")
    assert 0.85 <= strong.confidence <= 0.95
    assert weak.confidence == 0.5
    for classification in (strong, weak):
        assert 0.0 <= classification.confidence <= 1.0


def test_detected_years_and_terms_exposed() -> None:
    classification = classifier.classify("Compare revenue and net income between 2024 and 2025")
    assert classification.years == (2024, 2025)
    assert "revenue" in classification.financial_terms
    assert "net income" in classification.financial_terms


def test_deterministic_repeated_classification() -> None:
    query = "Compare revenue in 2024 and 2025."
    first = classifier.classify(query)
    second = classifier.classify(query)
    assert first == second


def test_ambiguous_query_is_stable() -> None:
    # Contains a definition marker and a metric but no number -> definition.
    assert _type("What is operating margin?") is QueryType.DEFINITION
