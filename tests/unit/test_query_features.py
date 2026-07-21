"""Unit tests for deterministic query-feature extraction."""

from app.services.query_features import extract_query_features


def test_extracts_single_and_multiple_years() -> None:
    assert extract_query_features("revenue in 2025").years == (2025,)
    assert extract_query_features("compare 2024 and 2025").years == (2024, 2025)


def test_extracts_financial_phrases() -> None:
    features = extract_query_features("compare revenue and net income")
    assert "revenue" in features.financial_terms
    assert "net income" in features.financial_terms


def test_extracts_percentages() -> None:
    features = extract_query_features("what was the 12.5% margin")
    assert features.percentages == ("12.5%",)


def test_extracts_currency_values() -> None:
    features = extract_query_features("revenue of $4.8 million")
    assert features.currency_values == ("$4.8",)


def test_currency_and_percent_excluded_from_numbers() -> None:
    features = extract_query_features("revenue $4.8 up 12.5% in 2025")
    # 4.8 (currency) and 12.5 (percent) and 2025 (year) are not plain numbers.
    assert features.numbers == ()


def test_extracts_plain_numbers() -> None:
    features = extract_query_features("top 5 segments")
    assert "5" in features.numbers


def test_comparison_markers() -> None:
    features = extract_query_features("compare revenue between 2024 and 2025")
    assert "compare" in features.comparison_markers
    assert "between" in features.comparison_markers


def test_calculation_markers() -> None:
    features = extract_query_features("what was the revenue growth percentage")
    assert "percentage" in features.calculation_markers


def test_trend_markers() -> None:
    features = extract_query_features("how has debt changed over time")
    assert "over time" in features.trend_markers


def test_definition_markers() -> None:
    features = extract_query_features("what is deferred revenue")
    assert "what is" in features.definition_markers


def test_risk_markers() -> None:
    features = extract_query_features("what are the main business risks")
    assert "risks" in features.risk_markers


def test_summary_markers() -> None:
    features = extract_query_features("summarize the liquidity section")
    assert "summarize" in features.summary_markers


def test_table_lookup_markers() -> None:
    features = extract_query_features("what was total revenue")
    assert "what was" in features.table_lookup_markers
    assert "total" in features.table_lookup_markers


def test_unicode_normalization_and_smart_quotes() -> None:
    features = extract_query_features("\u201cnet income\u201d in \uff12\uff10\uff12\uff15")
    assert features.years == (2025,)
    assert "net income" in features.phrases


def test_empty_query() -> None:
    features = extract_query_features("   ")
    assert features.normalized == ""
    assert features.years == ()
    assert features.financial_terms == ()
