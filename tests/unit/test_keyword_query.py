"""Unit tests for keyword-query normalization and parsing."""

from app.services.keyword_query import (
    lexical_base_score,
    normalize_query,
    numeric_cores_in_text,
    parse_query,
    tokenize,
    years_in_text,
)


def test_normalize_trims_and_collapses_whitespace() -> None:
    assert normalize_query("  net   income  ") == "net income"


def test_normalize_empty_and_whitespace_only() -> None:
    assert normalize_query("") == ""
    assert normalize_query("   \t\n ") == ""


def test_normalize_converts_smart_quotes_and_dashes() -> None:
    assert normalize_query("\u201cnet income\u201d") == '"net income"'
    assert normalize_query("2024\u20132025") == "2024-2025"


def test_normalize_applies_nfkc() -> None:
    # Fullwidth digits normalize to ASCII digits under NFKC.
    assert normalize_query("\uff12\uff10\uff12\uff15") == "2025"


def test_normalize_preserves_financial_punctuation() -> None:
    text = normalize_query("revenue $4.8 million, up 12.5% (net (125))")
    assert "$4.8" in text
    assert "12.5%" in text
    assert "(125)" in text


def test_parse_extracts_tokens_without_stopwords() -> None:
    parsed = parse_query(normalize_query("the net income of the company"))
    assert parsed.tokens == ("net", "income", "company")


def test_parse_extracts_quoted_phrase() -> None:
    parsed = parse_query(normalize_query('"net income" growth'))
    assert parsed.phrases == ("net income",)
    assert "growth" in parsed.tokens


def test_parse_extracts_years() -> None:
    parsed = parse_query(normalize_query("compare 2024 and 2025 results"))
    assert parsed.years == ("2024", "2025")


def test_parse_years_excluded_from_numeric_cores() -> None:
    parsed = parse_query(normalize_query("net income 2025"))
    assert parsed.years == ("2025",)
    assert parsed.numeric_cores == ()


def test_parse_numeric_cores_normalize_currency_percent_parens() -> None:
    parsed = parse_query(normalize_query("revenue $1,250.50 up 12.5% loss (125)"))
    assert set(parsed.numeric_cores) == {"1250.50", "12.5", "125"}


def test_parse_prefix_tokens_require_min_length() -> None:
    parsed = parse_query(normalize_query("net revenue tax"))
    # "tax" (3 chars) is excluded; "net" (3) excluded; "revenue" (7) included.
    assert "revenue" in parsed.prefix_tokens
    assert "tax" not in parsed.prefix_tokens


def test_tokenize_preserves_hyphenated_terms() -> None:
    assert "operating-margin" in tokenize("Operating-Margin improved")


def test_numeric_cores_in_text() -> None:
    cores = numeric_cores_in_text("revenue was $4.8 million and margin 12.5%")
    assert "4.8" in cores
    assert "12.5" in cores


def test_years_in_text() -> None:
    assert years_in_text("fiscal 2024 and 2025") == {"2024", "2025"}


def test_lexical_base_score_full_and_partial() -> None:
    parsed = parse_query(normalize_query("net income growth"))
    assert lexical_base_score(parsed, "net income growth accelerated") == 1.0
    assert lexical_base_score(parsed, "net income only") == 2 / 3


def test_lexical_base_score_no_tokens_is_zero() -> None:
    parsed = parse_query(normalize_query("2025"))
    assert parsed.tokens == ()
    assert lexical_base_score(parsed, "anything 2025") == 0.0
