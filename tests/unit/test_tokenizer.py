"""Tests for the deterministic default tokenizer."""

from app.chunking.tokenizer import (
    RegexWordTokenizer,
    Tokenizer,
    get_default_tokenizer,
    get_tokenizer,
)


def test_default_tokenizer_is_protocol_instance() -> None:
    tokenizer = get_default_tokenizer()
    assert isinstance(tokenizer, Tokenizer)
    assert tokenizer.name == "regex_word"


def test_count_empty_string_is_zero() -> None:
    assert get_default_tokenizer().count("") == 0


def test_count_is_deterministic() -> None:
    tokenizer = RegexWordTokenizer()
    text = "Revenue grew 12.5% to $1,200 in FY2024."
    assert tokenizer.count(text) == tokenizer.count(text)


def test_token_spans_cover_words_and_punctuation() -> None:
    tokenizer = RegexWordTokenizer()
    spans = tokenizer.token_spans("Net income: $5.")
    # Every span must map back to non-empty text within bounds.
    text = "Net income: $5."
    for start, end in spans:
        assert 0 <= start < end <= len(text)
        assert text[start:end].strip()


def test_financial_content_preserved_in_counts() -> None:
    tokenizer = get_default_tokenizer()
    assert tokenizer.count("12.5%") > 0
    assert tokenizer.count("$1,200") > 0
    assert tokenizer.count("-3.14") > 0


def test_unknown_tokenizer_falls_back_to_default() -> None:
    assert get_tokenizer(name="does-not-exist").name == "regex_word"


def test_get_tokenizer_regex_word() -> None:
    assert get_tokenizer(name="regex_word").name == "regex_word"
