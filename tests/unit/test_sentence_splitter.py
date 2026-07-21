"""Tests for offset-preserving sentence and clause splitting."""

from app.chunking.sentence_splitter import split_secondary, split_sentences


def _reconstruct_covers(text: str, spans: list[tuple[int, int]]) -> None:
    """Every span slices real, non-empty text within bounds."""
    for start, end in spans:
        assert 0 <= start < end <= len(text)
        assert text[start:end].strip()


def test_empty_text_returns_no_spans() -> None:
    assert split_sentences("") == []
    assert split_sentences("   ") == []


def test_simple_sentences() -> None:
    text = "Revenue rose. Costs fell. Margins improved."
    spans = split_sentences(text)
    assert len(spans) == 3
    _reconstruct_covers(text, spans)


def test_decimal_not_split() -> None:
    text = "The rate was 3.14 percent this year."
    spans = split_sentences(text)
    assert len(spans) == 1


def test_percentage_not_split() -> None:
    text = "Margin reached 12.5% overall."
    spans = split_sentences(text)
    assert len(spans) == 1


def test_us_abbreviation_not_split() -> None:
    text = "The U.S. market expanded this quarter."
    spans = split_sentences(text)
    assert len(spans) == 1


def test_inc_abbreviation_not_split() -> None:
    text = "Acme Inc. reported strong results."
    spans = split_sentences(text)
    assert len(spans) == 1


def test_enumerator_item_not_split() -> None:
    text = "Item 1A. describes the risk factors."
    spans = split_sentences(text)
    assert len(spans) == 1


def test_no_terminator_single_unit() -> None:
    text = "A paragraph without any terminator"
    spans = split_sentences(text)
    assert spans == [(0, len(text))]


def test_secondary_split_on_colon_and_semicolon() -> None:
    text = "First clause; second clause: third clause"
    spans = split_secondary(text, 0, len(text))
    assert len(spans) == 3
    _reconstruct_covers(text, spans)


def test_secondary_split_returns_absolute_offsets() -> None:
    text = "prefix. First; second"
    start = text.index("First")
    spans = split_secondary(text, start, len(text))
    assert spans[0][0] == start


def test_multiple_terminators_and_closers() -> None:
    text = 'He said "done." Then he left.'
    spans = split_sentences(text)
    assert len(spans) == 2
    _reconstruct_covers(text, spans)
