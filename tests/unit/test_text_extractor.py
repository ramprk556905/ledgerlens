"""Unit tests for text normalization and hyphenation."""

from app.parsers.text_extractor import (
    dehyphenate,
    join_paragraph_lines,
    normalize_for_repetition,
    normalize_inline_whitespace,
)


def test_normalize_inline_whitespace_collapses_spaces_keeps_newlines() -> None:
    result = normalize_inline_whitespace("a   b\tc\nd    e")
    assert result == "a b c\nd e"


def test_dehyphenate_merges_line_wrap() -> None:
    assert dehyphenate("inter-\nnational") == "international"


def test_dehyphenate_preserves_meaningful_hyphens() -> None:
    assert dehyphenate("year-over-year growth") == "year-over-year growth"
    assert dehyphenate("non-GAAP measures") == "non-GAAP measures"
    assert dehyphenate("Form 10-K filing") == "Form 10-K filing"


def test_join_paragraph_lines_flows_text() -> None:
    text = "The revenue grew\nsignificantly this\nyear."
    assert join_paragraph_lines(text) == "The revenue grew significantly this year."


def test_join_paragraph_lines_applies_dehyphenation() -> None:
    assert join_paragraph_lines("multi-\nnational firm") == "multinational firm"


def test_normalize_for_repetition_masks_digits() -> None:
    assert normalize_for_repetition("Page 12") == normalize_for_repetition("Page 34")
    assert normalize_for_repetition("Page 12") == "page #"
