"""Unit tests for table cell/row normalization."""

from app.parsers.tables.normalizer import (
    detect_currency,
    detect_units,
    normalize_cell,
    normalize_rows,
)


def test_normalize_cell_collapses_whitespace_and_nfkc():
    assert normalize_cell("  Total   Assets ") == "Total Assets"
    assert normalize_cell("Ｒｅｖｅｎｕｅ") == "Revenue"


def test_normalize_cell_merges_multiline():
    assert normalize_cell("Cash and\nequivalents") == "Cash and equivalents"


def test_normalize_cell_handles_none():
    assert normalize_cell(None) == ""


def test_normalize_rows_drops_empty_rows_and_columns():
    raw = [
        ["Metric", "2023", None],
        [None, None, None],
        ["Revenue", "12.4", None],
    ]
    rows, warnings = normalize_rows(raw)
    assert rows == [["Metric", "2023"], ["Revenue", "12.4"]]


def test_normalize_rows_pads_inconsistent_width():
    raw = [["a", "b", "c"], ["d", "e"]]
    rows, warnings = normalize_rows(raw)
    assert all(len(r) == 3 for r in rows)
    assert "INCONSISTENT_ROW_WIDTH" in warnings


def test_detect_currency():
    assert detect_currency([["Revenue", "$12.4"]]) == "$"
    assert detect_currency([["Revenue", "12.4"]]) is None


def test_detect_units_percent_and_millions():
    assert detect_units([["(in millions)", "12"]]) is not None
    assert detect_units([["Margin percent", "42.5"]]) is not None
