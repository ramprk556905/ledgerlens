"""Unit tests for header detection and flattening."""

from app.parsers.tables.header_detector import detect_headers, flatten_headers


def test_flatten_single_level_headers():
    assert flatten_headers([["Metric", "2023", "2024"]]) == ["Metric", "2023", "2024"]


def test_flatten_multi_level_headers():
    rows = [["", "Fiscal", "Fiscal"], ["Metric", "2023", "2024"]]
    assert flatten_headers(rows) == ["Metric", "Fiscal - 2023", "Fiscal - 2024"]


def test_detect_headers_single_row():
    rows = [["Metric", "2023", "2024"], ["Revenue", "12.4", "14.6"]]
    header_rows, flat, body, warnings = detect_headers(rows)
    assert header_rows == [["Metric", "2023", "2024"]]
    assert flat == ["Metric", "2023", "2024"]
    assert body == [["Revenue", "12.4", "14.6"]]


def test_detect_headers_missing_header_all_numeric():
    rows = [["1", "2"], ["3", "4"]]
    header_rows, flat, body, warnings = detect_headers(rows)
    assert header_rows == []
    assert "MISSING_HEADER" in warnings
    assert body == rows
