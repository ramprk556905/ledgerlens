"""Unit tests for table-summary validation, search text, and fallback helpers."""

from app.services.summary_validation import (
    build_fallback_summary,
    build_search_text,
    extract_numeric_cores,
    table_numeric_cores,
    validate_summary_values,
)

HEADERS = ["Metric", "2024", "2025"]
ROWS = [
    ["Revenue", "$12.4 billion", "$14.6 billion"],
    ["Net income", "2.1B", "2.8B"],
    ["Margin", "16.9%", "19.2%"],
]


def test_extract_numeric_cores_normalizes_scales_and_symbols():
    cores = extract_numeric_cores("Revenue rose from $12.4 billion to 14.6B, up 19.2% in 2025.")
    assert "12.4b" in cores
    assert "14.6b" in cores
    assert "19.2%" in cores
    assert "2025" in cores


def test_extract_numeric_cores_handles_commas_and_parentheses():
    cores = extract_numeric_cores("Total was $1,234.5 and the change was (12.4).")
    assert "1234.5" in cores
    assert "12.4" in cores


def test_table_numeric_cores_collects_all_cells():
    cores = table_numeric_cores(HEADERS, ROWS)
    assert {"12.4b", "14.6b", "2.1b", "2.8b", "16.9%", "19.2%", "2024", "2025"} <= cores


def test_validate_summary_accepts_values_present_in_table():
    summary = "Revenue increased from 12.4 billion to 14.6 billion between 2024 and 2025."
    is_valid, warnings = validate_summary_values(summary, HEADERS, ROWS)
    assert is_valid is True
    assert warnings == []


def test_validate_summary_rejects_invented_values():
    summary = "Revenue grew by 2.2 billion, reaching 99.9 billion in 2025."
    is_valid, warnings = validate_summary_values(summary, HEADERS, ROWS)
    assert is_valid is False
    assert warnings and "99.9b" in warnings[0]


def test_validate_summary_ignores_trivial_numbers():
    summary = "The table has 2 columns of data covering 2024 and 2025."
    is_valid, _ = validate_summary_values(summary, HEADERS, ROWS)
    assert is_valid is True


def test_build_search_text_includes_title_headers_rows_and_summary():
    search = build_search_text(
        table_title="Income Statement",
        section_title="Financials",
        flattened_headers=HEADERS,
        rows=ROWS,
        units="billions",
        currency="$",
        summary_text="Revenue increased year over year.",
    )
    assert "Income Statement" in search
    assert "Financials" in search
    assert "Metric" in search
    assert "Revenue" in search
    assert "Revenue increased year over year." in search


def test_build_fallback_summary_is_valid_by_construction():
    fallback = build_fallback_summary(
        table_title="Income Statement",
        section_title="Financials",
        flattened_headers=HEADERS,
        rows=ROWS,
        units="billions",
        currency="$",
    )
    assert "Income Statement" in fallback
    is_valid, warnings = validate_summary_values(fallback, HEADERS, ROWS)
    assert is_valid is True
    assert warnings == []


def test_build_fallback_summary_handles_empty_table():
    fallback = build_fallback_summary(
        table_title=None,
        section_title=None,
        flattened_headers=[],
        rows=[],
        units=None,
        currency=None,
    )
    assert fallback.strip()
