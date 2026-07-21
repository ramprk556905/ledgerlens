"""Unit tests for validation and confidence scoring."""

from app.parsers.tables.confidence import compute_confidence
from app.parsers.tables.types import NormalizedTable, TableConfig
from app.parsers.tables.validator import validate_table

CONFIG = TableConfig()


def _table(header_rows, rows, warnings=None, engine_score=0.8) -> NormalizedTable:
    body_width = max([len(r) for r in (header_rows + rows)], default=0)
    return NormalizedTable(
        header_rows=header_rows,
        flattened_headers=header_rows[0] if header_rows else [],
        rows=rows,
        row_count=len(rows),
        column_count=body_width,
        units=None,
        currency=None,
        bbox=(0, 0, 100, 100),
        extraction_method="pdfplumber_lines",
        engine_score=engine_score,
        warnings=warnings or [],
    )


def test_validate_accepts_real_table():
    t = _table([["Metric", "2023"]], [["Revenue", "12.4"], ["Profit", "2.1"]])
    result = validate_table(t, CONFIG)
    assert result.is_valid


def test_validate_rejects_empty():
    t = _table([], [])
    assert not validate_table(t, CONFIG).is_valid


def test_validate_rejects_prose():
    t = _table(
        [],
        [["This is a long narrative sentence with many words and no columns"]],
    )
    assert not validate_table(t, CONFIG).is_valid


def test_validate_rejects_bullet_list():
    t = _table([], [["\u2022", "First item"], ["\u2022", "Second item"]])
    assert not validate_table(t, CONFIG).is_valid


def test_validate_reports_empty_cell_warning():
    t = _table([["Metric", "2023"]], [["Revenue", ""], ["Profit", "2.1"]])
    result = validate_table(t, CONFIG)
    assert result.is_valid
    assert "EMPTY_CELLS" in result.warnings


def test_confidence_higher_for_clean_table():
    clean = _table([["Metric", "2023", "2024"]], [["Revenue", "12.4", "14.6"]])
    messy = _table(
        [["Metric", "2023"]],
        [["Revenue", ""]],
        warnings=["INCONSISTENT_ROW_WIDTH", "EMPTY_CELLS"],
    )
    assert compute_confidence(clean, True) > compute_confidence(messy, False)


def test_confidence_bounded():
    t = _table([["a", "b"]], [["1", "2"]])
    score = compute_confidence(t, True)
    assert 0.0 <= score <= 1.0
