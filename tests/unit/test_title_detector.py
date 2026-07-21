"""Unit tests for table-title detection."""

from app.parsers.tables.title_detector import detect_title


def _block(text, y0, y1, is_bold=False, is_heading=False):
    return {
        "text": text,
        "x0": 72.0,
        "y0": y0,
        "x1": 400.0,
        "y1": y1,
        "is_bold": is_bold,
        "is_heading": is_heading,
    }


def test_detects_caption_above_table():
    table_bbox = (72.0, 120.0, 400.0, 300.0)
    blocks = [_block("Table 1. Consolidated Statements", 95.0, 110.0, is_heading=True)]
    assert detect_title(table_bbox, blocks) == "Table 1. Consolidated Statements"


def test_ignores_distant_prose():
    table_bbox = (72.0, 400.0, 400.0, 600.0)
    blocks = [_block("Some unrelated paragraph text far above", 50.0, 65.0)]
    assert detect_title(table_bbox, blocks) is None


def test_returns_none_without_blocks():
    assert detect_title((72.0, 120.0, 400.0, 300.0), []) is None
