"""Unit tests for multi-page table continuation detection."""

from app.parsers.tables.continuation_detector import detect_continuations
from app.parsers.tables.types import ExtractedTable, PageContext, TableConfig

CONFIG = TableConfig()


def _table(page, index, headers, bbox) -> ExtractedTable:
    return ExtractedTable(
        page_number=page,
        section_title=None,
        table_index=index,
        table_title=None,
        header_rows=[headers],
        flattened_headers=headers,
        rows=[["a", "b", "c"]],
        markdown_content="",
        raw_text="",
        bbox=bbox,
        extraction_method="pdfplumber_lines",
        extraction_confidence=0.9,
        warnings=[],
        row_count=1,
        column_count=len(headers),
        units=None,
        currency=None,
        fingerprint=f"fp-{page}-{index}",
    )


def test_detects_continuation_across_pages():
    headers = ["Metric", "2023", "2024"]
    first = _table(1, 0, headers, (72, 700, 400, 780))
    second = _table(2, 0, headers, (72, 20, 400, 100))
    contexts = {
        1: PageContext(page_number=1, width=612, height=792),
        2: PageContext(page_number=2, width=612, height=792),
    }
    detect_continuations([first, second], contexts, CONFIG)
    assert second.is_continuation
    assert second.continuation_parent_index == 0
    assert "POSSIBLE_CONTINUATION" in second.warnings


def test_no_continuation_when_headers_differ():
    first = _table(1, 0, ["A", "B", "C"], (72, 700, 400, 780))
    second = _table(2, 0, ["X", "Y", "Z"], (72, 20, 400, 100))
    contexts = {
        1: PageContext(page_number=1, width=612, height=792),
        2: PageContext(page_number=2, width=612, height=792),
    }
    detect_continuations([first, second], contexts, CONFIG)
    assert not second.is_continuation
