"""Unit tests for layout ordering and column detection."""

from app.parsers.analyzer import analyze_document
from app.parsers.layout_utils import order_blocks
from app.parsers.pdf_parser import parse_pdf
from app.parsers.types import AnalysisConfig, TextBlock
from tests.fixtures import pdf_factory as pf


def _block(index, x0, y0, x1, y1, text="body text here") -> TextBlock:
    return TextBlock(
        block_index=index,
        block_type="text",
        text=text,
        bbox=(x0, y0, x1, y1),
        font_size=11.0,
        font_name="helv",
        is_bold=False,
        line_count=1,
    )


def test_single_column_orders_top_to_bottom() -> None:
    blocks = [_block(0, 72, 300, 540, 340), _block(1, 72, 100, 540, 140)]
    ordered = order_blocks(blocks, page_width=612)
    assert [b.block_index for b in ordered] == [1, 0]
    assert [b.reading_order for b in ordered] == [0, 1]


def test_two_column_orders_left_then_right() -> None:
    blocks = [
        _block(0, 72, 100, 280, 200),
        _block(1, 72, 260, 280, 360),
        _block(2, 330, 100, 540, 200),
        _block(3, 330, 260, 540, 360),
    ]
    ordered = order_blocks(blocks, page_width=612)
    assert [b.block_index for b in ordered] == [0, 1, 2, 3]


def test_two_column_reading_order_end_to_end(tmp_path) -> None:
    path = tmp_path / "twocol.pdf"
    path.write_bytes(pf.two_column_pdf())
    structured = analyze_document(parse_pdf(path, max_pages=500), AnalysisConfig())
    markers = [p.full_text[:2].strip() for p in structured.paragraphs]
    assert markers == ["L1", "L2", "R1", "R2"]
