"""Unit tests for header/footer and page-number detection."""

from app.parsers.header_footer_detector import detect_headers_footers
from app.parsers.layout_utils import order_blocks
from app.parsers.pdf_parser import parse_pdf
from app.parsers.types import AnalysisConfig
from tests.fixtures import pdf_factory as pf


def _parse(tmp_path, data):
    path = tmp_path / "hf.pdf"
    path.write_bytes(data)
    parsed = parse_pdf(path, max_pages=500)
    for page in parsed.pages:
        order_blocks(page.blocks, page.width)
    return parsed


def test_repeated_header_and_page_numbers_flagged(tmp_path) -> None:
    parsed = _parse(tmp_path, pf.header_footer_pdf(3))
    detect_headers_footers(parsed.pages, AnalysisConfig())

    for page in parsed.pages:
        flagged_text = [b.text for b in page.blocks if b.is_header_footer]
        assert any("ACME CORPORATION" in t for t in flagged_text)
        # The numeric footer should be flagged as a page number.
        assert any(t.strip().isdigit() for t in flagged_text)


def test_body_not_flagged(tmp_path) -> None:
    parsed = _parse(tmp_path, pf.header_footer_pdf(3))
    detect_headers_footers(parsed.pages, AnalysisConfig())
    for page in parsed.pages:
        body_blocks = [
            b for b in page.blocks if "company reported" in b.text and not b.is_header_footer
        ]
        assert body_blocks


def test_raw_text_preserved(tmp_path) -> None:
    parsed = _parse(tmp_path, pf.header_footer_pdf(3))
    detect_headers_footers(parsed.pages, AnalysisConfig())
    # Raw text is never mutated by detection, so the header remains present.
    assert "ACME CORPORATION" in parsed.pages[0].raw_text
