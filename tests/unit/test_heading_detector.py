"""Unit tests for heading detection."""

from app.parsers.header_footer_detector import detect_headers_footers
from app.parsers.heading_detector import detect_headings
from app.parsers.layout_utils import order_blocks
from app.parsers.pdf_parser import parse_pdf
from app.parsers.types import AnalysisConfig
from tests.fixtures import pdf_factory as pf


def _prepare(tmp_path, data):
    path = tmp_path / "h.pdf"
    path.write_bytes(data)
    parsed = parse_pdf(path, max_pages=500)
    config = AnalysisConfig()
    for page in parsed.pages:
        order_blocks(page.blocks, page.width)
    detect_headers_footers(parsed.pages, config)
    detect_headings(parsed.pages, config)
    return parsed


def test_heading_detected_and_body_not(tmp_path) -> None:
    parsed = _prepare(tmp_path, pf.heading_pdf())
    blocks = parsed.pages[0].blocks
    headings = [b for b in blocks if b.is_heading]
    assert any("Risk Factors" in b.text for b in headings)
    # The narrative body is not a heading.
    body = [b for b in blocks if "company reported" in b.text]
    assert body and not body[0].is_heading


def test_heading_has_level_and_confidence(tmp_path) -> None:
    parsed = _prepare(tmp_path, pf.heading_pdf())
    heading = next(b for b in parsed.pages[0].blocks if b.is_heading)
    assert heading.heading_level in (1, 2)
    assert 0.0 < heading.heading_confidence <= 1.0
