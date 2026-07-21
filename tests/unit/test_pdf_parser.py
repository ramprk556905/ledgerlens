"""Unit tests for the PyMuPDF-based PDF parser."""

import pytest

from app.core.exceptions import AppException
from app.parsers.pdf_parser import parse_pdf
from tests.fixtures import pdf_factory as pf


def _write(tmp_path, name, data):
    path = tmp_path / f"{name}.pdf"
    path.write_bytes(data)
    return path


def test_parse_narrative_pdf(tmp_path) -> None:
    parsed = parse_pdf(_write(tmp_path, "n", pf.simple_narrative_pdf()), max_pages=500)
    assert parsed.page_count == 1
    page = parsed.pages[0]
    assert page.width > 0 and page.height > 0
    assert "company reported" in page.raw_text
    text_blocks = [b for b in page.blocks if b.block_type == "text"]
    assert text_blocks
    assert text_blocks[0].font_size > 0


def test_parse_multi_page_pdf(tmp_path) -> None:
    parsed = parse_pdf(_write(tmp_path, "m", pf.multi_page_pdf(3)), max_pages=500)
    assert parsed.page_count == 3
    assert [p.page_number for p in parsed.pages] == [1, 2, 3]


def test_parse_missing_file_raises(tmp_path) -> None:
    with pytest.raises(AppException) as exc:
        parse_pdf(tmp_path / "does_not_exist.pdf", max_pages=500)
    assert exc.value.code == "DOCUMENT_FILE_NOT_FOUND"


def test_parse_too_many_pages(tmp_path) -> None:
    with pytest.raises(AppException) as exc:
        parse_pdf(_write(tmp_path, "m", pf.multi_page_pdf(3)), max_pages=1)
    assert exc.value.code == "PDF_TOO_MANY_PAGES"
    assert exc.value.status_code == 422


def test_parse_corrupted_pdf(tmp_path) -> None:
    with pytest.raises(AppException) as exc:
        parse_pdf(_write(tmp_path, "c", pf.corrupted_pdf()), max_pages=500)
    assert exc.value.code == "PDF_OPEN_FAILED"


def test_parse_image_only_pdf(tmp_path) -> None:
    with pytest.raises(AppException) as exc:
        parse_pdf(_write(tmp_path, "i", pf.image_only_pdf()), max_pages=500)
    assert exc.value.code == "PDF_TEXT_NOT_FOUND"
    assert exc.value.status_code == 422
