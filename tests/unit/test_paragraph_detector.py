"""Unit tests for paragraph and table detection."""

from app.parsers.analyzer import analyze_document
from app.parsers.pdf_parser import parse_pdf
from app.parsers.types import AnalysisConfig
from tests.fixtures import pdf_factory as pf


def _analyze(tmp_path, data):
    path = tmp_path / "p.pdf"
    path.write_bytes(data)
    return analyze_document(parse_pdf(path, max_pages=500), AnalysisConfig())


def test_narrative_paragraph_extracted(tmp_path) -> None:
    structured = _analyze(tmp_path, pf.simple_narrative_pdf())
    assert len(structured.paragraphs) == 1
    para = structured.paragraphs[0]
    assert para.page_number == 1
    assert para.paragraph_index == 0
    assert para.token_count > 0
    assert "company reported" in para.full_text


def test_table_like_block_excluded(tmp_path) -> None:
    structured = _analyze(tmp_path, pf.table_like_pdf())
    texts = [p.full_text for p in structured.paragraphs]
    assert all("2023 12.4" not in t for t in texts)
    assert any("company reported" in t for t in texts)


def test_section_association_across_pages(tmp_path) -> None:
    structured = _analyze(tmp_path, pf.sectioned_two_page_pdf())
    assert {p.section_title for p in structured.paragraphs} == {"Management Discussion"}
    assert {p.page_number for p in structured.paragraphs} == {1, 2}


def test_heading_becomes_section_not_paragraph(tmp_path) -> None:
    structured = _analyze(tmp_path, pf.heading_pdf())
    texts = [p.full_text for p in structured.paragraphs]
    assert all(t != "Risk Factors" for t in texts)
    assert structured.paragraphs[0].section_title == "Risk Factors"
