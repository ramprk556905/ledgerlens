"""Unit tests for the pdfplumber extractor against generated PDFs."""

import io

import pdfplumber

from app.parsers.tables.pdfplumber_extractor import extract_page_tables
from tests.fixtures import pdf_factory as pf


def _first_page(data: bytes):
    return pdfplumber.open(io.BytesIO(data)).pages[0]


def test_extracts_ruled_table():
    page = _first_page(pf.ruled_table_pdf())
    tables = extract_page_tables(page, max_tables=20)
    assert len(tables) == 1
    assert tables[0].extraction_method == "pdfplumber_lines"
    assert tables[0].has_ruling_lines


def test_extracts_borderless_table():
    page = _first_page(pf.borderless_table_pdf())
    tables = extract_page_tables(page, max_tables=20)
    assert len(tables) == 1
    assert tables[0].extraction_method == "pdfplumber_text"


def test_two_ruled_tables_not_merged():
    page = _first_page(pf.two_tables_one_page_pdf())
    tables = extract_page_tables(page, max_tables=20)
    methods = [t.extraction_method for t in tables]
    assert methods.count("pdfplumber_lines") == 2
    assert "pdfplumber_text" not in methods
