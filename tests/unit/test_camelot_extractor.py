"""Unit tests for the optional Camelot fallback extractor (mocked runner)."""

from app.parsers.tables import camelot_extractor
from app.parsers.tables.types import TableConfig

CONFIG = TableConfig()


def test_camelot_unavailable_returns_empty(monkeypatch):
    monkeypatch.setattr(camelot_extractor, "camelot_available", lambda: False)
    result = camelot_extractor.extract_page_tables("f.pdf", 1, CONFIG, has_ruling_lines=False)
    assert result == []


def test_camelot_stream_via_injected_runner():
    def runner(path, page, flavor):
        assert flavor == "stream"
        return [([["Metric", "2023"], ["Revenue", "12.4"]], (0.0, 0.0, 100.0, 100.0), 0.9)]

    result = camelot_extractor.extract_page_tables(
        "f.pdf", 1, CONFIG, has_ruling_lines=False, runner=runner
    )
    assert len(result) == 1
    assert result[0].extraction_method == "camelot_stream"
    assert result[0].rows == [["Metric", "2023"], ["Revenue", "12.4"]]


def test_camelot_lattice_when_ruling_lines():
    seen = []

    def runner(path, page, flavor):
        seen.append(flavor)
        if flavor == "lattice":
            return [([["A", "B"], ["1", "2"]], (0.0, 0.0, 50.0, 50.0), 0.95)]
        return []

    result = camelot_extractor.extract_page_tables(
        "f.pdf", 1, CONFIG, has_ruling_lines=True, runner=runner
    )
    assert seen[0] == "lattice"
    assert result[0].extraction_method == "camelot_lattice"


def test_camelot_runner_error_is_swallowed():
    def runner(path, page, flavor):
        raise RuntimeError("ghostscript missing")

    result = camelot_extractor.extract_page_tables(
        "f.pdf", 1, CONFIG, has_ruling_lines=True, runner=runner
    )
    assert result == []
