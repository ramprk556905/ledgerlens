"""Unit tests for Markdown and raw-text rendering of tables."""

from app.parsers.tables.markdown_renderer import render_markdown, render_raw_text


def test_render_markdown_basic():
    md = render_markdown(["Metric", "2023"], [["Revenue", "12.4"]])
    lines = md.splitlines()
    assert lines[0] == "| Metric | 2023 |"
    assert lines[1] == "| --- | --- |"
    assert lines[2] == "| Revenue | 12.4 |"


def test_render_markdown_escapes_pipe():
    md = render_markdown(["A|B"], [["c|d"]])
    assert "\\|" in md


def test_render_markdown_empty():
    assert render_markdown([], []) == ""


def test_render_markdown_pads_short_rows():
    md = render_markdown(["a", "b", "c"], [["x"]])
    assert md.splitlines()[2] == "| x |  |  |"


def test_render_raw_text_tab_separated():
    raw = render_raw_text([["Metric", "2023"]], [["Revenue", "12.4"]])
    assert raw == "Metric\t2023\nRevenue\t12.4"
