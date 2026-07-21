"""Programmatic PDF builders for tests (using PyMuPDF).

Each helper returns raw PDF bytes crafted to exercise a specific parsing or
detection behavior. Keeping generation in one place makes the tests readable
and avoids committing binary fixtures.
"""

import fitz

# US Letter dimensions used by PyMuPDF's default new page.
_PAGE_WIDTH = 612.0
_PAGE_HEIGHT = 792.0

_LOREM = (
    "The company reported strong operating results for the fiscal year. "
    "Revenue increased across all reportable segments compared with the prior "
    "period, driven by higher demand and disciplined pricing. Management "
    "continues to invest in research and development while maintaining a "
    "prudent approach to capital allocation and liquidity."
)


def _to_bytes(doc: fitz.Document) -> bytes:
    """Serialize and close a document, returning its bytes."""
    data: bytes = doc.tobytes()
    doc.close()
    return data


def simple_narrative_pdf() -> bytes:
    """A single page containing one narrative paragraph."""
    doc = fitz.open()
    page = doc.new_page()
    page.insert_textbox(fitz.Rect(72, 100, 540, 400), _LOREM, fontsize=11, fontname="helv")
    return _to_bytes(doc)


def multi_page_pdf(pages: int = 3) -> bytes:
    """A multi-page document with a distinct paragraph on each page."""
    doc = fitz.open()
    for index in range(pages):
        page = doc.new_page()
        text = f"Section body for page {index + 1}. " + _LOREM
        page.insert_textbox(fitz.Rect(72, 100, 540, 400), text, fontsize=11, fontname="helv")
    return _to_bytes(doc)


def header_footer_pdf(pages: int = 3) -> bytes:
    """A multi-page document with a repeated header and page-number footer."""
    doc = fitz.open()
    for index in range(pages):
        page = doc.new_page()
        page.insert_text((72, 30), "ACME CORPORATION FORM 10-K", fontsize=9, fontname="helv")
        page.insert_textbox(fitz.Rect(72, 120, 540, 400), _LOREM, fontsize=11, fontname="helv")
        page.insert_text((300, 772), str(index + 1), fontsize=9, fontname="helv")
    return _to_bytes(doc)


def heading_pdf() -> bytes:
    """A page with a bold, large heading above a narrative paragraph."""
    doc = fitz.open()
    page = doc.new_page()
    page.insert_textbox(fitz.Rect(72, 90, 540, 120), "Risk Factors", fontsize=17, fontname="hebo")
    page.insert_textbox(fitz.Rect(72, 140, 540, 420), _LOREM, fontsize=11, fontname="helv")
    return _to_bytes(doc)


def sectioned_two_page_pdf() -> bytes:
    """Two pages where a heading on page 1 governs a paragraph on page 2."""
    doc = fitz.open()
    first = doc.new_page()
    first.insert_textbox(
        fitz.Rect(72, 90, 540, 120), "Management Discussion", fontsize=17, fontname="hebo"
    )
    first.insert_textbox(fitz.Rect(72, 140, 540, 700), _LOREM, fontsize=11, fontname="helv")
    second = doc.new_page()
    second.insert_textbox(fitz.Rect(72, 100, 540, 400), _LOREM, fontsize=11, fontname="helv")
    return _to_bytes(doc)


def two_column_pdf() -> bytes:
    """A page with two text columns, each containing two stacked blocks."""
    doc = fitz.open()
    page = doc.new_page()
    left_x0, left_x1 = 72, 290
    right_x0, right_x1 = 322, 540
    col = (
        "column paragraph with enough words to fill the narrow column area "
        "so the layout detector recognizes a distinct block of body text here"
    )
    page.insert_textbox(fitz.Rect(left_x0, 100, left_x1, 260), "L1 " + col, fontsize=9)
    page.insert_textbox(fitz.Rect(left_x0, 300, left_x1, 460), "L2 " + col, fontsize=9)
    page.insert_textbox(fitz.Rect(right_x0, 100, right_x1, 260), "R1 " + col, fontsize=9)
    page.insert_textbox(fitz.Rect(right_x0, 300, right_x1, 460), "R2 " + col, fontsize=9)
    return _to_bytes(doc)


def table_like_pdf() -> bytes:
    """A page with a numeric table-like block and a narrative paragraph."""
    doc = fitz.open()
    page = doc.new_page()
    table = "Year Revenue Profit\n2023 12.4 2.1\n2024 14.6 2.8\n2025 16.2 3.4"
    page.insert_textbox(fitz.Rect(72, 90, 540, 200), table, fontsize=11, fontname="helv")
    page.insert_textbox(fitz.Rect(72, 260, 540, 520), _LOREM, fontsize=11, fontname="helv")
    return _to_bytes(doc)


def _draw_ruled_grid(
    page: "fitz.Page",
    *,
    x0: float,
    y0: float,
    col_width: float,
    row_height: float,
    n_cols: int,
    n_rows: int,
) -> None:
    """Draw a ruled grid (horizontal and vertical lines) for a table."""
    x1 = x0 + col_width * n_cols
    y1 = y0 + row_height * n_rows
    for r in range(n_rows + 1):
        y = y0 + row_height * r
        page.draw_line(fitz.Point(x0, y), fitz.Point(x1, y))
    for c in range(n_cols + 1):
        x = x0 + col_width * c
        page.draw_line(fitz.Point(x, y0), fitz.Point(x, y1))


def _place_cells(
    page: "fitz.Page",
    grid: list[list[str]],
    *,
    x0: float,
    y0: float,
    col_width: float,
    row_height: float,
    fontsize: float = 9.0,
) -> None:
    """Insert text into aligned cell positions."""
    for r, row in enumerate(grid):
        for c, cell in enumerate(row):
            if not cell:
                continue
            page.insert_text(
                fitz.Point(x0 + col_width * c + 4, y0 + row_height * r + row_height - 4),
                cell,
                fontsize=fontsize,
                fontname="helv",
            )


def ruled_table_pdf() -> bytes:
    """A page with a fully ruled (bordered) financial table."""
    doc = fitz.open()
    page = doc.new_page()
    grid = [
        ["Metric", "2023", "2024"],
        ["Revenue", "12.4", "14.6"],
        ["Net income", "2.1", "2.8"],
        ["Total assets", "48.0", "52.3"],
    ]
    _draw_ruled_grid(page, x0=72, y0=100, col_width=120, row_height=22, n_cols=3, n_rows=4)
    _place_cells(page, grid, x0=72, y0=100, col_width=120, row_height=22)
    return _to_bytes(doc)


def borderless_table_pdf() -> bytes:
    """A page with a borderless table detected from aligned text columns."""
    doc = fitz.open()
    page = doc.new_page()
    grid = [
        ["Segment", "Q1", "Q2", "Q3"],
        ["North", "10", "12", "14"],
        ["South", "8", "9", "11"],
        ["West", "6", "7", "8"],
    ]
    _place_cells(page, grid, x0=72, y0=120, col_width=110, row_height=24, fontsize=10)
    return _to_bytes(doc)


def multiline_header_table_pdf() -> bytes:
    """A ruled table with a two-line (multi-level) header."""
    doc = fitz.open()
    page = doc.new_page()
    grid = [
        ["", "Fiscal", "Fiscal"],
        ["Metric", "2023", "2024"],
        ["Revenue", "12.4", "14.6"],
        ["Expenses", "9.0", "10.2"],
    ]
    _draw_ruled_grid(page, x0=72, y0=100, col_width=120, row_height=22, n_cols=3, n_rows=4)
    _place_cells(page, grid, x0=72, y0=100, col_width=120, row_height=22)
    return _to_bytes(doc)


def multiline_rowlabel_table_pdf() -> bytes:
    """A ruled table with a long, wrapping row-label first column."""
    doc = fitz.open()
    page = doc.new_page()
    grid = [
        ["Item", "2023", "2024"],
        ["Cash and equivalents", "5.1", "6.3"],
        ["Property and equipment", "22.4", "24.9"],
    ]
    _draw_ruled_grid(page, x0=72, y0=100, col_width=150, row_height=24, n_cols=3, n_rows=3)
    _place_cells(page, grid, x0=72, y0=100, col_width=150, row_height=24)
    return _to_bytes(doc)


def negative_values_table_pdf() -> bytes:
    """A ruled table containing negatives in parentheses and with minus signs."""
    doc = fitz.open()
    page = doc.new_page()
    grid = [
        ["Metric", "2023", "2024"],
        ["Operating loss", "(2.4)", "-1.1"],
        ["Net change", "(0.5)", "0.9"],
    ]
    _draw_ruled_grid(page, x0=72, y0=100, col_width=130, row_height=22, n_cols=3, n_rows=3)
    _place_cells(page, grid, x0=72, y0=100, col_width=130, row_height=22)
    return _to_bytes(doc)


def percentage_table_pdf() -> bytes:
    """A ruled table containing percentage and basis-point values."""
    doc = fitz.open()
    page = doc.new_page()
    grid = [
        ["Metric", "2023", "2024"],
        ["Gross margin", "42.5%", "44.1%"],
        ["Rate change", "120 bps", "85 bps"],
    ]
    _draw_ruled_grid(page, x0=72, y0=100, col_width=130, row_height=22, n_cols=3, n_rows=3)
    _place_cells(page, grid, x0=72, y0=100, col_width=130, row_height=22)
    return _to_bytes(doc)


def currency_table_pdf() -> bytes:
    """A ruled table with currency symbols and a units caption."""
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text(fitz.Point(72, 90), "(in millions of USD)", fontsize=9, fontname="helv")
    grid = [
        ["Metric", "2023", "2024"],
        ["Revenue", "$12.4", "$14.6"],
        ["Net income", "$2.1", "$2.8"],
    ]
    _draw_ruled_grid(page, x0=72, y0=100, col_width=130, row_height=22, n_cols=3, n_rows=3)
    _place_cells(page, grid, x0=72, y0=100, col_width=130, row_height=22)
    return _to_bytes(doc)


def missing_values_emdash_table_pdf() -> bytes:
    """A ruled table with em-dash placeholders and a missing cell."""
    doc = fitz.open()
    page = doc.new_page()
    grid = [
        ["Metric", "2023", "2024"],
        ["Revenue", "12.4", "\u2014"],
        ["Other", "", "0.4"],
    ]
    _draw_ruled_grid(page, x0=72, y0=100, col_width=130, row_height=22, n_cols=3, n_rows=3)
    _place_cells(page, grid, x0=72, y0=100, col_width=130, row_height=22)
    return _to_bytes(doc)


def footnote_table_pdf() -> bytes:
    """A ruled table with a caption above and a footnote below."""
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text(
        fitz.Point(72, 90),
        "Table 1. Consolidated Statements of Operations",
        fontsize=11,
        fontname="hebo",
    )
    grid = [
        ["Metric", "2023", "2024"],
        ["Revenue", "12.4", "14.6"],
        ["Net income", "2.1", "2.8"],
    ]
    _draw_ruled_grid(page, x0=72, y0=110, col_width=130, row_height=22, n_cols=3, n_rows=3)
    _place_cells(page, grid, x0=72, y0=110, col_width=130, row_height=22)
    page.insert_text(fitz.Point(72, 200), "(1) Amounts are unaudited.", fontsize=8, fontname="helv")
    return _to_bytes(doc)


def two_tables_one_page_pdf() -> bytes:
    """A page containing two separate ruled tables."""
    doc = fitz.open()
    page = doc.new_page()
    grid_a = [
        ["Metric", "2023", "2024"],
        ["Revenue", "12.4", "14.6"],
        ["Net income", "2.1", "2.8"],
    ]
    grid_b = [
        ["Region", "Sales", "Growth"],
        ["East", "5.1", "4.2"],
        ["West", "6.3", "5.5"],
    ]
    _draw_ruled_grid(page, x0=72, y0=100, col_width=130, row_height=22, n_cols=3, n_rows=3)
    _place_cells(page, grid_a, x0=72, y0=100, col_width=130, row_height=22)
    _draw_ruled_grid(page, x0=72, y0=300, col_width=130, row_height=22, n_cols=3, n_rows=3)
    _place_cells(page, grid_b, x0=72, y0=300, col_width=130, row_height=22)
    return _to_bytes(doc)


def two_page_continued_table_pdf() -> bytes:
    """Two pages with the same table headers, continuing across pages."""
    doc = fitz.open()
    headers = ["Metric", "2023", "2024"]
    first = doc.new_page()
    grid_1 = [
        headers,
        ["Revenue", "12.4", "14.6"],
        ["Net income", "2.1", "2.8"],
    ]
    # Place the first table near the bottom of page 1.
    _draw_ruled_grid(first, x0=72, y0=680, col_width=130, row_height=22, n_cols=3, n_rows=3)
    _place_cells(first, grid_1, x0=72, y0=680, col_width=130, row_height=22)
    second = doc.new_page()
    grid_2 = [
        headers,
        ["Total assets", "48.0", "52.3"],
        ["Total equity", "30.1", "33.4"],
    ]
    # Place the continuation near the top of page 2.
    _draw_ruled_grid(second, x0=72, y0=72, col_width=130, row_height=22, n_cols=3, n_rows=3)
    _place_cells(second, grid_2, x0=72, y0=72, col_width=130, row_height=22)
    return _to_bytes(doc)


def numeric_prose_pdf() -> bytes:
    """A page with numeric-heavy prose that must NOT be treated as a table."""
    doc = fitz.open()
    page = doc.new_page()
    text = (
        "In 2023, revenue rose 12.4 percent to 14.6 billion, while operating "
        "margin expanded by 210 basis points to 18.5 percent, reflecting a 2.1 "
        "point improvement over the 16.4 percent recorded in 2022 across regions."
    )
    page.insert_textbox(fitz.Rect(72, 100, 540, 300), text, fontsize=11, fontname="helv")
    return _to_bytes(doc)


def numbered_bullet_list_pdf() -> bytes:
    """A page with a numbered/bulleted list that must NOT be a table."""
    doc = fitz.open()
    page = doc.new_page()
    text = (
        "\u2022 First strategic priority for the year\n"
        "\u2022 Second strategic priority for the year\n"
        "\u2022 Third strategic priority for the year\n"
        "\u2022 Fourth strategic priority for the year"
    )
    page.insert_textbox(fitz.Rect(72, 100, 540, 300), text, fontsize=11, fontname="helv")
    return _to_bytes(doc)


def page_without_table_pdf() -> bytes:
    """A single narrative page with no tables of any kind."""
    doc = fitz.open()
    page = doc.new_page()
    page.insert_textbox(fitz.Rect(72, 100, 540, 500), _LOREM, fontsize=11, fontname="helv")
    return _to_bytes(doc)


def image_only_pdf() -> bytes:
    """A page containing only a rasterized image and no extractable text."""
    doc = fitz.open()
    page = doc.new_page()
    pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 120, 120))
    pix.clear_with(180)
    page.insert_image(fitz.Rect(150, 150, 350, 350), pixmap=pix)
    return _to_bytes(doc)


def corrupted_pdf() -> bytes:
    """Bytes that carry a PDF header but are not a valid document."""
    return b"%PDF-1.4\nthis content is not a valid pdf body\n%%EOF"


__all__ = [
    "simple_narrative_pdf",
    "multi_page_pdf",
    "header_footer_pdf",
    "heading_pdf",
    "sectioned_two_page_pdf",
    "two_column_pdf",
    "table_like_pdf",
    "ruled_table_pdf",
    "borderless_table_pdf",
    "multiline_header_table_pdf",
    "multiline_rowlabel_table_pdf",
    "negative_values_table_pdf",
    "percentage_table_pdf",
    "currency_table_pdf",
    "missing_values_emdash_table_pdf",
    "footnote_table_pdf",
    "two_tables_one_page_pdf",
    "two_page_continued_table_pdf",
    "numeric_prose_pdf",
    "numbered_bullet_list_pdf",
    "page_without_table_pdf",
    "image_only_pdf",
    "corrupted_pdf",
    "_PAGE_WIDTH",
    "_PAGE_HEIGHT",
]
