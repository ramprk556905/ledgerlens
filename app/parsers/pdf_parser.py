"""Low-level PDF parsing using PyMuPDF (fitz).

Responsibilities are limited to opening the document safely, reading page
geometry, extracting raw text and positioned text blocks with font metadata,
and returning typed parser-domain objects. It never touches the database and
converts library errors into application exceptions.
"""

import statistics
from collections import Counter
from pathlib import Path

import fitz  # PyMuPDF

from app.core.exceptions import AppException
from app.core.logging import get_logger
from app.parsers.text_extractor import normalize_inline_whitespace
from app.parsers.types import ParsedDocument, ParsedPage, TextBlock

logger = get_logger(__name__)

# PyMuPDF span flag bit for bold text.
_BOLD_FLAG = 1 << 4


def _span_is_bold(span: dict) -> bool:
    """Return whether a text span is bold from flags or font name."""
    flags = int(span.get("flags", 0))
    font = str(span.get("font", "")).lower()
    return bool(flags & _BOLD_FLAG) or "bold" in font


def _build_text_block(index: int, block: dict) -> TextBlock:
    """Convert a PyMuPDF block dict into a :class:`TextBlock`."""
    bbox = tuple(float(v) for v in block["bbox"])  # (x0, y0, x1, y1)

    if block.get("type", 0) != 0:
        return TextBlock(
            block_index=index,
            block_type="image",
            text="",
            bbox=bbox,  # type: ignore[arg-type]
            font_size=0.0,
            font_name="",
            is_bold=False,
            line_count=0,
        )

    line_texts: list[str] = []
    sizes: list[float] = []
    fonts: list[str] = []
    bold_any = False

    for line in block.get("lines", []):
        span_texts: list[str] = []
        for span in line.get("spans", []):
            span_texts.append(str(span.get("text", "")))
            sizes.append(float(span.get("size", 0.0)))
            fonts.append(str(span.get("font", "")))
            bold_any = bold_any or _span_is_bold(span)
        line_texts.append("".join(span_texts))

    text = normalize_inline_whitespace("\n".join(line_texts))
    font_size = statistics.median(sizes) if sizes else 0.0
    font_name = Counter(fonts).most_common(1)[0][0] if fonts else ""

    return TextBlock(
        block_index=index,
        block_type="text",
        text=text,
        bbox=bbox,  # type: ignore[arg-type]
        font_size=float(font_size),
        font_name=font_name,
        is_bold=bold_any,
        line_count=len(line_texts),
    )


def parse_pdf(file_path: Path, max_pages: int) -> ParsedDocument:
    """Parse a PDF file into a :class:`ParsedDocument`.

    Args:
        file_path: Path to the stored PDF file.
        max_pages: Maximum number of pages permitted.

    Returns:
        A :class:`ParsedDocument` with per-page raw text and text blocks.

    Raises:
        AppException: ``DOCUMENT_FILE_NOT_FOUND`` (422) if the file is missing,
            ``PDF_OPEN_FAILED`` (422) if the PDF cannot be opened,
            ``PDF_TOO_MANY_PAGES`` (422) if it exceeds ``max_pages``,
            ``PDF_PAGE_EXTRACTION_FAILED`` (422) on a page extraction error, or
            ``PDF_TEXT_NOT_FOUND`` (422) if no readable text is present.
    """
    if not file_path.exists():
        raise AppException(
            code="DOCUMENT_FILE_NOT_FOUND",
            message="The stored document file could not be found.",
            status_code=422,
        )

    try:
        document = fitz.open(file_path)
    except Exception as exc:  # noqa: BLE001 - normalize any fitz failure
        logger.warning("Failed to open PDF: %s", file_path.name)
        raise AppException(
            code="PDF_OPEN_FAILED",
            message="The PDF file could not be opened.",
            status_code=422,
        ) from exc

    try:
        if document.needs_pass:
            raise AppException(
                code="PDF_OPEN_FAILED",
                message="The PDF file is password protected.",
                status_code=422,
            )

        page_count = document.page_count
        if page_count > max_pages:
            raise AppException(
                code="PDF_TOO_MANY_PAGES",
                message=f"The PDF exceeds the maximum of {max_pages} pages.",
                status_code=422,
            )

        pages: list[ParsedPage] = []
        total_text_length = 0

        for page_index in range(page_count):
            try:
                page = document[page_index]
                rect = page.rect
                raw_text = page.get_text("text")
                page_dict = page.get_text("dict")
            except AppException:
                raise
            except Exception as exc:  # noqa: BLE001
                raise AppException(
                    code="PDF_PAGE_EXTRACTION_FAILED",
                    message=f"Failed to extract content from page {page_index + 1}.",
                    status_code=422,
                ) from exc

            blocks = [
                _build_text_block(idx, block)
                for idx, block in enumerate(page_dict.get("blocks", []))
            ]
            total_text_length += len((raw_text or "").strip())

            pages.append(
                ParsedPage(
                    page_number=page_index + 1,
                    width=float(rect.width),
                    height=float(rect.height),
                    raw_text=raw_text or "",
                    blocks=blocks,
                )
            )

        if total_text_length == 0:
            raise AppException(
                code="PDF_TEXT_NOT_FOUND",
                message="No readable text was found in the document.",
                status_code=422,
            )

        return ParsedDocument(page_count=page_count, pages=pages)
    finally:
        document.close()
