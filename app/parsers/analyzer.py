"""Detection orchestration.

Runs the ordering and detection stages over a parsed document and produces a
:class:`StructuredDocument` with analyzed pages (raw + cleaned text and block
metadata) and ordered paragraphs. This module performs no persistence.
"""

from app.parsers.header_footer_detector import detect_headers_footers
from app.parsers.heading_detector import detect_headings
from app.parsers.layout_utils import order_blocks
from app.parsers.paragraph_detector import build_paragraphs, detect_tables
from app.parsers.types import (
    AnalysisConfig,
    AnalyzedPage,
    ParsedDocument,
    StructuredDocument,
)


def _build_cleaned_text(page_blocks: list) -> str:
    """Join ordered, non-boilerplate text blocks into cleaned page text."""
    parts = [
        block.text.strip()
        for block in sorted(page_blocks, key=lambda b: b.reading_order)
        if block.block_type == "text" and not block.is_header_footer and block.text.strip()
    ]
    return "\n\n".join(parts)


def analyze_document(parsed: ParsedDocument, config: AnalysisConfig) -> StructuredDocument:
    """Run the detection pipeline and return structured content.

    Args:
        parsed: The low-level parse result.
        config: Detection thresholds.

    Returns:
        A :class:`StructuredDocument` ready for persistence.
    """
    # 1. Establish reading order per page (with basic column awareness).
    for page in parsed.pages:
        order_blocks(page.blocks, page.width)

    # 2. Annotate blocks: headers/footers, headings, then tables.
    detect_headers_footers(parsed.pages, config)
    detect_headings(parsed.pages, config)
    detect_tables(parsed.pages)

    # 3. Build paragraphs with section association across pages.
    paragraphs = build_paragraphs(parsed.pages, config)

    # 4. Assemble analyzed pages.
    analyzed_pages = [
        AnalyzedPage(
            page_number=page.page_number,
            width=page.width,
            height=page.height,
            raw_text=page.raw_text,
            cleaned_text=_build_cleaned_text(page.blocks),
            text_blocks=[
                block.to_dict() for block in sorted(page.blocks, key=lambda b: b.reading_order)
            ],
        )
        for page in parsed.pages
    ]

    return StructuredDocument(pages=analyzed_pages, paragraphs=paragraphs)
