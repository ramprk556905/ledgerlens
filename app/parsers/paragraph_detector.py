"""Paragraph and table detection.

Groups ordered, non-boilerplate text blocks into narrative paragraphs while
associating each with the most recent heading (section). Table-like blocks are
detected heuristically and excluded from narrative paragraphs. Bullet/list
items are preserved as their own paragraphs rather than merged.
"""

import re

from app.parsers.text_extractor import join_paragraph_lines
from app.parsers.types import AnalysisConfig, DetectedParagraph, ParsedPage
from app.utils.token_utils import estimate_tokens

_NUMBER_RE = re.compile(r"[-(]?\$?\d[\d,]*\.?\d*%?\)?")
_BULLET_RE = re.compile(r"^\s*(?:[•·▪‣◦*\-–]|\(?\d+[.)])\s+")


def _line_number_count(line: str) -> int:
    """Count numeric tokens on a line."""
    return len(_NUMBER_RE.findall(line))


def detect_tables(pages: list[ParsedPage]) -> None:
    """Mark blocks that look like tabular data in place."""
    for page in pages:
        for block in page.blocks:
            if block.block_type != "text" or block.is_header_footer or block.is_heading:
                continue
            lines = [ln for ln in block.text.split("\n") if ln.strip()]
            if len(lines) < 3:
                continue
            numeric_lines = sum(1 for ln in lines if _line_number_count(ln) >= 2)
            if numeric_lines / len(lines) >= 0.5:
                block.is_probable_table = True


def _is_bullet(text: str) -> bool:
    """Return whether a block begins with a bullet or list marker."""
    return bool(_BULLET_RE.match(text))


def build_paragraphs(pages: list[ParsedPage], config: AnalysisConfig) -> list[DetectedParagraph]:
    """Build ordered paragraphs with section association.

    Args:
        pages: Parsed pages whose blocks are already ordered and annotated.
        config: Detection thresholds.

    Returns:
        A flat list of :class:`DetectedParagraph` in document order.
    """
    paragraphs: list[DetectedParagraph] = []
    active_section: str | None = None

    for page in pages:
        ordered = sorted(page.blocks, key=lambda b: b.reading_order)
        paragraph_index = 0

        for block in ordered:
            if block.block_type != "text" or block.is_header_footer:
                continue
            if block.is_heading:
                active_section = block.text.strip() or active_section
                continue
            if block.is_probable_table:
                continue

            full_text = join_paragraph_lines(block.text)
            if not full_text:
                continue
            if len(full_text) < config.min_paragraph_length and not _is_bullet(block.text):
                continue

            paragraphs.append(
                DetectedParagraph(
                    page_number=page.page_number,
                    paragraph_index=paragraph_index,
                    section_title=active_section,
                    full_text=full_text,
                    token_count=estimate_tokens(full_text),
                    bbox=block.bbox,
                    font_metadata={
                        "font_size": block.font_size,
                        "font_name": block.font_name,
                        "is_bold": block.is_bold,
                    },
                )
            )
            paragraph_index += 1

    return paragraphs
