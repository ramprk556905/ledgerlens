"""Repeated header/footer and page-number detection.

Combines vertical position, cross-page repetition frequency, and page-number
patterns to identify boilerplate blocks. Detected blocks are marked (not
deleted) so raw page text is preserved while cleaned text and paragraph
detection can exclude them.
"""

import math
import re

from app.parsers.text_extractor import normalize_for_repetition
from app.parsers.types import AnalysisConfig, ParsedPage, TextBlock

# Normalized page-number patterns (digits already replaced with '#').
_PAGE_NUMBER_PATTERNS = [
    re.compile(r"^#$"),
    re.compile(r"^page\s*#$"),
    re.compile(r"^#\s*of\s*#$"),
    re.compile(r"^-\s*#\s*-$"),
    re.compile(r"^#\s*/\s*#$"),
]


def _is_page_number(normalized: str) -> bool:
    """Return whether normalized text matches an isolated page-number pattern."""
    return any(pattern.match(normalized) for pattern in _PAGE_NUMBER_PATTERNS)


def _region_candidates(page: ParsedPage, config: AnalysisConfig) -> list[TextBlock]:
    """Return blocks located within the header or footer region of a page."""
    if page.height <= 0:
        return []
    header_limit = config.header_region_ratio * page.height
    footer_limit = (1.0 - config.footer_region_ratio) * page.height
    candidates = []
    for block in page.blocks:
        if block.block_type != "text" or not block.text.strip():
            continue
        if block.y1 <= header_limit or block.y0 >= footer_limit:
            candidates.append(block)
    return candidates


def detect_headers_footers(pages: list[ParsedPage], config: AnalysisConfig) -> None:
    """Mark repeated header/footer and page-number blocks in place.

    Args:
        pages: Parsed pages whose blocks will be annotated.
        config: Detection thresholds.
    """
    page_count = len(pages)
    if page_count == 0:
        return

    # Count the number of pages each normalized boilerplate string appears on.
    page_frequency: dict[str, int] = {}
    for page in pages:
        seen_on_page: set[str] = set()
        for block in _region_candidates(page, config):
            normalized = normalize_for_repetition(block.text)
            if normalized and normalized not in seen_on_page:
                seen_on_page.add(normalized)
                page_frequency[normalized] = page_frequency.get(normalized, 0) + 1

    threshold = max(2, math.ceil(config.repeated_block_min_page_ratio * page_count))

    for page in pages:
        for block in _region_candidates(page, config):
            normalized = normalize_for_repetition(block.text)
            if _is_page_number(normalized):
                block.is_header_footer = True
            elif page_frequency.get(normalized, 0) >= threshold:
                block.is_header_footer = True
