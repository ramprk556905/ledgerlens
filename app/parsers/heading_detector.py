"""Heading detection using font, style, position, and section-name cues.

Produces a rule-based confidence score per block and marks blocks as headings
with an assigned level. Header/footer blocks are ignored. The scoring favors
larger or bold, short, non-terminated lines, and known financial section
names, while avoiding treating long sentences as headings.
"""

import re
import statistics

from app.parsers.types import AnalysisConfig, ParsedPage, TextBlock

# Common financial-report section names (lowercase, normalized).
FINANCIAL_SECTION_PATTERNS = [
    re.compile(r"^item\s+\d+"),
    re.compile(r"^part\s+[ivx]+"),
    re.compile(r"\bbusiness\b"),
    re.compile(r"\brisk factors\b"),
    re.compile(r"\bmanagement'?s discussion\b"),
    re.compile(r"\bfinancial statements\b"),
    re.compile(r"\bnotes to\b"),
    re.compile(r"\brevenue\b"),
    re.compile(r"\bcost of (revenue|sales)\b"),
    re.compile(r"\boperating expenses\b"),
    re.compile(r"\bcash flows?\b"),
    re.compile(r"\bliquidity\b"),
    re.compile(r"\blegal proceedings\b"),
    re.compile(r"\bproperties\b"),
    re.compile(r"\bbalance sheets?\b"),
    re.compile(r"\bstatements? of operations\b"),
]

_HEADING_THRESHOLD = 0.5


def _matches_section(text: str) -> bool:
    """Return whether text matches a known financial section name."""
    lowered = text.lower().strip()
    return any(pattern.search(lowered) for pattern in FINANCIAL_SECTION_PATTERNS)


def _body_font_size(pages: list[ParsedPage]) -> float:
    """Estimate the dominant body font size across all pages."""
    sizes = [
        block.font_size
        for page in pages
        for block in page.blocks
        if block.block_type == "text" and block.text.strip() and block.font_size > 0
    ]
    if not sizes:
        return 0.0
    return float(statistics.median(sizes))


def _score_block(block: TextBlock, body_size: float, config: AnalysisConfig) -> float:
    """Compute a heading-likelihood score in the range ``[0, 1]``."""
    text = block.text.strip()
    if not text:
        return 0.0

    words = text.split()
    score = 0.0

    if body_size > 0 and block.font_size >= config.min_heading_font_ratio * body_size:
        score += 0.4
    if block.is_bold:
        score += 0.2
    if len(text) <= config.max_heading_length and len(words) <= 12:
        score += 0.15
    else:
        score -= 0.2
    if not text.endswith((".", "!", "?", ";", ":")):
        score += 0.1
    if _matches_section(text):
        score += 0.25
    if text.isupper() and len(words) <= 8:
        score += 0.1

    return max(0.0, min(1.0, score))


def detect_headings(pages: list[ParsedPage], config: AnalysisConfig) -> None:
    """Mark heading blocks and assign levels in place.

    Args:
        pages: Parsed pages whose blocks will be annotated.
        config: Detection thresholds.
    """
    body_size = _body_font_size(pages)

    for page in pages:
        for block in page.blocks:
            if block.block_type != "text" or block.is_header_footer:
                continue
            text = block.text.strip()
            if not text or block.line_count > 3:
                continue

            confidence = _score_block(block, body_size, config)
            block.heading_confidence = confidence
            if confidence >= _HEADING_THRESHOLD and len(text) <= config.max_heading_length:
                block.is_heading = True
                if body_size > 0 and block.font_size >= 1.4 * body_size:
                    block.heading_level = 1
                else:
                    block.heading_level = 2
