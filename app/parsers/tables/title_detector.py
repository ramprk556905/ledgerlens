"""Table-title association.

Finds the nearest appropriate text above a table to use as its title, using
vertical proximity, brevity, boldness/larger font, and financial caption
keywords. Repeated headers and distant paragraph prose are not used.
"""

import re

from app.parsers.tables.types import BBox

_TITLE_KEYWORDS = re.compile(
    r"\b(table|consolidated|statements?|schedule|summary|year ended|as of|"
    r"balance sheet|cash flows?|operations|income|revenue|financial)\b",
    re.IGNORECASE,
)
_CAPTION_RE = re.compile(r"^\s*table\s+\d+", re.IGNORECASE)
# A title is short; long text is almost certainly prose.
_MAX_TITLE_LENGTH = 120
# Maximum vertical gap (PDF units) between a title and the table top.
_MAX_VERTICAL_GAP = 60.0


def _block_bbox(block: dict) -> BBox | None:
    """Return a block's bounding box from stored metadata, if present."""
    if all(k in block for k in ("x0", "y0", "x1", "y1")):
        return (
            float(block["x0"]),
            float(block["y0"]),
            float(block["x1"]),
            float(block["y1"]),
        )
    bbox = block.get("bbox")
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        return tuple(float(v) for v in bbox)  # type: ignore[return-value]
    return None


def _score_candidate(text: str, gap: float, is_bold: bool, is_heading: bool) -> float:
    """Score a title candidate; higher is better."""
    score = 0.0
    if _CAPTION_RE.match(text):
        score += 3.0
    if _TITLE_KEYWORDS.search(text):
        score += 2.0
    if is_heading:
        score += 1.5
    if is_bold:
        score += 0.5
    # Closer is better.
    score += max(0.0, (_MAX_VERTICAL_GAP - gap) / _MAX_VERTICAL_GAP)
    return score


def detect_title(table_bbox: BBox, blocks: list[dict]) -> str | None:
    """Return the most likely title for a table, or ``None`` if none is reliable.

    Args:
        table_bbox: The table's bounding box ``(x0, y0, x1, y1)``.
        blocks: The page's stored text blocks (from ``text_blocks_json``).
    """
    table_top = table_bbox[1]
    best_text: str | None = None
    best_score = 0.0

    for block in blocks:
        if block.get("block_type") not in (None, "text"):
            continue
        if block.get("is_header_footer"):
            continue
        text = str(block.get("text", "")).strip()
        if not text or len(text) > _MAX_TITLE_LENGTH or "\n" in text.strip():
            # Titles are short single lines; skip multiline prose blocks.
            if len(text) > _MAX_TITLE_LENGTH:
                continue
        bbox = _block_bbox(block)
        if bbox is None:
            continue
        # Must sit above the table and reasonably close.
        gap = table_top - bbox[3]
        if gap < 0 or gap > _MAX_VERTICAL_GAP:
            continue
        candidate = " ".join(text.split())
        if len(candidate) > _MAX_TITLE_LENGTH:
            continue
        score = _score_candidate(
            candidate,
            gap,
            bool(block.get("is_bold")),
            bool(block.get("is_heading")),
        )
        if score > best_score:
            best_score = score
            best_text = candidate

    # Require a minimal signal so unrelated text is not used as a title.
    if best_text is not None and best_score >= 1.0:
        return best_text
    return None
