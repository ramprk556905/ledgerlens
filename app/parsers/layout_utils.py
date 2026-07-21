"""Layout utilities: reading order and basic multi-column detection.

Uses block coordinates to approximate reading order. When a page appears to
use two columns, blocks are grouped by column (left then right) and read
top-to-bottom within each column. Otherwise blocks fall back to native
top-to-bottom, left-to-right order.
"""

from app.parsers.types import TextBlock

# A block wider than this fraction of the page is treated as full-width and
# disqualifies simple two-column detection.
_FULL_WIDTH_RATIO = 0.70


def _looks_two_column(blocks: list[TextBlock], page_width: float) -> bool:
    """Heuristically decide whether the page uses two text columns."""
    text_blocks = [b for b in blocks if b.block_type == "text" and b.text.strip()]
    if len(text_blocks) < 4 or page_width <= 0:
        return False

    mid = page_width / 2.0
    left = [b for b in text_blocks if b.center_x < mid]
    right = [b for b in text_blocks if b.center_x >= mid]

    # A full-width block (e.g. a spanning heading) means it is not a clean
    # two-column body; fall back to native order to stay safe.
    has_full_width = any((b.x1 - b.x0) > _FULL_WIDTH_RATIO * page_width for b in text_blocks)
    return len(left) >= 2 and len(right) >= 2 and not has_full_width


def order_blocks(blocks: list[TextBlock], page_width: float) -> list[TextBlock]:
    """Return blocks in reading order and assign ``reading_order`` values.

    Args:
        blocks: The page's text/image blocks.
        page_width: The page width used for column detection.

    Returns:
        The same blocks sorted into reading order (a new list).
    """
    if _looks_two_column(blocks, page_width):
        mid = page_width / 2.0
        ordered = sorted(
            blocks,
            key=lambda b: (0 if b.center_x < mid else 1, round(b.y0, 1), b.x0),
        )
    else:
        ordered = sorted(blocks, key=lambda b: (round(b.y0, 1), b.x0))

    for order, block in enumerate(ordered):
        block.reading_order = order
    return ordered
