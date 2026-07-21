"""Multi-page table continuation detection.

Links a table to a table on the immediately preceding page when their headers
and column counts match closely and positions suggest a continued table (the
first is near the page bottom, the second near the page top). Tables are stored
separately and page-level citations are preserved; nothing is merged.
"""

from difflib import SequenceMatcher

from app.parsers.tables.types import ExtractedTable, PageContext, TableConfig


def _header_signature(table: ExtractedTable) -> str:
    """Return a normalized, comparable string of a table's headers."""
    headers = table.flattened_headers or (table.rows[0] if table.rows else [])
    return " | ".join(cell.strip().lower() for cell in headers)


def _similarity(a: str, b: str) -> float:
    """Return a ratio in ``[0, 1]`` of how similar two header signatures are."""
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio()


def detect_continuations(
    tables: list[ExtractedTable],
    page_contexts: dict[int, PageContext],
    config: TableConfig,
) -> None:
    """Annotate continuation relationships on ``tables`` in place.

    A table is marked as a continuation of the last table on the previous page
    when column counts match and header signatures are sufficiently similar.
    ``continuation_parent_index`` references the parent's position in ``tables``.
    """
    # Index of the last table seen on each page (by list position).
    last_on_page: dict[int, int] = {}
    for position, table in enumerate(tables):
        last_on_page[table.page_number] = position

    for position, table in enumerate(tables):
        prev_page = table.page_number - 1
        parent_pos = last_on_page.get(prev_page)
        if parent_pos is None or parent_pos == position:
            continue
        parent = tables[parent_pos]
        if parent.column_count != table.column_count:
            continue

        similarity = _similarity(_header_signature(parent), _header_signature(table))
        near_top = _near_page_top(table, page_contexts.get(table.page_number))
        near_bottom = _near_page_bottom(parent, page_contexts.get(parent.page_number))

        if similarity >= config.continuation_header_similarity and (near_top or near_bottom):
            table.is_continuation = True
            table.continuation_parent_index = parent_pos
            if "POSSIBLE_CONTINUATION" not in table.warnings:
                table.warnings.append("POSSIBLE_CONTINUATION")


def _near_page_top(table: ExtractedTable, context: PageContext | None) -> bool:
    """Return whether a table sits near the top of its page."""
    if context is None or context.height <= 0:
        return True
    return table.bbox[1] <= context.height * 0.30


def _near_page_bottom(table: ExtractedTable, context: PageContext | None) -> bool:
    """Return whether a table sits near the bottom of its page."""
    if context is None or context.height <= 0:
        return True
    return table.bbox[3] >= context.height * 0.60
