"""Rule-based table extraction-quality scoring.

The confidence score is a deterministic, rule-based quality estimate in the
range ``[0, 1]``. It is NOT a statistical probability; it summarizes structural
signals such as row-width consistency, column count, header presence, cell
density, and the extraction engine's own score, then applies penalties for
validation warnings.
"""

from app.parsers.tables.types import NormalizedTable

# Warning penalties (subtracted from the base score).
_WARNING_PENALTIES = {
    "MISSING_HEADER": 0.10,
    "INCONSISTENT_ROW_WIDTH": 0.20,
    "EMPTY_CELLS": 0.05,
    "EXTRACTION_FALLBACK_USED": 0.05,
    "MULTI_LEVEL_HEADER": 0.0,
    "POSSIBLE_CONTINUATION": 0.0,
}


def _row_width_consistency(rows: list[list[str]]) -> float:
    """Return 1.0 when all rows share a width, decreasing with variation."""
    if not rows:
        return 0.0
    widths = [len(r) for r in rows]
    return widths.count(max(set(widths), key=widths.count)) / len(widths)


def _cell_density(rows: list[list[str]]) -> float:
    """Return the fraction of non-empty cells across the table."""
    total = sum(len(r) for r in rows)
    if total == 0:
        return 0.0
    filled = sum(1 for r in rows for c in r if c)
    return filled / total


def compute_confidence(table: NormalizedTable, has_header: bool) -> float:
    """Return a deterministic confidence score in ``[0, 1]`` for a table."""
    all_rows = list(table.header_rows) + list(table.rows)
    consistency = _row_width_consistency(all_rows)
    density = _cell_density(all_rows)
    column_factor = min(table.column_count / 3.0, 1.0)
    header_factor = 1.0 if has_header else 0.6

    base = (
        0.35 * consistency
        + 0.20 * density
        + 0.15 * column_factor
        + 0.10 * header_factor
        + 0.20 * max(0.0, min(table.engine_score, 1.0))
    )
    penalty = sum(_WARNING_PENALTIES.get(w, 0.0) for w in table.warnings)
    score = base - penalty
    return round(max(0.0, min(1.0, score)), 4)
