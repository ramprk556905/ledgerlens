"""Header-row detection and flattening for extracted tables.

Determines how many leading rows form the header (none, one, or several) using
signals that work on already-normalized cells: numeric density, year patterns,
and label-vs-data structure. Multi-level headers are flattened into a stable,
predictable list without discarding the raw header rows.
"""

import re

_YEAR_RE = re.compile(r"^(?:FY\s?)?(19|20)\d{2}$", re.IGNORECASE)
_NUMERIC_RE = re.compile(r"^[-(]?[$€£₹¥]?\s?\d[\d,]*\.?\d*\s?%?\)?$")


def _is_numeric(cell: str) -> bool:
    """Return whether a normalized cell looks like a numeric/financial value."""
    return bool(_NUMERIC_RE.match(cell.strip()))


def _numeric_ratio(row: list[str]) -> float:
    """Return the fraction of non-empty cells in a row that are numeric."""
    values = [c for c in row if c]
    if not values:
        return 0.0
    return sum(1 for c in values if _is_numeric(c)) / len(values)


def _looks_like_header(row: list[str]) -> bool:
    """Return whether a row looks like a header (mostly non-numeric labels)."""
    if not any(row):
        return False
    if any(_YEAR_RE.match(c.strip()) for c in row if c):
        return True
    return _numeric_ratio(row) < 0.5


def flatten_headers(header_rows: list[list[str]]) -> list[str]:
    """Flatten multi-level header rows into a single predictable list.

    Each column's label is the non-empty parts of that column joined top-to-
    bottom with ``" - "``. Empty columns produce an empty string.
    """
    if not header_rows:
        return []
    width = max(len(r) for r in header_rows)
    flattened: list[str] = []
    for col in range(width):
        parts = [row[col] for row in header_rows if col < len(row) and row[col]]
        flattened.append(" - ".join(parts))
    return flattened


def detect_headers(
    rows: list[list[str]],
) -> tuple[list[list[str]], list[str], list[list[str]], list[str]]:
    """Split ``rows`` into header rows, flattened headers, body rows, warnings.

    Returns:
        ``(header_rows, flattened_headers, body_rows, warnings)``. When no header
        is detected, ``header_rows`` is empty and a ``MISSING_HEADER`` warning is
        returned.
    """
    warnings: list[str] = []
    if not rows:
        return [], [], [], ["MISSING_HEADER"]

    if len(rows) == 1:
        # A single row is treated as data unless it is clearly non-numeric.
        if _looks_like_header(rows[0]):
            return [rows[0]], flatten_headers([rows[0]]), [], warnings
        warnings.append("MISSING_HEADER")
        return [], [], rows, warnings

    # Count leading header rows: a row is a header while it looks like one and
    # the following row is more data-like (has more numeric content).
    header_count = 0
    for index, row in enumerate(rows):
        if not _looks_like_header(row):
            break
        # Stop if the remaining rows are also all header-like (avoid consuming
        # the whole table when it has no numeric body).
        if index + 1 < len(rows) and _looks_like_header(rows[index + 1]):
            # Only continue accumulating multi-row headers at the very top.
            if header_count == index:
                header_count += 1
                continue
            break
        header_count += 1
        break

    if header_count == 0:
        warnings.append("MISSING_HEADER")
        return [], [], rows, warnings

    header_rows = rows[:header_count]
    body_rows = rows[header_count:]
    if header_count > 1:
        warnings.append("MULTI_LEVEL_HEADER")
    if not body_rows:
        # Everything looked like a header; keep first row as header, rest body.
        header_rows = rows[:1]
        body_rows = rows[1:]
        warnings = [w for w in warnings if w != "MULTI_LEVEL_HEADER"]

    return header_rows, flatten_headers(header_rows), body_rows, warnings
