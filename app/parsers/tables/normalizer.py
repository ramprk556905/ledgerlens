"""Deterministic table normalization.

Cleans raw extracted cells while preserving all financially meaningful content:
currency symbols, signs, parentheses for negatives, percentages, decimal
precision, and em/en dashes used for missing values or ranges. Values are never
converted to numeric types here; the original strings are retained.
"""

import re
import unicodedata

from app.parsers.tables.types import RawRow, RawTable

_INLINE_WS_RE = re.compile(r"[ \t\u00a0]+")
# Currency symbols we recognize for the derived ``currency`` hint.
_CURRENCY_SYMBOLS = ("$", "€", "£", "₹", "¥")
# Unit keywords used for the derived ``units`` hint.
_UNIT_PATTERN = re.compile(
    r"\b(thousands?|millions?|billions?|crores?|lakhs?|percent|bps)\b", re.IGNORECASE
)
# A consistent representation for genuinely empty cells.
EMPTY_CELL = ""


def normalize_cell(value: str | None) -> str:
    """Normalize a single cell, merging wrapped lines and collapsing spaces.

    Unicode is normalized to NFKC; internal line breaks are joined with a single
    space (multiline cells become one line); leading/trailing whitespace is
    stripped. Financial symbols and signs are preserved verbatim.
    """
    if value is None:
        return EMPTY_CELL
    text = unicodedata.normalize("NFKC", value)
    # Merge multiline cells into a single logical line.
    lines = [ln.strip() for ln in text.splitlines()]
    joined = " ".join(ln for ln in lines if ln)
    collapsed = _INLINE_WS_RE.sub(" ", joined).strip()
    return collapsed


def _row_is_empty(row: list[str]) -> bool:
    """Return whether every cell in a row is empty."""
    return all(cell == EMPTY_CELL for cell in row)


def _drop_empty_columns(rows: list[list[str]]) -> list[list[str]]:
    """Remove columns that are empty across every row."""
    if not rows:
        return rows
    width = max(len(r) for r in rows)
    padded = [r + [EMPTY_CELL] * (width - len(r)) for r in rows]
    keep = [c for c in range(width) if any(row[c] != EMPTY_CELL for row in padded)]
    return [[row[c] for c in keep] for row in padded]


def _pad_rows(rows: list[list[str]], width: int) -> list[list[str]]:
    """Pad short rows to ``width`` with empty cells (never truncates)."""
    return [r + [EMPTY_CELL] * (width - len(r)) if len(r) < width else r for r in rows]


def detect_currency(rows: list[list[str]]) -> str | None:
    """Return the first currency symbol found in any cell, if any."""
    for row in rows:
        for cell in row:
            for symbol in _CURRENCY_SYMBOLS:
                if symbol in cell:
                    return symbol
    return None


def detect_units(rows: list[list[str]]) -> str | None:
    """Return a units hint (e.g. ``millions``) found in any cell, if any."""
    for row in rows:
        for cell in row:
            match = _UNIT_PATTERN.search(cell)
            if match:
                return match.group(0).lower()
    return None


def normalize_rows(raw_rows: list[RawRow]) -> tuple[list[list[str]], list[str]]:
    """Normalize, deduplicate empties, and align a matrix of raw cells.

    Returns the cleaned rows and any structural warnings (for example an
    inconsistent row width that was repaired by padding).
    """
    warnings: list[str] = []
    cleaned = [[normalize_cell(cell) for cell in row] for row in raw_rows]
    cleaned = [row for row in cleaned if not _row_is_empty(row)]
    if not cleaned:
        return [], warnings

    widths = {len(r) for r in cleaned}
    if len(widths) > 1:
        warnings.append("INCONSISTENT_ROW_WIDTH")
        cleaned = _pad_rows(cleaned, max(widths))

    cleaned = _drop_empty_columns(cleaned)
    # A row can become empty only if it was already empty; re-filter for safety.
    cleaned = [row for row in cleaned if not _row_is_empty(row)]
    return cleaned, warnings


def normalize_table(raw: RawTable) -> tuple[list[list[str]], list[str], str | None, str | None]:
    """Normalize a raw table, returning rows, warnings, units, and currency."""
    rows, warnings = normalize_rows(raw.rows)
    currency = detect_currency(rows)
    units = detect_units(rows)
    return rows, warnings, units, currency
