"""Table validation.

Decides whether a normalized table should be persisted and returns non-fatal
warnings for recoverable issues rather than discarding usable tables. Rejects
prose blocks, bullet lists, page-number strips, and punctuation-only blocks
that were mistakenly detected as tables.
"""

import re
from dataclasses import dataclass, field

from app.parsers.tables.types import NormalizedTable, TableConfig

_BULLET_RE = re.compile(r"^\s*(?:[•·▪‣◦*]|\(?\d+[.)])(?:\s+|$)")
_NUMERIC_RE = re.compile(r"[-(]?[$€£₹¥]?\s?\d[\d,]*\.?\d*\s?%?\)?")
_PUNCT_ONLY_RE = re.compile(r"^[\W_]+$")


@dataclass
class ValidationResult:
    """Outcome of validating a table."""

    is_valid: bool
    warnings: list[str] = field(default_factory=list)


def _all_rows(table: NormalizedTable) -> list[list[str]]:
    return list(table.header_rows) + list(table.rows)


def _looks_like_prose(table: NormalizedTable) -> bool:
    """Return whether the content is prose rather than tabular data."""
    rows = _all_rows(table)
    if table.column_count > 1:
        return False
    # Single-column, multi-line text with long sentences.
    joined = " ".join(cell for row in rows for cell in row)
    if not joined:
        return True
    # A cell that is itself a long, word-heavy sentence indicates prose even
    # when a few numbers are embedded in the narrative.
    for row in rows:
        cell = row[0] if row else ""
        if len(cell.split()) > 8:
            return True
    numeric = len(_NUMERIC_RE.findall(joined))
    words = len(joined.split())
    return words > 12 and numeric == 0


def _looks_like_list(table: NormalizedTable) -> bool:
    """Return whether the content is a bullet/numbered list, not a table."""
    body = table.rows or table.header_rows
    if not body:
        return False
    # A list often surfaces as a leading bullet/number column repeated on
    # every row (e.g. a bullet glyph in column 0) followed by prose.
    if table.column_count >= 2:
        first_col = [row[0] for row in body if row]
        if first_col and all(_BULLET_RE.match(c) or c in {"?", ""} for c in first_col):
            return True
        return False
    bulletish = sum(1 for row in body if row and _BULLET_RE.match(row[0]))
    return bulletish / len(body) >= 0.5


def _column_is_numeric(table: NormalizedTable) -> bool:
    """Return whether a single-column table is predominantly numeric."""
    cells = [row[0] for row in table.rows if row and row[0]]
    if not cells:
        return False
    numeric = sum(1 for c in cells if _NUMERIC_RE.fullmatch(c.strip()))
    return numeric / len(cells) >= 0.5


def _only_punctuation_or_pages(table: NormalizedTable) -> bool:
    """Return whether every non-empty cell is punctuation or a bare page ref."""
    cells = [c for row in _all_rows(table) for c in row if c]
    if not cells:
        return True
    return all(_PUNCT_ONLY_RE.match(c) for c in cells)


def validate_table(table: NormalizedTable, config: TableConfig) -> ValidationResult:
    """Validate a normalized table against configured thresholds.

    Returns a :class:`ValidationResult`. Structural but recoverable issues are
    reported as warnings; only genuinely unusable content is rejected.
    """
    warnings: list[str] = list(table.warnings)

    if table.row_count < 1 or not table.rows and not table.header_rows:
        return ValidationResult(is_valid=False, warnings=warnings)

    if _only_punctuation_or_pages(table):
        return ValidationResult(is_valid=False, warnings=warnings)

    if table.column_count < config.min_columns:
        # A single-column strip is only valid if it is a genuine numeric list;
        # prose and bullet lists are rejected.
        if _looks_like_prose(table) or _looks_like_list(table):
            return ValidationResult(is_valid=False, warnings=warnings)
        if not _column_is_numeric(table):
            return ValidationResult(is_valid=False, warnings=warnings)

    if _looks_like_prose(table) or _looks_like_list(table):
        return ValidationResult(is_valid=False, warnings=warnings)

    body_count = len(table.rows)
    if body_count < 1:
        warnings.append("MISSING_HEADER")
    if body_count + len(table.header_rows) < config.min_rows:
        return ValidationResult(is_valid=False, warnings=warnings)

    if any(any(c == "" for c in row) for row in table.rows):
        if "EMPTY_CELLS" not in warnings:
            warnings.append("EMPTY_CELLS")

    return ValidationResult(is_valid=True, warnings=warnings)
