"""Pure helpers for table-summary validation, search text, and fallback.

These functions contain no I/O and no database access so they can be unit
tested in isolation. The central guarantee is that a generated summary must not
introduce numeric values that do not appear in the source table.
"""

import re

# Words that scale a number, mapped to a single canonical suffix so that
# "12.4 billion" and a table cell of "12.4B" compare equal.
_SCALE_MAP = {
    "billion": "b",
    "billions": "b",
    "bn": "b",
    "b": "b",
    "million": "m",
    "millions": "m",
    "mn": "m",
    "m": "m",
    "thousand": "k",
    "thousands": "k",
    "k": "k",
    "crore": "cr",
    "crores": "cr",
    "lakh": "lakh",
    "lakhs": "lakh",
    "percent": "%",
    "percentage": "%",
    "pct": "%",
    "%": "%",
}

# A number (with optional grouping commas and decimals) followed by an optional
# scale word or percent sign.
_NUMBER_RE = re.compile(
    r"(?P<num>\d[\d,]*(?:\.\d+)?)\s*"
    r"(?P<scale>billions?|millions?|thousands?|bn|mn|crores?|lakhs?|percentage|percent|pct|%|b|m|k)?",
    re.IGNORECASE,
)

# Numbers that are ubiquitous structural references (never treated as invented
# financial values even if absent from the table).
_TRIVIAL_CORES = {"0", "1", "2"}


def _canonical(num: str, scale: str | None) -> str:
    """Return the canonical comparison form of a number and optional scale."""
    digits = num.replace(",", "")
    suffix = _SCALE_MAP.get(scale.lower(), "") if scale else ""
    return digits + suffix


def extract_numeric_cores(text: str) -> set[str]:
    """Return the set of canonical numeric tokens contained in ``text``."""
    cores: set[str] = set()
    for match in _NUMBER_RE.finditer(text):
        core = _canonical(match.group("num"), match.group("scale"))
        if core:
            cores.add(core)
    return cores


def table_numeric_cores(flattened_headers: list[str], rows: list[list[str]]) -> set[str]:
    """Return every canonical numeric token present in a table's cells."""
    cores: set[str] = set()
    for header in flattened_headers:
        cores |= extract_numeric_cores(header)
    for row in rows:
        for cell in row:
            if cell:
                cores |= extract_numeric_cores(str(cell))
    return cores


def validate_summary_values(
    summary_text: str,
    flattened_headers: list[str],
    rows: list[list[str]],
) -> tuple[bool, list[str]]:
    """Check that every numeric value in the summary appears in the table.

    Returns ``(is_valid, warnings)`` where ``warnings`` lists any numeric tokens
    found in the summary but not present in the table. Trivial structural
    numbers (0, 1, 2) are ignored to avoid false rejections.
    """
    summary_cores = extract_numeric_cores(summary_text)
    table_cores = table_numeric_cores(flattened_headers, rows)

    invented = sorted(
        core for core in summary_cores if core not in table_cores and core not in _TRIVIAL_CORES
    )
    if invented:
        return False, [f"Summary references values not found in the table: {', '.join(invented)}"]
    return True, []


def _row_labels(rows: list[list[str]], limit: int = 20) -> list[str]:
    """Return the non-empty first-column labels of body rows."""
    labels: list[str] = []
    for row in rows:
        if row and row[0]:
            labels.append(str(row[0]).strip())
        if len(labels) >= limit:
            break
    return labels


def build_search_text(
    *,
    table_title: str | None,
    section_title: str | None,
    flattened_headers: list[str],
    rows: list[list[str]],
    units: str | None,
    currency: str | None,
    summary_text: str,
    max_value_cells: int = 60,
) -> str:
    """Build the combined search representation for a table summary.

    Combines the table title, section, headers, row labels, a bounded set of
    cell values, unit/currency hints, and the summary text (per the search
    design that queries run against title, summary, headers, row labels, and
    selected values).
    """
    parts: list[str] = []
    if table_title:
        parts.append(table_title.strip())
    if section_title:
        parts.append(section_title.strip())
    if flattened_headers:
        parts.append("Columns: " + " | ".join(h.strip() for h in flattened_headers if h))

    labels = _row_labels(rows)
    if labels:
        parts.append("Rows: " + " | ".join(labels))

    values: list[str] = []
    for row in rows:
        for cell in row:
            if cell and str(cell).strip():
                values.append(str(cell).strip())
            if len(values) >= max_value_cells:
                break
        if len(values) >= max_value_cells:
            break
    if values:
        parts.append("Values: " + " ".join(values))

    hints: list[str] = []
    if units:
        hints.append(f"Units: {units}")
    if currency:
        hints.append(f"Currency: {currency}")
    if hints:
        parts.append(" ".join(hints))

    parts.append(summary_text.strip())
    return "\n".join(p for p in parts if p)


def build_fallback_summary(
    *,
    table_title: str | None,
    section_title: str | None,
    flattened_headers: list[str],
    rows: list[list[str]],
    units: str | None,
    currency: str | None,
) -> str:
    """Build a deterministic, hallucination-free summary from table data only.

    Used when a language model is unavailable or repeatedly produces summaries
    that fail value validation. It references only structural elements (title,
    section, column headers, row labels, unit/currency hints) that come directly
    from the table, so it never introduces invented values.
    """
    sentences: list[str] = []

    subject = "This table"
    if table_title:
        subject = f"This table, titled '{table_title.strip()}',"
    if section_title:
        sentences.append(f"{subject} appears in the section '{section_title.strip()}'.")
    else:
        sentences.append(f"{subject} was extracted from the document.")

    real_headers = [h.strip() for h in flattened_headers if h and h.strip()]
    if real_headers:
        sentences.append("It contains the columns: " + ", ".join(real_headers) + ".")

    labels = _row_labels(rows)
    if labels:
        sentences.append("The rows cover: " + ", ".join(labels) + ".")

    hints: list[str] = []
    if units:
        hints.append(f"values are expressed in {units}")
    if currency:
        hints.append(f"amounts are reported in {currency}")
    if hints:
        sentences.append("Where indicated, " + " and ".join(hints) + ".")

    if not sentences:
        sentences.append("This table was extracted from the document.")
    return " ".join(sentences)
