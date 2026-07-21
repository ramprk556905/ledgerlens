"""Markdown rendering for extracted tables.

Markdown is a display representation only; the structured JSON remains the
source of truth. Rendering escapes pipe characters, replaces line breaks,
preserves financial symbols, and always emits a consistent column count.
"""

_MISSING_HEADER_LABEL = ""


def _escape_cell(value: str) -> str:
    """Escape a cell for Markdown table use without losing content."""
    return value.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ").strip()


def _pad(row: list[str], width: int) -> list[str]:
    """Pad a row to ``width`` cells with empty strings (never truncates)."""
    return row + [""] * (width - len(row)) if len(row) < width else row


def render_markdown(headers: list[str], rows: list[list[str]]) -> str:
    """Render a Markdown table from flattened headers and body rows.

    Args:
        headers: Flattened header labels. May be empty (headerless table).
        rows: Body rows.

    Returns:
        A valid Markdown table string with a consistent column count.
    """
    width = max(
        [len(headers)] + [len(r) for r in rows],
        default=0,
    )
    if width == 0:
        return ""

    header_cells = _pad([_escape_cell(h) for h in headers], width) if headers else [""] * width
    separator = ["---"] * width

    lines = [
        "| " + " | ".join(header_cells) + " |",
        "| " + " | ".join(separator) + " |",
    ]
    for row in rows:
        cells = _pad([_escape_cell(c) for c in row], width)
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def render_raw_text(header_rows: list[list[str]], rows: list[list[str]]) -> str:
    """Render a plain tab-separated representation for debugging/comparison."""
    all_rows = list(header_rows) + list(rows)
    return "\n".join("\t".join(cell for cell in row) for row in all_rows)
