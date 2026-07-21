"""Table-summary prompt construction.

Builds the system and user messages sent to a language model when generating a
searchable, factual summary of a structured financial table. The prompt renders
the full structured table (title, section, headers, rows, units, currency) and
instructs the model to describe what the table represents without inventing any
values.
"""

from dataclasses import dataclass

# System instruction shared by every table-summary request. It constrains the
# model to describe only what is present in the table.
SYSTEM_PROMPT = (
    "You are a financial-analysis assistant. You write concise, factual summaries "
    "of tables extracted from financial documents. Follow these rules strictly:\n"
    "1. Describe what the table represents.\n"
    "2. Identify the important rows and columns.\n"
    "3. Mention time periods (years, quarters) when present.\n"
    "4. Note major increases or decreases and important totals.\n"
    "5. State units such as thousands, millions, or billions when present.\n"
    "6. Only use numbers that appear verbatim in the table. Never invent, infer, "
    "round, or compute new values.\n"
    "7. Write plain prose in 2 to 5 sentences. Do not use markdown or lists.\n"
    "If the table is unclear, describe only what is certain."
)


@dataclass(frozen=True)
class TableSummaryPromptInput:
    """Structured inputs used to render a table-summary prompt."""

    table_title: str | None
    section_title: str | None
    flattened_headers: list[str]
    rows: list[list[str]]
    units: str | None
    currency: str | None
    max_rows: int = 50


def _render_table(payload: TableSummaryPromptInput) -> str:
    """Render the structured table as a compact, deterministic text block."""
    lines: list[str] = []
    if payload.table_title:
        lines.append(f"Table title: {payload.table_title}")
    if payload.section_title:
        lines.append(f"Section: {payload.section_title}")
    if payload.units:
        lines.append(f"Units: {payload.units}")
    if payload.currency:
        lines.append(f"Currency: {payload.currency}")

    if payload.flattened_headers:
        lines.append("Columns: " + " | ".join(payload.flattened_headers))

    lines.append("Rows:")
    visible_rows = payload.rows[: payload.max_rows]
    for row in visible_rows:
        cells = [("" if cell is None else str(cell)) for cell in row]
        lines.append("  " + " | ".join(cells))

    hidden = len(payload.rows) - len(visible_rows)
    if hidden > 0:
        lines.append(f"  ... ({hidden} additional rows omitted)")

    return "\n".join(lines)


def build_table_summary_prompt(payload: TableSummaryPromptInput) -> tuple[str, str]:
    """Return the ``(system, user)`` messages for a table-summary request."""
    user = (
        "Summarize the following financial table. Use only values that appear in "
        "the table.\n\n" + _render_table(payload)
    )
    return SYSTEM_PROMPT, user
