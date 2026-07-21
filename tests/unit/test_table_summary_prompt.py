"""Unit tests for the table-summary prompt builder."""

from app.prompts.table_summary_prompt import (
    SYSTEM_PROMPT,
    TableSummaryPromptInput,
    build_table_summary_prompt,
)


def _payload(**overrides) -> TableSummaryPromptInput:
    base = dict(
        table_title="Income Statement",
        section_title="Financials",
        flattened_headers=["Metric", "2024", "2025"],
        rows=[["Revenue", "12.4B", "14.6B"], ["Net income", "2.1B", "2.8B"]],
        units="billions",
        currency="$",
        max_rows=50,
    )
    base.update(overrides)
    return TableSummaryPromptInput(**base)


def test_prompt_includes_system_rules():
    system, _ = build_table_summary_prompt(_payload())
    assert system == SYSTEM_PROMPT
    assert "never invent" in system.lower() or "only use numbers" in system.lower()


def test_prompt_renders_table_content():
    _, user = build_table_summary_prompt(_payload())
    assert "Income Statement" in user
    assert "Financials" in user
    assert "Metric" in user
    assert "Revenue" in user
    assert "12.4B" in user
    assert "Units: billions" in user
    assert "Currency: $" in user


def test_prompt_truncates_rows_beyond_max():
    rows = [[f"Row {i}", str(i)] for i in range(100)]
    _, user = build_table_summary_prompt(_payload(rows=rows, max_rows=10))
    assert "additional rows omitted" in user
    assert "Row 9" in user
    assert "Row 50" not in user
