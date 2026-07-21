"""Unit tests for TableSummaryService: validation, retry, and fallback."""

import pytest

from app.config import get_settings
from app.core.exceptions import AppException
from app.models.document import (
    Document,
    ProcessingStatus,
    TableExtractionStatus,
    TableSummaryStatus,
)
from app.models.page import Page
from app.models.table import Table
from app.services.table_summary_service import FALLBACK_MODEL, TableSummaryService

HEADERS = ["Metric", "2024", "2025"]
ROWS = [
    ["Revenue", "12.4 billion", "14.6 billion"],
    ["Net income", "2.1 billion", "2.8 billion"],
]


class FakeLLMClient:
    """Deterministic LLM stub returning queued responses or raising errors."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = 0

    def complete(self, system_prompt, user_prompt, *, temperature, max_output_tokens):
        self.calls += 1
        if not self._responses:
            return ""
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


async def _make_document_with_table(session) -> Document:
    document = Document(
        original_filename="doc.pdf",
        stored_filename="doc.pdf",
        file_path="/tmp/doc.pdf",
        file_hash="hash-summary-test",
        file_size=10,
        mime_type="application/pdf",
        processing_status=ProcessingStatus.COMPLETED,
        table_extraction_status=TableExtractionStatus.COMPLETED,
    )
    session.add(document)
    await session.flush()

    page = Page(
        document_id=document.id,
        page_number=1,
        width=600.0,
        height=800.0,
        raw_text="",
        cleaned_text="",
        text_blocks_json=[],
    )
    session.add(page)
    await session.flush()

    table = Table(
        document_id=document.id,
        page_id=page.id,
        source_page_number=1,
        section_title="Financials",
        table_index=0,
        table_title="Income Statement",
        headers_json={"header_rows": [HEADERS], "flattened_headers": HEADERS},
        rows_json=ROWS,
        markdown_content="| Metric | 2024 | 2025 |",
        raw_text="Metric\t2024\t2025",
        bounding_box_json={"x0": 0.0, "y0": 0.0, "x1": 1.0, "y1": 1.0},
        extraction_method="pdfplumber_lines",
        extraction_confidence=0.9,
        extraction_warnings_json=[],
        row_count=len(ROWS),
        column_count=len(HEADERS),
        units="billions",
        currency="$",
        table_fingerprint="fp-summary-test",
        is_continuation=False,
    )
    session.add(table)
    await session.commit()
    return document


async def test_generate_without_llm_uses_fallback(session_factory):
    settings = get_settings()
    async with session_factory() as session:
        document = await _make_document_with_table(session)
        service = TableSummaryService(session, settings, llm_client=None)
        doc, stats = await service.generate_summaries(document.id)
        assert doc.table_summary_status == TableSummaryStatus.COMPLETED
        assert stats.summary_count == 1
        assert stats.fallback_count == 1
        assert stats.source_model is None
        summary = await service.get_summary(document.id, (await _first_table_id(session)))
        assert summary.source_model == FALLBACK_MODEL
        assert summary.summary_text


async def test_generate_with_valid_llm_summary(session_factory):
    settings = get_settings()
    async with session_factory() as session:
        document = await _make_document_with_table(session)
        client = FakeLLMClient(
            ["Revenue rose from 12.4 billion to 14.6 billion between 2024 and 2025."]
        )
        service = TableSummaryService(session, settings, llm_client=client)
        _, stats = await service.generate_summaries(document.id)
        assert stats.validated_count == 1
        assert stats.fallback_count == 0
        assert stats.source_model == settings.llm_model
        assert client.calls == 1


async def test_generate_retries_then_falls_back_on_invented_values(session_factory):
    settings = get_settings()
    async with session_factory() as session:
        document = await _make_document_with_table(session)
        # Every attempt invents a value (99.9 billion) not present in the table.
        client = FakeLLMClient(
            ["Revenue reached 99.9 billion."] * settings.table_summary_max_attempts
        )
        service = TableSummaryService(session, settings, llm_client=client)
        _, stats = await service.generate_summaries(document.id)
        assert client.calls == settings.table_summary_max_attempts
        assert stats.fallback_count == 1
        summary = await service.get_summary(document.id, await _first_table_id(session))
        assert summary.source_model == FALLBACK_MODEL
        assert summary.validation_warnings_json


async def test_generate_retries_on_llm_error_then_succeeds(session_factory):
    settings = get_settings()
    async with session_factory() as session:
        document = await _make_document_with_table(session)
        client = FakeLLMClient(
            [
                AppException(code="LLM_REQUEST_FAILED", message="boom", status_code=502),
                "Net income increased from 2.1 billion to 2.8 billion.",
            ]
        )
        service = TableSummaryService(session, settings, llm_client=client)
        _, stats = await service.generate_summaries(document.id)
        assert stats.validated_count == 1
        assert stats.fallback_count == 0
        assert client.calls == 2


async def test_generate_requires_extracted_tables(session_factory):
    settings = get_settings()
    async with session_factory() as session:
        document = await _make_document_with_table(session)
        document.table_extraction_status = TableExtractionStatus.PENDING
        await session.commit()
        service = TableSummaryService(session, settings, llm_client=None)
        with pytest.raises(AppException) as exc:
            await service.generate_summaries(document.id)
        assert exc.value.code == "DOCUMENT_TABLES_NOT_EXTRACTED"


async def test_generate_rejects_concurrent_run(session_factory):
    settings = get_settings()
    async with session_factory() as session:
        document = await _make_document_with_table(session)
        document.table_summary_status = TableSummaryStatus.PROCESSING
        await session.commit()
        service = TableSummaryService(session, settings, llm_client=None)
        with pytest.raises(AppException) as exc:
            await service.generate_summaries(document.id)
        assert exc.value.code == "TABLE_SUMMARY_ALREADY_IN_PROGRESS"


async def test_regeneration_replaces_summaries(session_factory):
    settings = get_settings()
    async with session_factory() as session:
        document = await _make_document_with_table(session)
        service = TableSummaryService(session, settings, llm_client=None)
        await service.generate_summaries(document.id)
        _, stats = await service.generate_summaries(document.id)
        assert stats.summary_count == 1
        items, total = await service.list_summaries(document.id, page=1, page_size=10)
        assert total == 1
        assert len(items) == 1


async def test_get_summary_not_found(session_factory):
    from uuid import uuid4

    settings = get_settings()
    async with session_factory() as session:
        document = await _make_document_with_table(session)
        service = TableSummaryService(session, settings, llm_client=None)
        await service.generate_summaries(document.id)
        with pytest.raises(AppException) as exc:
            await service.get_summary(document.id, uuid4())
        assert exc.value.code == "TABLE_SUMMARY_NOT_FOUND"


async def _first_table_id(session):
    from sqlalchemy import select

    result = await session.execute(select(Table.id))
    return result.scalars().first()
