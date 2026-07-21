"""Business logic for table summarization.

Generates a searchable textual summary for every extracted table in a
document. Summaries are produced by an optional language model and validated so
that they never introduce numeric values absent from the source table. When no
model is configured, or when a model repeatedly produces invalid output, a
deterministic template summary built solely from table data is used instead,
guaranteeing that every table ends up with a summary. All transaction control
lives here; validation and prompt building are pure helpers.
"""

from dataclasses import dataclass
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.core.exceptions import AppException
from app.core.logging import get_logger
from app.models.document import (
    Document,
    TableExtractionStatus,
    TableSummaryStatus,
    reset_embedding_state,
)
from app.models.table import Table
from app.models.table_summary import TableSummary, _utcnow
from app.prompts.table_summary_prompt import (
    TableSummaryPromptInput,
    build_table_summary_prompt,
)
from app.repositories.document_repository import DocumentRepository
from app.repositories.table_repository import TableRepository
from app.repositories.table_summary_repository import TableSummaryRepository
from app.services.llm_client import LLMClient
from app.services.summary_validation import (
    build_fallback_summary,
    build_search_text,
    validate_summary_values,
)

logger = get_logger(__name__)

FALLBACK_MODEL = "fallback_template"


@dataclass
class SummaryStats:
    """Safe aggregate metrics returned to the API layer."""

    table_count: int
    summary_count: int
    validated_count: int
    fallback_count: int
    source_model: str | None


@dataclass
class _SummaryResult:
    """Outcome of summarizing a single table."""

    summary_text: str
    source_model: str
    is_validated: bool
    warnings: list[str]


class TableSummaryService:
    """Coordinates table-summary generation and retrieval for a document."""

    def __init__(
        self,
        session: AsyncSession,
        settings: Settings,
        llm_client: LLMClient | None = None,
    ) -> None:
        self.session = session
        self.settings = settings
        self.llm_client = llm_client
        self.documents = DocumentRepository(session)
        self.tables = TableRepository(session)
        self.summaries = TableSummaryRepository(session)

    async def _require_document(self, document_id: UUID) -> Document:
        """Return a document or raise ``DOCUMENT_NOT_FOUND`` (404)."""
        document = await self.documents.get_by_id(document_id)
        if document is None:
            raise AppException(
                code="DOCUMENT_NOT_FOUND",
                message="The requested document was not found.",
                status_code=404,
            )
        return document

    async def generate_summaries(self, document_id: UUID) -> tuple[Document, SummaryStats]:
        """Generate and persist summaries for every table in a document.

        Tables must have been extracted first. Existing summaries are replaced
        in a single transaction. A document with no tables succeeds with
        ``summary_count == 0``.

        Raises:
            AppException: ``DOCUMENT_NOT_FOUND`` (404),
                ``DOCUMENT_TABLES_NOT_EXTRACTED`` (409),
                ``TABLE_SUMMARY_ALREADY_IN_PROGRESS`` (409), or
                ``TABLE_SUMMARY_GENERATION_FAILED`` (500).
        """
        document = await self._require_document(document_id)

        if document.table_extraction_status != TableExtractionStatus.COMPLETED:
            raise AppException(
                code="DOCUMENT_TABLES_NOT_EXTRACTED",
                message="Tables must be extracted before summaries can be generated.",
                status_code=409,
            )

        if document.table_summary_status == TableSummaryStatus.PROCESSING:
            raise AppException(
                code="TABLE_SUMMARY_ALREADY_IN_PROGRESS",
                message="Table summarization is already in progress for this document.",
                status_code=409,
            )

        tables = await self.tables.list_all_by_document_id(document_id)

        document.table_summary_status = TableSummaryStatus.PROCESSING
        document.table_summary_error = None
        await self.session.commit()

        try:
            stats = await self._generate_and_persist(document, tables)
        except AppException:
            await self.session.rollback()
            await self._mark_failed(
                document, "TABLE_SUMMARY_GENERATION_FAILED", "Failed to generate summaries."
            )
            raise
        except Exception as exc:  # noqa: BLE001 - convert to safe error
            logger.exception("Unexpected error while summarizing tables for %s", document_id)
            await self.session.rollback()
            await self._mark_failed(
                document, "TABLE_SUMMARY_GENERATION_FAILED", "Failed to generate summaries."
            )
            raise AppException(
                code="TABLE_SUMMARY_GENERATION_FAILED",
                message="Failed to generate table summaries for the document.",
                status_code=500,
            ) from exc

        logger.info(
            "Summarized tables for document %s: tables=%d summaries=%d validated=%d "
            "fallbacks=%d model=%s status=%s",
            document_id,
            stats.table_count,
            stats.summary_count,
            stats.validated_count,
            stats.fallback_count,
            stats.source_model or "none",
            document.table_summary_status.value,
        )
        return document, stats

    async def _generate_and_persist(self, document: Document, tables: list[Table]) -> SummaryStats:
        """Delete prior summaries and insert freshly generated ones in one txn."""
        await self.summaries.delete_by_document_id(document.id)

        models: list[TableSummary] = []
        validated_count = 0
        fallback_count = 0
        for table in tables:
            result = self._summarize_table(table)
            headers, rows = self._table_content(table)
            search_text = build_search_text(
                table_title=table.table_title,
                section_title=table.section_title,
                flattened_headers=headers,
                rows=rows,
                units=table.units,
                currency=table.currency,
                summary_text=result.summary_text,
            )
            models.append(
                TableSummary(
                    document_id=document.id,
                    table_id=table.id,
                    summary_text=result.summary_text,
                    search_text=search_text,
                    source_model=result.source_model,
                    is_validated=result.is_validated,
                    validation_warnings_json=list(result.warnings),
                )
            )
            if result.is_validated:
                validated_count += 1
            if result.source_model == FALLBACK_MODEL:
                fallback_count += 1

        await self.summaries.create_many(models)

        document.table_summary_count = len(models)
        document.table_summary_status = TableSummaryStatus.COMPLETED
        document.table_summary_error = None
        document.table_summaries_generated_at = _utcnow()
        reset_embedding_state(document)
        await self.session.commit()

        return SummaryStats(
            table_count=len(tables),
            summary_count=len(models),
            validated_count=validated_count,
            fallback_count=fallback_count,
            source_model=self.settings.llm_model if self.llm_client is not None else None,
        )

    @staticmethod
    def _table_content(table: Table) -> tuple[list[str], list[list[str]]]:
        """Return a table's flattened headers and rows for summarization."""
        headers_json = table.headers_json or {}
        headers = headers_json.get("flattened_headers", []) or []
        rows = table.rows_json or []
        return headers, rows

    def _summarize_table(self, table: Table) -> _SummaryResult:
        """Summarize a single table with retry, validation, and fallback."""
        headers, rows = self._table_content(table)

        if self.llm_client is not None:
            result = self._summarize_with_llm(table, headers, rows)
            if result is not None:
                return result

        # No model available, or every attempt failed validation: use the
        # deterministic, hallucination-free fallback built from table data.
        fallback_text = build_fallback_summary(
            table_title=table.table_title,
            section_title=table.section_title,
            flattened_headers=headers,
            rows=rows,
            units=table.units,
            currency=table.currency,
        )
        is_valid, warnings = validate_summary_values(fallback_text, headers, rows)
        if self.llm_client is not None:
            warnings = [
                "Language model output failed value validation; used deterministic fallback.",
                *warnings,
            ]
        return _SummaryResult(
            summary_text=fallback_text,
            source_model=FALLBACK_MODEL,
            is_validated=is_valid,
            warnings=warnings,
        )

    def _summarize_with_llm(
        self, table: Table, headers: list[str], rows: list[list[str]]
    ) -> _SummaryResult | None:
        """Attempt a validated LLM summary; return ``None`` if all attempts fail."""
        assert self.llm_client is not None  # narrowed by caller
        system_prompt, user_prompt = build_table_summary_prompt(
            TableSummaryPromptInput(
                table_title=table.table_title,
                section_title=table.section_title,
                flattened_headers=headers,
                rows=rows,
                units=table.units,
                currency=table.currency,
                max_rows=self.settings.table_summary_max_rows_in_prompt,
            )
        )

        for attempt in range(1, self.settings.table_summary_max_attempts + 1):
            try:
                text = self.llm_client.complete(
                    system_prompt,
                    user_prompt,
                    temperature=self.settings.table_summary_temperature,
                    max_output_tokens=self.settings.table_summary_max_output_tokens,
                )
            except AppException:
                # Transient model/transport error: retry until attempts exhausted.
                continue

            text = text.strip()
            if not text:
                continue

            is_valid, _ = validate_summary_values(text, headers, rows)
            if is_valid:
                return _SummaryResult(
                    summary_text=text,
                    source_model=self.settings.llm_model,
                    is_validated=True,
                    warnings=[],
                )
            logger.info("Table %s summary attempt %d failed value validation.", table.id, attempt)

        return None

    async def _mark_failed(self, document: Document, code: str, message: str) -> None:
        """Record a summarization failure state (must follow a rollback)."""
        document.table_summary_status = TableSummaryStatus.FAILED
        document.table_summary_error = f"{code}: {message}"[:500]
        await self.session.commit()

    async def list_summaries(
        self,
        document_id: UUID,
        *,
        page: int,
        page_size: int,
    ) -> tuple[list[TableSummary], int]:
        """Return a page of summaries for a document plus the total count."""
        await self._require_document(document_id)
        offset = (page - 1) * page_size
        return await self.summaries.list_by_document_id(document_id, offset=offset, limit=page_size)

    async def get_summary(self, document_id: UUID, table_id: UUID) -> TableSummary:
        """Return the summary for a table in a document or raise 404."""
        await self._require_document(document_id)
        summary = await self.summaries.get_by_table_id(table_id)
        if summary is None or summary.document_id != document_id:
            raise AppException(
                code="TABLE_SUMMARY_NOT_FOUND",
                message="No summary was found for the requested table.",
                status_code=404,
            )
        return summary
