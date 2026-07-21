"""Business logic for structured table extraction.

Coordinates extraction of financial tables from a processed document. All
transaction control lives here; the extraction pipeline is pure and never
touches the database. Library errors are converted to safe application
exceptions and persisted as a failure state.
"""

import time
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.core.exceptions import AppException
from app.core.logging import get_logger
from app.models.document import Document, ProcessingStatus, TableExtractionStatus
from app.models.page import Page
from app.models.table import Table, _utcnow
from app.parsers.tables.pipeline import extract_document_tables
from app.parsers.tables.types import (
    ExtractedTable,
    PageContext,
    TableConfig,
    TableExtractionResult,
)
from app.repositories.document_repository import DocumentRepository
from app.repositories.page_repository import PageRepository
from app.repositories.table_repository import TableRepository

logger = get_logger(__name__)


@dataclass
class ExtractionStats:
    """Safe aggregate metrics returned to the API layer."""

    table_count: int
    pages_scanned: int
    candidate_count: int
    duplicate_count: int
    fallback_count: int
    methods_used: list[str]


class TableExtractionService:
    """Coordinates table extraction and retrieval for a document."""

    def __init__(self, session: AsyncSession, settings: Settings) -> None:
        self.session = session
        self.settings = settings
        self.documents = DocumentRepository(session)
        self.pages = PageRepository(session)
        self.tables = TableRepository(session)

    def _table_config(self) -> TableConfig:
        """Build the extraction configuration from application settings."""
        s = self.settings
        return TableConfig(
            min_rows=s.table_min_rows,
            min_columns=s.table_min_columns,
            min_confidence=s.table_min_confidence,
            enable_camelot=s.table_enable_camelot,
            try_lattice=s.table_try_lattice,
            try_stream=s.table_try_stream,
            max_tables_per_page=s.table_max_tables_per_page,
            max_rows=s.table_max_rows,
            max_columns=s.table_max_columns,
            continuation_header_similarity=s.table_continuation_header_similarity,
            duplicate_bbox_tolerance=s.table_duplicate_bbox_tolerance,
        )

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

    @staticmethod
    def _page_contexts(pages: list[Page]) -> list[PageContext]:
        """Build pipeline page contexts from stored page metadata."""
        contexts: list[PageContext] = []
        for page in pages:
            blocks = page.text_blocks_json or []
            if not isinstance(blocks, list):
                blocks = []
            contexts.append(
                PageContext(
                    page_number=page.page_number,
                    width=float(page.width or 0.0),
                    height=float(page.height or 0.0),
                    blocks=blocks,
                )
            )
        return contexts

    async def extract_tables(self, document_id: UUID) -> tuple[Document, ExtractionStats]:
        """Extract and persist tables for a processed document.

        Re-extraction policy: a document whose ``processing_status`` is
        ``completed`` may be (re)extracted. Existing tables are deleted and
        recreated in a single transaction. A document currently extracting is
        rejected to prevent concurrent runs. A document with no detected tables
        succeeds with ``table_count == 0``.

        Raises:
            AppException: ``DOCUMENT_NOT_FOUND`` (404),
                ``DOCUMENT_NOT_PROCESSED`` (409),
                ``TABLE_EXTRACTION_ALREADY_IN_PROGRESS`` (409),
                ``DOCUMENT_FILE_NOT_FOUND`` (422), or
                ``TABLE_EXTRACTION_FAILED`` (500).
        """
        document = await self._require_document(document_id)

        if document.processing_status != ProcessingStatus.COMPLETED:
            raise AppException(
                code="DOCUMENT_NOT_PROCESSED",
                message="The document must be processed before table extraction.",
                status_code=409,
            )

        if document.table_extraction_status == TableExtractionStatus.PROCESSING:
            raise AppException(
                code="TABLE_EXTRACTION_ALREADY_IN_PROGRESS",
                message="Table extraction is already in progress for this document.",
                status_code=409,
            )

        file_path = Path(document.file_path)
        if not file_path.exists():
            raise AppException(
                code="DOCUMENT_FILE_NOT_FOUND",
                message="The stored document file could not be located.",
                status_code=422,
            )

        pages = await self.pages.list_by_document(document_id)
        page_id_by_number = {page.page_number: page.id for page in pages}
        page_contexts = self._page_contexts(pages)

        document.table_extraction_status = TableExtractionStatus.PROCESSING
        document.table_extraction_error = None
        await self.session.commit()

        started = time.perf_counter()
        try:
            result = extract_document_tables(file_path, page_contexts, self._table_config())
            await self._persist(document, result, page_id_by_number)
        except AppException:
            await self.session.rollback()
            await self._mark_failed(
                document, "TABLE_EXTRACTION_FAILED", "Failed to extract tables."
            )
            raise
        except Exception as exc:  # noqa: BLE001 - convert to safe error
            logger.exception("Unexpected error while extracting tables for %s", document_id)
            await self.session.rollback()
            await self._mark_failed(
                document, "TABLE_EXTRACTION_FAILED", "Failed to extract tables."
            )
            raise AppException(
                code="TABLE_EXTRACTION_FAILED",
                message="Failed to extract tables for the document.",
                status_code=500,
            ) from exc

        duration_ms = int((time.perf_counter() - started) * 1000)
        confidences = [t.extraction_confidence for t in result.tables]
        avg_conf = round(sum(confidences) / len(confidences), 4) if confidences else 0.0
        logger.info(
            "Extracted tables for document %s: pages_scanned=%d candidates=%d tables=%d "
            "duplicates=%d fallbacks=%d methods=%s avg_confidence=%.4f duration_ms=%d status=%s",
            document_id,
            result.pages_scanned,
            result.candidate_count,
            len(result.tables),
            result.duplicate_count,
            result.fallback_count,
            ",".join(sorted(result.methods_used)),
            avg_conf,
            duration_ms,
            document.table_extraction_status.value,
        )

        stats = ExtractionStats(
            table_count=len(result.tables),
            pages_scanned=result.pages_scanned,
            candidate_count=result.candidate_count,
            duplicate_count=result.duplicate_count,
            fallback_count=result.fallback_count,
            methods_used=sorted(result.methods_used),
        )
        return document, stats

    async def _persist(
        self,
        document: Document,
        result: TableExtractionResult,
        page_id_by_number: dict[int, UUID],
    ) -> None:
        """Delete prior tables and insert the new set in one transaction.

        Continuation links reference other tables in the same batch by list
        index; they are resolved to database ids after an initial flush.
        """
        await self.tables.delete_by_document_id(document.id)

        models: list[Table] = []
        for extracted in result.tables:
            page_id = page_id_by_number.get(extracted.page_number)
            if page_id is None:
                # Skip tables whose page is not persisted (defensive).
                continue
            models.append(self._to_model(document.id, page_id, extracted))

        await self.tables.create_many(models)
        # Flush to assign primary keys before resolving continuation links.
        await self.session.flush()

        for model, extracted in zip(models, result.tables, strict=False):
            if extracted.is_continuation and extracted.continuation_parent_index is not None:
                parent_index = extracted.continuation_parent_index
                if 0 <= parent_index < len(models):
                    model.continuation_of_table_id = models[parent_index].id

        document.table_count = len(models)
        document.table_extraction_status = TableExtractionStatus.COMPLETED
        document.table_extraction_error = None
        document.tables_extracted_at = _utcnow()
        await self.session.commit()

    @staticmethod
    def _to_model(document_id: UUID, page_id: UUID, extracted: ExtractedTable) -> Table:
        """Map a pipeline :class:`ExtractedTable` onto a :class:`Table`."""
        x0, y0, x1, y1 = extracted.bbox
        return Table(
            document_id=document_id,
            page_id=page_id,
            source_page_number=extracted.page_number,
            section_title=extracted.section_title,
            table_index=extracted.table_index,
            table_title=extracted.table_title,
            headers_json={
                "header_rows": extracted.header_rows,
                "flattened_headers": extracted.flattened_headers,
            },
            rows_json=extracted.rows,
            markdown_content=extracted.markdown_content,
            raw_text=extracted.raw_text,
            bounding_box_json={"x0": x0, "y0": y0, "x1": x1, "y1": y1},
            extraction_method=extracted.extraction_method,
            extraction_confidence=extracted.extraction_confidence,
            extraction_warnings_json=list(extracted.warnings),
            row_count=extracted.row_count,
            column_count=extracted.column_count,
            units=extracted.units,
            currency=extracted.currency,
            table_fingerprint=extracted.fingerprint,
            is_continuation=extracted.is_continuation,
        )

    async def _mark_failed(self, document: Document, code: str, message: str) -> None:
        """Record a table-extraction failure state (must follow a rollback)."""
        document.table_extraction_status = TableExtractionStatus.FAILED
        document.table_extraction_error = f"{code}: {message}"[:500]
        await self.session.commit()

    async def list_tables(
        self,
        document_id: UUID,
        *,
        page: int,
        page_size: int,
        page_number: int | None = None,
        section_title: str | None = None,
        extraction_method: str | None = None,
        min_confidence: float | None = None,
    ) -> tuple[list[Table], int]:
        """Return a page of tables for a document plus the total count."""
        await self._require_document(document_id)
        offset = (page - 1) * page_size
        return await self.tables.list_by_document_id(
            document_id,
            offset=offset,
            limit=page_size,
            page_number=page_number,
            section_title=section_title,
            extraction_method=extraction_method,
            min_confidence=min_confidence,
        )

    async def get_table(self, document_id: UUID, table_id: UUID) -> Table:
        """Return a table that belongs to a document or raise 404."""
        await self._require_document(document_id)
        table = await self.tables.get_by_id(table_id)
        if table is None or table.document_id != document_id:
            raise AppException(
                code="TABLE_NOT_FOUND",
                message="The requested table was not found.",
                status_code=404,
            )
        return table
