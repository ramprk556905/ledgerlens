"""Business logic for PDF ingestion: parsing, analysis, and persistence.

Orchestrates the parser and detection pipeline and persists pages and
paragraphs. All transaction control lives here; the parser and detectors are
pure and never touch the database. Library errors are converted to safe
application exceptions and never leaked to clients.
"""

import time
from pathlib import Path
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.core.exceptions import AppException
from app.core.logging import get_logger
from app.models.document import Document, ProcessingStatus
from app.models.page import Page
from app.models.paragraph import Paragraph
from app.parsers.analyzer import analyze_document
from app.parsers.pdf_parser import parse_pdf
from app.parsers.types import AnalysisConfig, StructuredDocument
from app.repositories.document_repository import DocumentRepository
from app.repositories.page_repository import PageRepository
from app.repositories.paragraph_repository import ParagraphRepository

logger = get_logger(__name__)


class DocumentProcessingService:
    """Coordinates parsing, analysis, and persistence for a document."""

    def __init__(self, session: AsyncSession, settings: Settings) -> None:
        self.session = session
        self.settings = settings
        self.documents = DocumentRepository(session)
        self.pages = PageRepository(session)
        self.paragraphs = ParagraphRepository(session)

    def _analysis_config(self) -> AnalysisConfig:
        """Build detection thresholds from application settings."""
        return AnalysisConfig(
            header_region_ratio=self.settings.header_region_ratio,
            footer_region_ratio=self.settings.footer_region_ratio,
            repeated_block_min_page_ratio=self.settings.repeated_block_min_page_ratio,
            min_heading_font_ratio=self.settings.min_heading_font_ratio,
            max_heading_length=self.settings.max_heading_length,
            min_paragraph_length=self.settings.min_paragraph_length,
        )

    async def process_document(self, document_id: UUID) -> tuple[Document, int]:
        """Parse, analyze, and persist the content of a stored document.

        Reprocessing policy: documents in ``uploaded``, ``failed``, or
        ``completed`` status may be processed. Reprocessing deletes prior pages
        and paragraphs in the same transaction. A document currently in
        ``processing`` status is rejected to prevent concurrent runs.

        Args:
            document_id: The document to process.

        Returns:
            A tuple of the refreshed document and its paragraph count.

        Raises:
            AppException: ``DOCUMENT_NOT_FOUND`` (404),
                ``DOCUMENT_ALREADY_PROCESSING`` (409),
                ``DOCUMENT_FILE_NOT_FOUND`` (422), parser errors (422), or
                ``DOCUMENT_PROCESSING_FAILED`` (500).
        """
        document = await self.documents.get_by_id(document_id)
        if document is None:
            raise AppException(
                code="DOCUMENT_NOT_FOUND",
                message="The requested document was not found.",
                status_code=404,
            )

        if document.processing_status == ProcessingStatus.PROCESSING:
            raise AppException(
                code="DOCUMENT_ALREADY_PROCESSING",
                message="The document is already being processed.",
                status_code=409,
            )

        file_path = Path(document.file_path)
        if not file_path.exists():
            await self._mark_failed(
                document,
                "DOCUMENT_FILE_NOT_FOUND",
                "The stored document file could not be found.",
            )
            raise AppException(
                code="DOCUMENT_FILE_NOT_FOUND",
                message="The stored document file could not be found.",
                status_code=422,
            )

        # Mark as processing and persist so concurrent requests are rejected.
        document.processing_status = ProcessingStatus.PROCESSING
        document.processing_error = None
        await self.session.commit()

        started = time.perf_counter()
        try:
            structured = self._parse_and_analyze(file_path)
        except AppException as exc:
            await self.session.rollback()
            await self._mark_failed(document, exc.code, exc.message)
            raise
        except Exception as exc:  # noqa: BLE001 - convert to safe error
            logger.exception("Unexpected error while parsing document %s", document_id)
            await self.session.rollback()
            await self._mark_failed(
                document, "DOCUMENT_PROCESSING_FAILED", "Failed to process the document."
            )
            raise AppException(
                code="DOCUMENT_PROCESSING_FAILED",
                message="Failed to process the document.",
                status_code=500,
            ) from exc

        paragraph_count = await self._persist(document, structured)

        duration_ms = int((time.perf_counter() - started) * 1000)
        logger.info(
            "Processed document %s: pages=%d paragraphs=%d duration_ms=%d",
            document_id,
            len(structured.pages),
            paragraph_count,
            duration_ms,
        )
        return document, paragraph_count

    def _parse_and_analyze(self, file_path: Path) -> StructuredDocument:
        """Run the pure parsing and detection pipeline (no persistence)."""
        parsed = parse_pdf(file_path, max_pages=self.settings.pdf_max_pages)
        return analyze_document(parsed, self._analysis_config())

    async def _persist(self, document: Document, structured: StructuredDocument) -> int:
        """Persist pages and paragraphs for a document in one transaction."""
        try:
            # Remove prior content (reprocessing); paragraphs first for FK safety.
            await self.paragraphs.delete_by_document_id(document.id)
            await self.pages.delete_by_document_id(document.id)

            page_models = [
                Page(
                    document_id=document.id,
                    page_number=page.page_number,
                    width=page.width,
                    height=page.height,
                    raw_text=page.raw_text,
                    cleaned_text=page.cleaned_text,
                    text_blocks_json=page.text_blocks,
                )
                for page in structured.pages
            ]
            await self.pages.create_pages(page_models)
            page_id_by_number = {p.page_number: p.id for p in page_models}

            paragraph_models = [
                Paragraph(
                    document_id=document.id,
                    page_id=page_id_by_number[paragraph.page_number],
                    section_title=paragraph.section_title,
                    paragraph_index=paragraph.paragraph_index,
                    full_text=paragraph.full_text,
                    token_count=paragraph.token_count,
                    bounding_box_json={
                        "x0": paragraph.bbox[0],
                        "y0": paragraph.bbox[1],
                        "x1": paragraph.bbox[2],
                        "y1": paragraph.bbox[3],
                    },
                    font_metadata_json=paragraph.font_metadata,
                )
                for paragraph in structured.paragraphs
            ]
            await self.paragraphs.create_paragraphs(paragraph_models)

            document.total_pages = len(page_models)
            document.processing_status = ProcessingStatus.COMPLETED
            document.processing_error = None

            await self.session.commit()
            return len(paragraph_models)
        except Exception as exc:  # noqa: BLE001 - convert to safe error
            logger.exception("Failed to persist processed document %s", document.id)
            await self.session.rollback()
            await self._mark_failed(
                document, "DOCUMENT_PROCESSING_FAILED", "Failed to store processed content."
            )
            raise AppException(
                code="DOCUMENT_PROCESSING_FAILED",
                message="Failed to store the processed document.",
                status_code=500,
            ) from exc

    async def _mark_failed(self, document: Document, code: str, message: str) -> None:
        """Record a failure state for a document (must follow a rollback)."""
        document.processing_status = ProcessingStatus.FAILED
        document.processing_error = f"{code}: {message}"[:500]
        await self.session.commit()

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

    async def list_pages(self, document_id: UUID) -> tuple[Document, list[Page]]:
        """Return a document and its ordered pages."""
        document = await self._require_document(document_id)
        pages = await self.pages.list_by_document(document_id)
        return document, pages

    async def get_page(self, document_id: UUID, page_number: int) -> Page:
        """Return a specific page or raise ``PAGE_NOT_FOUND`` (404)."""
        await self._require_document(document_id)
        page = await self.pages.get_by_page_number(document_id, page_number)
        if page is None:
            raise AppException(
                code="PAGE_NOT_FOUND",
                message="The requested page was not found.",
                status_code=404,
            )
        return page

    async def list_paragraphs(self, document_id: UUID) -> tuple[Document, list[Paragraph]]:
        """Return a document and its ordered paragraphs."""
        document = await self._require_document(document_id)
        paragraphs = await self.paragraphs.list_by_document(document_id)
        return document, paragraphs
