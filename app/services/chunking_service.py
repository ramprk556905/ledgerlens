"""Business logic for paragraph-aware chunk generation.

Splits each stored paragraph into small, searchable chunks while preserving a
reference to the source paragraph, page, and section. All transaction control
lives here; the chunking algorithm is pure and never touches the database.
Library errors are converted to safe application exceptions.
"""

import time
from datetime import UTC, datetime
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.chunking.paragraph_chunker import chunk_paragraph
from app.chunking.tokenizer import Tokenizer, get_tokenizer
from app.chunking.types import ChunkingConfig
from app.config import Settings
from app.core.exceptions import AppException
from app.core.logging import get_logger
from app.models.document import (
    ChunkingStatus,
    Document,
    ProcessingStatus,
    reset_embedding_state,
)
from app.models.paragraph import Paragraph
from app.models.text_chunk import TextChunk
from app.repositories.document_repository import DocumentRepository
from app.repositories.paragraph_repository import ParagraphRepository
from app.repositories.text_chunk_repository import TextChunkRepository

logger = get_logger(__name__)


def _utcnow() -> datetime:
    """Return the current timezone-aware UTC timestamp."""
    return datetime.now(UTC)


class ChunkingService:
    """Coordinates chunk generation and retrieval for a document."""

    def __init__(self, session: AsyncSession, settings: Settings) -> None:
        self.session = session
        self.settings = settings
        self.documents = DocumentRepository(session)
        self.paragraphs = ParagraphRepository(session)
        self.chunks = TextChunkRepository(session)

    def _chunking_config(self) -> ChunkingConfig:
        """Build the token-budget configuration from application settings."""
        return ChunkingConfig(
            target_tokens=self.settings.chunk_target_tokens,
            overlap_tokens=self.settings.chunk_overlap_tokens,
            max_tokens=self.settings.chunk_max_tokens,
            min_tokens=self.settings.chunk_min_tokens,
        )

    def _tokenizer(self) -> Tokenizer:
        """Return the configured tokenizer."""
        return get_tokenizer(
            name=self.settings.chunk_tokenizer,
            encoding=self.settings.chunk_tokenizer_encoding,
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

    async def chunk_document(self, document_id: UUID) -> tuple[Document, int, int]:
        """Generate chunks for a processed document.

        Regeneration policy: a document whose ``processing_status`` is
        ``completed`` may be (re)chunked. Any existing chunks are deleted and
        recreated in a single transaction. A document currently chunking is
        rejected to prevent concurrent runs.

        Args:
            document_id: The document to chunk.

        Returns:
            A tuple of ``(document, paragraph_count, chunk_count)``.

        Raises:
            AppException: ``DOCUMENT_NOT_FOUND`` (404),
                ``DOCUMENT_NOT_PROCESSED`` (409),
                ``CHUNKING_ALREADY_IN_PROGRESS`` (409),
                ``NO_PARAGRAPHS_FOUND`` (422), or
                ``CHUNK_GENERATION_FAILED`` (500).
        """
        document = await self._require_document(document_id)

        if document.processing_status != ProcessingStatus.COMPLETED:
            raise AppException(
                code="DOCUMENT_NOT_PROCESSED",
                message="The document must be processed before chunking.",
                status_code=409,
            )

        if document.chunking_status == ChunkingStatus.PROCESSING:
            raise AppException(
                code="CHUNKING_ALREADY_IN_PROGRESS",
                message="Chunk generation is already in progress for this document.",
                status_code=409,
            )

        paragraphs = await self.paragraphs.list_by_document_ordered(document_id)
        if not paragraphs:
            raise AppException(
                code="NO_PARAGRAPHS_FOUND",
                message="The document has no paragraphs to chunk.",
                status_code=422,
            )

        # Mark as processing and persist so concurrent requests are rejected.
        document.chunking_status = ChunkingStatus.PROCESSING
        document.chunking_error = None
        await self.session.commit()

        started = time.perf_counter()
        try:
            chunk_count = await self._generate(document, paragraphs)
        except AppException:
            await self.session.rollback()
            await self._mark_failed(
                document, "CHUNK_GENERATION_FAILED", "Failed to generate chunks."
            )
            raise
        except Exception as exc:  # noqa: BLE001 - convert to safe error
            logger.exception("Unexpected error while chunking document %s", document_id)
            await self.session.rollback()
            await self._mark_failed(
                document, "CHUNK_GENERATION_FAILED", "Failed to generate chunks."
            )
            raise AppException(
                code="CHUNK_GENERATION_FAILED",
                message="Failed to generate chunks for the document.",
                status_code=500,
            ) from exc

        duration_ms = int((time.perf_counter() - started) * 1000)
        logger.info(
            "Chunked document %s: paragraphs=%d chunks=%d duration_ms=%d status=%s",
            document_id,
            len(paragraphs),
            chunk_count,
            duration_ms,
            document.chunking_status.value,
        )
        return document, len(paragraphs), chunk_count

    async def _generate(self, document: Document, paragraphs: list[Paragraph]) -> int:
        """Delete prior chunks and create new ones in a single transaction."""
        config = self._chunking_config()
        tokenizer = self._tokenizer()

        await self.chunks.delete_by_document_id(document.id)

        chunk_models: list[TextChunk] = []
        token_counts: list[int] = []
        for paragraph in paragraphs:
            for chunk in chunk_paragraph(paragraph.full_text, config, tokenizer):
                chunk_models.append(
                    TextChunk(
                        document_id=document.id,
                        page_id=paragraph.page_id,
                        paragraph_id=paragraph.id,
                        section_title=paragraph.section_title,
                        chunk_index=chunk.chunk_index,
                        chunk_text=chunk.text,
                        search_text=chunk.search_text,
                        start_char=chunk.start_char,
                        end_char=chunk.end_char,
                        token_count=chunk.token_count,
                    )
                )
                token_counts.append(chunk.token_count)

        await self.chunks.create_many(chunk_models)

        document.chunk_count = len(chunk_models)
        document.chunking_status = ChunkingStatus.COMPLETED
        document.chunking_error = None
        document.chunked_at = _utcnow()
        reset_embedding_state(document)
        await self.session.commit()

        if token_counts:
            logger.info(
                "Chunk token stats for document %s: min=%d max=%d avg=%.1f",
                document.id,
                min(token_counts),
                max(token_counts),
                sum(token_counts) / len(token_counts),
            )
        return len(chunk_models)

    async def _mark_failed(self, document: Document, code: str, message: str) -> None:
        """Record a chunking failure state (must follow a rollback)."""
        document.chunking_status = ChunkingStatus.FAILED
        document.chunking_error = f"{code}: {message}"[:500]
        await self.session.commit()

    async def list_chunks(
        self,
        document_id: UUID,
        *,
        page: int,
        page_size: int,
        page_number: int | None = None,
        paragraph_id: UUID | None = None,
        section_title: str | None = None,
    ) -> tuple[list[TextChunk], int]:
        """Return a page of chunks for a document plus the total count."""
        await self._require_document(document_id)
        offset = (page - 1) * page_size
        return await self.chunks.list_by_document_id(
            document_id,
            offset=offset,
            limit=page_size,
            page_number=page_number,
            paragraph_id=paragraph_id,
            section_title=section_title,
        )

    async def get_chunk(self, document_id: UUID, chunk_id: UUID) -> TextChunk:
        """Return a chunk that belongs to a document or raise 404."""
        await self._require_document(document_id)
        chunk = await self.chunks.get_by_id(chunk_id)
        if chunk is None or chunk.document_id != document_id:
            raise AppException(
                code="CHUNK_NOT_FOUND",
                message="The requested chunk was not found.",
                status_code=404,
            )
        return chunk
