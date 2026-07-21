"""Repository encapsulating all database access for text chunks."""

from uuid import UUID

from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.models.page import Page
from app.models.paragraph import Paragraph
from app.models.text_chunk import TextChunk


class TextChunkRepository:
    """Persistence operations for :class:`TextChunk` entities."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create_many(self, chunks: list[TextChunk]) -> list[TextChunk]:
        """Stage a batch of chunks for insertion (service commits)."""
        if not chunks:
            return []
        self.session.add_all(chunks)
        return chunks

    async def delete_by_document_id(self, document_id: UUID) -> None:
        """Delete all chunks for a document (used when regenerating)."""
        await self.session.execute(delete(TextChunk).where(TextChunk.document_id == document_id))

    async def count_by_document_id(self, document_id: UUID) -> int:
        """Return the number of chunks stored for a document."""
        stmt = (
            select(func.count()).select_from(TextChunk).where(TextChunk.document_id == document_id)
        )
        return (await self.session.execute(stmt)).scalar_one()

    async def count_by_paragraph_id(self, paragraph_id: UUID) -> int:
        """Return the number of chunks stored for a paragraph."""
        stmt = (
            select(func.count())
            .select_from(TextChunk)
            .where(TextChunk.paragraph_id == paragraph_id)
        )
        return (await self.session.execute(stmt)).scalar_one()

    async def get_by_id(self, chunk_id: UUID) -> TextChunk | None:
        """Return a chunk by id with its page eagerly loaded, or ``None``."""
        stmt = (
            select(TextChunk).where(TextChunk.id == chunk_id).options(selectinload(TextChunk.page))
        )
        return (await self.session.execute(stmt)).scalar_one_or_none()

    async def list_all_by_document_id(self, document_id: UUID) -> list[TextChunk]:
        """Return every chunk for a document ordered deterministically.

        Used by the embedding pipeline to embed all of a document's chunks. The
        associated :class:`Page` is eagerly loaded for downstream provenance.
        """
        stmt = (
            select(TextChunk)
            .join(Paragraph, TextChunk.paragraph_id == Paragraph.id)
            .join(Page, TextChunk.page_id == Page.id)
            .where(TextChunk.document_id == document_id)
            .order_by(
                Page.page_number.asc(),
                Paragraph.paragraph_index.asc(),
                TextChunk.chunk_index.asc(),
            )
            .options(selectinload(TextChunk.page))
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def list_by_document_id(
        self,
        document_id: UUID,
        *,
        offset: int,
        limit: int,
        page_number: int | None = None,
        paragraph_id: UUID | None = None,
        section_title: str | None = None,
    ) -> tuple[list[TextChunk], int]:
        """Return a page of chunks for a document plus the total match count.

        Chunks are ordered by physical page number, paragraph index, then
        chunk index. The associated :class:`Page` is eagerly loaded to avoid
        lazy-load access during serialization.
        """
        conditions = [TextChunk.document_id == document_id]
        if paragraph_id is not None:
            conditions.append(TextChunk.paragraph_id == paragraph_id)
        if section_title is not None:
            conditions.append(TextChunk.section_title == section_title)
        if page_number is not None:
            conditions.append(Page.page_number == page_number)

        count_stmt = (
            select(func.count())
            .select_from(TextChunk)
            .join(Page, TextChunk.page_id == Page.id)
            .where(*conditions)
        )
        total = (await self.session.execute(count_stmt)).scalar_one()

        stmt = (
            select(TextChunk)
            .join(Page, TextChunk.page_id == Page.id)
            .join(Paragraph, TextChunk.paragraph_id == Paragraph.id)
            .where(*conditions)
            .order_by(
                Page.page_number.asc(),
                Paragraph.paragraph_index.asc(),
                TextChunk.chunk_index.asc(),
            )
            .offset(offset)
            .limit(limit)
            .options(selectinload(TextChunk.page))
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all()), total
