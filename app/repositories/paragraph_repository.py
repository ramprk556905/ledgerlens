"""Repository encapsulating all database access for paragraphs."""

from uuid import UUID

from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.page import Page
from app.models.paragraph import Paragraph


class ParagraphRepository:
    """Persistence operations for :class:`Paragraph` entities."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create_paragraphs(self, paragraphs: list[Paragraph]) -> list[Paragraph]:
        """Stage a batch of paragraphs for insertion (service commits)."""
        if not paragraphs:
            return []
        self.session.add_all(paragraphs)
        return paragraphs

    async def list_by_document(self, document_id: UUID) -> list[Paragraph]:
        """Return all paragraphs for a document in reading order."""
        stmt = (
            select(Paragraph)
            .where(Paragraph.document_id == document_id)
            .order_by(Paragraph.page_id.asc(), Paragraph.paragraph_index.asc())
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def list_by_document_ordered(self, document_id: UUID) -> list[Paragraph]:
        """Return all paragraphs for a document ordered by page then index.

        Ordering is by physical page number (joined from :class:`Page`) so
        chunk generation produces stable, reading-order chunk indexes.
        """
        stmt = (
            select(Paragraph)
            .join(Page, Paragraph.page_id == Page.id)
            .where(Paragraph.document_id == document_id)
            .order_by(Page.page_number.asc(), Paragraph.paragraph_index.asc())
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def count_by_document(self, document_id: UUID) -> int:
        """Return the number of paragraphs stored for a document."""
        stmt = (
            select(func.count()).select_from(Paragraph).where(Paragraph.document_id == document_id)
        )
        return (await self.session.execute(stmt)).scalar_one()

    async def get_by_id(self, paragraph_id: UUID) -> Paragraph | None:
        """Return a paragraph by its id, or ``None`` if not found."""
        return await self.session.get(Paragraph, paragraph_id)

    async def get_many_by_ids(self, paragraph_ids: list[UUID]) -> list[Paragraph]:
        """Return paragraphs matching the given ids (bulk fetch, no N+1)."""
        if not paragraph_ids:
            return []
        stmt = select(Paragraph).where(Paragraph.id.in_(paragraph_ids))
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def delete_by_document_id(self, document_id: UUID) -> None:
        """Delete all paragraphs for a document (used when reprocessing)."""
        await self.session.execute(delete(Paragraph).where(Paragraph.document_id == document_id))
