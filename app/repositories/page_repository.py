"""Repository encapsulating all database access for pages."""

from uuid import UUID

from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.page import Page


class PageRepository:
    """Persistence operations for :class:`Page` entities."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create_pages(self, pages: list[Page]) -> list[Page]:
        """Stage and flush a batch of pages so their IDs are populated.

        The surrounding service controls the transaction; this method only
        flushes to obtain generated primary keys for dependent inserts.
        """
        if not pages:
            return []
        self.session.add_all(pages)
        await self.session.flush()
        return pages

    async def list_by_document(self, document_id: UUID) -> list[Page]:
        """Return all pages for a document ordered by page number."""
        stmt = select(Page).where(Page.document_id == document_id).order_by(Page.page_number.asc())
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_by_page_number(self, document_id: UUID, page_number: int) -> Page | None:
        """Return a specific page of a document, if present."""
        stmt = select(Page).where(Page.document_id == document_id, Page.page_number == page_number)
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def delete_by_document_id(self, document_id: UUID) -> None:
        """Delete all pages for a document (used when reprocessing)."""
        await self.session.execute(delete(Page).where(Page.document_id == document_id))

    async def count_by_document(self, document_id: UUID) -> int:
        """Return the number of pages stored for a document."""
        stmt = select(func.count()).select_from(Page).where(Page.document_id == document_id)
        return (await self.session.execute(stmt)).scalar_one()
