"""Repository encapsulating all database access for documents."""

from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.document import Document, ProcessingStatus


class DocumentRepository:
    """Persistence operations for :class:`Document` entities."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def get_by_id(self, document_id: UUID) -> Document | None:
        """Return a document by its UUID, or ``None`` if not found."""
        return await self.session.get(Document, document_id)

    async def get_by_hash(self, file_hash: str) -> Document | None:
        """Return a document matching the given SHA-256 hash, if any."""
        stmt = select(Document).where(Document.file_hash == file_hash)
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    def add(self, document: Document) -> None:
        """Stage a new document for insertion (commit handled by the service)."""
        self.session.add(document)

    async def delete(self, document: Document) -> None:
        """Stage a document for deletion (commit handled by the service).

        Child rows (pages, paragraphs, chunks, tables, table summaries) are
        removed by the database's ``ON DELETE CASCADE`` foreign keys.
        """
        await self.session.delete(document)

    async def list_documents(
        self,
        *,
        page: int,
        page_size: int,
        status: ProcessingStatus | None = None,
        filename: str | None = None,
    ) -> tuple[list[Document], int]:
        """Return a page of documents (newest first) and the total count.

        Args:
            page: 1-based page number.
            page_size: Number of items per page.
            status: Optional processing-status filter.
            filename: Optional case-insensitive substring filter on the
                original filename.

        Returns:
            A tuple of ``(documents, total_count)``.
        """
        filters = []
        if status is not None:
            filters.append(Document.processing_status == status)
        if filename:
            filters.append(Document.original_filename.ilike(f"%{filename}%"))

        count_stmt = select(func.count()).select_from(Document)
        list_stmt = select(Document)
        for condition in filters:
            count_stmt = count_stmt.where(condition)
            list_stmt = list_stmt.where(condition)

        list_stmt = (
            list_stmt.order_by(Document.created_at.desc())
            .offset((page - 1) * page_size)
            .limit(page_size)
        )

        total = (await self.session.execute(count_stmt)).scalar_one()
        items = list((await self.session.execute(list_stmt)).scalars().all())
        return items, total
