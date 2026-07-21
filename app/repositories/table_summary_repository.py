"""Repository encapsulating all database access for table summaries."""

from uuid import UUID

from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.table_summary import TableSummary


class TableSummaryRepository:
    """Persistence operations for :class:`TableSummary` entities."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create_many(self, summaries: list[TableSummary]) -> list[TableSummary]:
        """Stage a batch of summaries for insertion (service commits)."""
        if not summaries:
            return []
        self.session.add_all(summaries)
        return summaries

    async def delete_by_document_id(self, document_id: UUID) -> None:
        """Delete all summaries for a document (used when regenerating)."""
        await self.session.execute(
            delete(TableSummary).where(TableSummary.document_id == document_id)
        )

    async def count_by_document_id(self, document_id: UUID) -> int:
        """Return the number of summaries stored for a document."""
        stmt = (
            select(func.count())
            .select_from(TableSummary)
            .where(TableSummary.document_id == document_id)
        )
        return (await self.session.execute(stmt)).scalar_one()

    async def get_by_table_id(self, table_id: UUID) -> TableSummary | None:
        """Return the summary for a specific table, or ``None``."""
        stmt = select(TableSummary).where(TableSummary.table_id == table_id)
        return (await self.session.execute(stmt)).scalar_one_or_none()

    async def list_all_by_document_id(self, document_id: UUID) -> list[TableSummary]:
        """Return every summary for a document ordered by creation time.

        Used by the embedding pipeline to embed all of a document's summaries.
        """
        stmt = (
            select(TableSummary)
            .where(TableSummary.document_id == document_id)
            .order_by(TableSummary.created_at.asc())
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def list_by_document_id(
        self,
        document_id: UUID,
        *,
        offset: int,
        limit: int,
    ) -> tuple[list[TableSummary], int]:
        """Return a page of summaries for a document plus the total count."""
        conditions = [TableSummary.document_id == document_id]

        count_stmt = select(func.count()).select_from(TableSummary).where(*conditions)
        total = (await self.session.execute(count_stmt)).scalar_one()

        stmt = (
            select(TableSummary)
            .where(*conditions)
            .order_by(TableSummary.created_at.asc())
            .offset(offset)
            .limit(limit)
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all()), total
