"""Repository encapsulating all database access for tables."""

from uuid import UUID

from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.models.table import Table


class TableRepository:
    """Persistence operations for :class:`Table` entities."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create_many(self, tables: list[Table]) -> list[Table]:
        """Stage a batch of tables for insertion (service commits)."""
        if not tables:
            return []
        self.session.add_all(tables)
        return tables

    async def delete_by_document_id(self, document_id: UUID) -> None:
        """Delete all tables for a document (used when re-extracting)."""
        await self.session.execute(delete(Table).where(Table.document_id == document_id))

    async def count_by_document_id(self, document_id: UUID) -> int:
        """Return the number of tables stored for a document."""
        stmt = select(func.count()).select_from(Table).where(Table.document_id == document_id)
        return (await self.session.execute(stmt)).scalar_one()

    async def find_by_fingerprint(self, document_id: UUID, fingerprint: str) -> Table | None:
        """Return a stored table matching a fingerprint within a document."""
        stmt = select(Table).where(
            Table.document_id == document_id,
            Table.table_fingerprint == fingerprint,
        )
        return (await self.session.execute(stmt)).scalar_one_or_none()

    async def get_by_id(self, table_id: UUID) -> Table | None:
        """Return a table by id with its page eagerly loaded, or ``None``."""
        stmt = select(Table).where(Table.id == table_id).options(selectinload(Table.page))
        return (await self.session.execute(stmt)).scalar_one_or_none()

    async def get_many_by_ids(self, table_ids: list[UUID]) -> list[Table]:
        """Return tables matching the given ids (bulk fetch, no N+1)."""
        if not table_ids:
            return []
        stmt = select(Table).where(Table.id.in_(table_ids))
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def list_all_by_document_id(self, document_id: UUID) -> list[Table]:
        """Return every table for a document ordered by page then table index."""
        stmt = (
            select(Table)
            .where(Table.document_id == document_id)
            .order_by(Table.source_page_number.asc(), Table.table_index.asc())
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def list_by_page(self, document_id: UUID, page_number: int) -> list[Table]:
        """Return all tables on a specific page ordered by table index."""
        stmt = (
            select(Table)
            .where(
                Table.document_id == document_id,
                Table.source_page_number == page_number,
            )
            .order_by(Table.table_index.asc())
            .options(selectinload(Table.page))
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
        section_title: str | None = None,
        extraction_method: str | None = None,
        min_confidence: float | None = None,
    ) -> tuple[list[Table], int]:
        """Return a page of tables for a document plus the total match count.

        Tables are ordered by source page number then table index. The
        associated :class:`Page` is eagerly loaded to avoid lazy access during
        serialization.
        """
        conditions = [Table.document_id == document_id]
        if page_number is not None:
            conditions.append(Table.source_page_number == page_number)
        if section_title is not None:
            conditions.append(Table.section_title == section_title)
        if extraction_method is not None:
            conditions.append(Table.extraction_method == extraction_method)
        if min_confidence is not None:
            conditions.append(Table.extraction_confidence >= min_confidence)

        count_stmt = select(func.count()).select_from(Table).where(*conditions)
        total = (await self.session.execute(count_stmt)).scalar_one()

        stmt = (
            select(Table)
            .where(*conditions)
            .order_by(Table.source_page_number.asc(), Table.table_index.asc())
            .offset(offset)
            .limit(limit)
            .options(selectinload(Table.page))
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all()), total
