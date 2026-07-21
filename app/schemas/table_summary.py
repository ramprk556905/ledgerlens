"""Pydantic schemas for table-summary endpoints."""

from datetime import datetime
from math import ceil
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from app.models.document import TableSummaryStatus


class TableSummaryResponse(BaseModel):
    """A stored, searchable summary of a single extracted table."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    document_id: UUID
    table_id: UUID
    summary_text: str
    search_text: str
    source_model: str | None
    is_validated: bool
    validation_warnings: list[str]
    created_at: datetime


class PaginatedTableSummaries(BaseModel):
    """A page of table summaries with pagination metadata."""

    items: list[TableSummaryResponse]
    page: int
    page_size: int
    total: int
    pages: int

    @classmethod
    def create(
        cls,
        items: list[TableSummaryResponse],
        page: int,
        page_size: int,
        total: int,
    ) -> "PaginatedTableSummaries":
        """Build a paginated response, computing the total page count."""
        pages = ceil(total / page_size) if total and page_size else 0
        return cls(items=items, page=page, page_size=page_size, total=total, pages=pages)


class TableSummaryGenerationResponse(BaseModel):
    """Result of a table-summary generation request."""

    document_id: UUID
    table_summary_status: TableSummaryStatus
    table_count: int
    summary_count: int
    validated_count: int
    fallback_count: int
    source_model: str | None
    message: str
