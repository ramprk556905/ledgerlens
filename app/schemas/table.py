"""Pydantic schemas for table endpoints."""

from datetime import datetime
from math import ceil
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from app.models.document import TableExtractionStatus


class BoundingBox(BaseModel):
    """A PDF-space bounding box."""

    x0: float
    y0: float
    x1: float
    y1: float


class TableResponse(BaseModel):
    """Full structured table data with Markdown for display."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    document_id: UUID
    page_id: UUID
    page_number: int
    section_title: str | None
    table_index: int
    table_title: str | None
    headers: list[str]
    header_rows: list[list[str]]
    rows: list[list[str]]
    markdown_content: str
    bounding_box: BoundingBox
    extraction_method: str
    extraction_confidence: float
    warnings: list[str]
    row_count: int
    column_count: int
    units: str | None
    currency: str | None
    is_continuation: bool
    continuation_of_table_id: UUID | None
    created_at: datetime


class PaginatedTables(BaseModel):
    """A page of tables with pagination metadata."""

    items: list[TableResponse]
    page: int
    page_size: int
    total: int
    pages: int

    @classmethod
    def create(
        cls,
        items: list[TableResponse],
        page: int,
        page_size: int,
        total: int,
    ) -> "PaginatedTables":
        """Build a paginated response, computing the total page count."""
        pages = ceil(total / page_size) if total and page_size else 0
        return cls(items=items, page=page, page_size=page_size, total=total, pages=pages)


class TableExtractionResponse(BaseModel):
    """Result of a table-extraction request."""

    document_id: UUID
    table_extraction_status: TableExtractionStatus
    table_count: int
    pages_scanned: int
    methods_used: list[str]
    message: str
