"""Pydantic schemas for document endpoints."""

from datetime import datetime
from math import ceil
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from app.models.document import ProcessingStatus


class DocumentUploadResponse(BaseModel):
    """Response returned immediately after a successful upload."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    original_filename: str
    processing_status: ProcessingStatus
    file_size: int
    created_at: datetime


class DocumentResponse(BaseModel):
    """Full document details."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    original_filename: str
    stored_filename: str
    file_hash: str
    mime_type: str
    file_size: int
    total_pages: int | None
    document_type: str | None
    company_name: str | None
    reporting_period: str | None
    fiscal_year: str | None
    processing_status: ProcessingStatus
    processing_error: str | None
    created_at: datetime
    updated_at: datetime


class PaginatedDocuments(BaseModel):
    """A page of documents with pagination metadata."""

    items: list[DocumentResponse]
    page: int
    page_size: int
    total: int
    pages: int

    @classmethod
    def create(
        cls,
        items: list[DocumentResponse],
        page: int,
        page_size: int,
        total: int,
    ) -> "PaginatedDocuments":
        """Build a paginated response, computing the total page count."""
        pages = ceil(total / page_size) if total and page_size else 0
        return cls(items=items, page=page, page_size=page_size, total=total, pages=pages)
