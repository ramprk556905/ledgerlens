"""Pydantic schemas for text-chunk endpoints."""

from datetime import datetime
from math import ceil
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from app.models.document import ChunkingStatus


class ChunkResponse(BaseModel):
    """A single text chunk with a reference back to its source paragraph."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    document_id: UUID
    page_id: UUID
    page_number: int
    paragraph_id: UUID
    section_title: str | None
    chunk_index: int
    chunk_text: str
    search_text: str
    start_char: int
    end_char: int
    token_count: int
    created_at: datetime


class PaginatedChunks(BaseModel):
    """A page of chunks with pagination metadata."""

    items: list[ChunkResponse]
    page: int
    page_size: int
    total: int
    pages: int

    @classmethod
    def create(
        cls,
        items: list[ChunkResponse],
        page: int,
        page_size: int,
        total: int,
    ) -> "PaginatedChunks":
        """Build a paginated response, computing the total page count."""
        pages = ceil(total / page_size) if total and page_size else 0
        return cls(items=items, page=page, page_size=page_size, total=total, pages=pages)


class ChunkGenerationResponse(BaseModel):
    """Result of a chunk-generation request."""

    document_id: UUID
    paragraph_count: int
    chunk_count: int
    chunking_status: ChunkingStatus
    target_tokens: int
    overlap_tokens: int
    message: str
