"""Response schemas for pages."""

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict


class PageResponse(BaseModel):
    """A single extracted page (no file-system details exposed)."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    document_id: UUID
    page_number: int
    width: float | None
    height: float | None
    raw_text: str | None
    cleaned_text: str | None
    text_blocks_json: list
    created_at: datetime
    updated_at: datetime


class PageListResponse(BaseModel):
    """A list of pages for a document."""

    document_id: UUID
    total_pages: int
    items: list[PageResponse]
