"""Response schemas for paragraphs."""

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict


class ParagraphResponse(BaseModel):
    """A single narrative paragraph."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    document_id: UUID
    page_id: UUID
    section_title: str | None
    paragraph_index: int
    full_text: str
    token_count: int
    bounding_box_json: dict | None
    font_metadata_json: dict | None
    created_at: datetime
    updated_at: datetime


class ParagraphListResponse(BaseModel):
    """A list of paragraphs for a document."""

    document_id: UUID
    total_paragraphs: int
    items: list[ParagraphResponse]
