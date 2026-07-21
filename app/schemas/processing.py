"""Response schemas for document processing."""

from uuid import UUID

from pydantic import BaseModel, ConfigDict

from app.models.document import ProcessingStatus


class ProcessingResponse(BaseModel):
    """Result of a document-processing request."""

    model_config = ConfigDict(from_attributes=True)

    document_id: UUID
    processing_status: ProcessingStatus
    total_pages: int | None
    paragraph_count: int
    message: str
