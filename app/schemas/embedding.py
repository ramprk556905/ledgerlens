"""Pydantic schemas for embedding-generation endpoints."""

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from app.models.document import EmbeddingStatus


class EmbeddingGenerationResponse(BaseModel):
    """Result of an embedding-generation request."""

    document_id: UUID
    embedding_status: EmbeddingStatus
    chunk_count: int
    summary_count: int
    embedding_count: int
    model: str | None
    dimension: int | None
    message: str


class EmbeddingStatusResponse(BaseModel):
    """Current embedding state of a document."""

    model_config = ConfigDict(from_attributes=True)

    document_id: UUID
    embedding_status: EmbeddingStatus
    embedding_count: int
    embedding_model: str | None
    embedding_dimension: int | None
    embedding_error: str | None
    embeddings_generated_at: datetime | None
