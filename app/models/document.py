"""Document ORM model and processing-status enum."""

from datetime import UTC, datetime
from enum import StrEnum
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

from sqlalchemy import BigInteger, DateTime, Integer, String, Text
from sqlalchemy import Enum as SAEnum
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.base import Base

if TYPE_CHECKING:
    from app.models.page import Page
    from app.models.paragraph import Paragraph
    from app.models.table import Table
    from app.models.table_summary import TableSummary
    from app.models.text_chunk import TextChunk


class ProcessingStatus(StrEnum):
    """Lifecycle status of a document's processing pipeline."""

    UPLOADED = "uploaded"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class ChunkingStatus(StrEnum):
    """Lifecycle status of a document's chunk-generation pipeline."""

    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class TableExtractionStatus(StrEnum):
    """Lifecycle status of a document's table-extraction pipeline."""

    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class TableSummaryStatus(StrEnum):
    """Lifecycle status of a document's table-summarization pipeline."""

    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class EmbeddingStatus(StrEnum):
    """Lifecycle status of a document's embedding-generation pipeline."""

    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


# Portable, CHECK-constrained enum (works on both PostgreSQL and SQLite).
_processing_status_type = SAEnum(
    ProcessingStatus,
    name="processing_status",
    native_enum=False,
    length=20,
    create_constraint=True,
    values_callable=lambda enum_cls: [member.value for member in enum_cls],
)

_chunking_status_type = SAEnum(
    ChunkingStatus,
    name="chunking_status",
    native_enum=False,
    length=20,
    create_constraint=True,
    values_callable=lambda enum_cls: [member.value for member in enum_cls],
)

_table_extraction_status_type = SAEnum(
    TableExtractionStatus,
    name="table_extraction_status",
    native_enum=False,
    length=20,
    create_constraint=True,
    values_callable=lambda enum_cls: [member.value for member in enum_cls],
)

_table_summary_status_type = SAEnum(
    TableSummaryStatus,
    name="table_summary_status",
    native_enum=False,
    length=20,
    create_constraint=True,
    values_callable=lambda enum_cls: [member.value for member in enum_cls],
)

_embedding_status_type = SAEnum(
    EmbeddingStatus,
    name="embedding_status",
    native_enum=False,
    length=20,
    create_constraint=True,
    values_callable=lambda enum_cls: [member.value for member in enum_cls],
)


def _utcnow() -> datetime:
    """Return the current timezone-aware UTC timestamp."""
    return datetime.now(UTC)


def reset_embedding_state(document: "Document") -> None:
    """Mark a document's embeddings stale after its source content changed.

    Called when chunks or table summaries are regenerated so previously
    generated embeddings are not treated as current. Resets the lifecycle
    status to ``PENDING`` and clears the recorded embedding metadata.
    """
    document.embedding_status = EmbeddingStatus.PENDING
    document.embedding_error = None
    document.embedding_count = 0
    document.embedding_model = None
    document.embedding_dimension = None
    document.embeddings_generated_at = None


class Document(Base):
    """A financial PDF document and its extracted metadata."""

    __tablename__ = "documents"

    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)

    original_filename: Mapped[str] = mapped_column(String(512), nullable=False, index=True)
    stored_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    file_path: Mapped[str] = mapped_column(String(1024), nullable=False)
    file_hash: Mapped[str] = mapped_column(String(64), nullable=False, unique=True, index=True)
    mime_type: Mapped[str] = mapped_column(String(128), nullable=False)
    file_size: Mapped[int] = mapped_column(BigInteger, nullable=False)

    total_pages: Mapped[int | None] = mapped_column(Integer, nullable=True)
    document_type: Mapped[str | None] = mapped_column(String(64), nullable=True)
    company_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    reporting_period: Mapped[str | None] = mapped_column(String(64), nullable=True)
    fiscal_year: Mapped[str | None] = mapped_column(String(16), nullable=True)

    processing_status: Mapped[ProcessingStatus] = mapped_column(
        _processing_status_type,
        nullable=False,
        default=ProcessingStatus.UPLOADED,
        index=True,
    )
    processing_error: Mapped[str | None] = mapped_column(Text, nullable=True)

    chunking_status: Mapped[ChunkingStatus] = mapped_column(
        _chunking_status_type,
        nullable=False,
        default=ChunkingStatus.PENDING,
        index=True,
    )
    chunking_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    chunk_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    chunked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    table_extraction_status: Mapped[TableExtractionStatus] = mapped_column(
        _table_extraction_status_type,
        nullable=False,
        default=TableExtractionStatus.PENDING,
        index=True,
    )
    table_extraction_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    table_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    tables_extracted_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    table_summary_status: Mapped[TableSummaryStatus] = mapped_column(
        _table_summary_status_type,
        nullable=False,
        default=TableSummaryStatus.PENDING,
        index=True,
    )
    table_summary_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    table_summary_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    table_summaries_generated_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    embedding_status: Mapped[EmbeddingStatus] = mapped_column(
        _embedding_status_type,
        nullable=False,
        default=EmbeddingStatus.PENDING,
        index=True,
    )
    embedding_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    embedding_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    embedding_model: Mapped[str | None] = mapped_column(String(128), nullable=True)
    embedding_dimension: Mapped[int | None] = mapped_column(Integer, nullable=True)
    embeddings_generated_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, onupdate=_utcnow
    )

    pages: Mapped[list["Page"]] = relationship(
        "Page",
        back_populates="document",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    paragraphs: Mapped[list["Paragraph"]] = relationship(
        "Paragraph",
        back_populates="document",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    text_chunks: Mapped[list["TextChunk"]] = relationship(
        "TextChunk",
        back_populates="document",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    tables: Mapped[list["Table"]] = relationship(
        "Table",
        back_populates="document",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    table_summaries: Mapped[list["TableSummary"]] = relationship(
        "TableSummary",
        back_populates="document",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return f"<Document id={self.id} filename={self.original_filename!r}>"
