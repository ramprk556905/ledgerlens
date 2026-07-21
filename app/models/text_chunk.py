"""TextChunk ORM model: small searchable chunks derived from paragraphs."""

from datetime import UTC, datetime
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.config import get_settings
from app.database.base import Base
from app.database.vector_type import embedding_column_type

if TYPE_CHECKING:
    from app.models.document import Document
    from app.models.page import Page
    from app.models.paragraph import Paragraph


def _utcnow() -> datetime:
    """Return the current timezone-aware UTC timestamp."""
    return datetime.now(UTC)


class TextChunk(Base):
    """A small, searchable chunk that always references its source paragraph."""

    __tablename__ = "text_chunks"
    __table_args__ = (
        UniqueConstraint("paragraph_id", "chunk_index", name="uq_text_chunks_paragraph_index"),
        CheckConstraint("start_char >= 0", name="ck_text_chunks_start_char"),
        CheckConstraint("end_char > start_char", name="ck_text_chunks_end_char"),
        CheckConstraint("token_count > 0", name="ck_text_chunks_token_count"),
        CheckConstraint("length(chunk_text) > 0", name="ck_text_chunks_non_empty"),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    document_id: Mapped[UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True
    )
    page_id: Mapped[UUID] = mapped_column(
        ForeignKey("pages.id", ondelete="CASCADE"), nullable=False, index=True
    )
    paragraph_id: Mapped[UUID] = mapped_column(
        ForeignKey("paragraphs.id", ondelete="CASCADE"), nullable=False, index=True
    )
    section_title: Mapped[str | None] = mapped_column(String(512), nullable=True, index=True)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    chunk_text: Mapped[str] = mapped_column(Text, nullable=False)
    search_text: Mapped[str] = mapped_column(Text, nullable=False)
    start_char: Mapped[int] = mapped_column(Integer, nullable=False)
    end_char: Mapped[int] = mapped_column(Integer, nullable=False)
    token_count: Mapped[int] = mapped_column(Integer, nullable=False)

    embedding: Mapped[list[float] | None] = mapped_column(
        embedding_column_type(get_settings().embedding_dimension), nullable=True
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, onupdate=_utcnow
    )

    document: Mapped["Document"] = relationship("Document", back_populates="text_chunks")
    page: Mapped["Page"] = relationship("Page", back_populates="text_chunks")
    paragraph: Mapped["Paragraph"] = relationship("Paragraph", back_populates="text_chunks")

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return f"<TextChunk id={self.id} paragraph_id={self.paragraph_id} index={self.chunk_index}>"
