"""Paragraph ORM model: narrative paragraphs with section and layout metadata."""

from datetime import UTC, datetime
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

from sqlalchemy import (
    JSON,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.base import Base

if TYPE_CHECKING:
    from app.models.document import Document
    from app.models.page import Page
    from app.models.text_chunk import TextChunk

_json_variant = JSON().with_variant(JSONB(), "postgresql")


def _utcnow() -> datetime:
    """Return the current timezone-aware UTC timestamp."""
    return datetime.now(UTC)


class Paragraph(Base):
    """A narrative paragraph extracted from a page."""

    __tablename__ = "paragraphs"
    __table_args__ = (
        UniqueConstraint("page_id", "paragraph_index", name="uq_paragraphs_page_index"),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    document_id: Mapped[UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True
    )
    page_id: Mapped[UUID] = mapped_column(
        ForeignKey("pages.id", ondelete="CASCADE"), nullable=False, index=True
    )
    section_title: Mapped[str | None] = mapped_column(String(512), nullable=True, index=True)
    paragraph_index: Mapped[int] = mapped_column(Integer, nullable=False)
    full_text: Mapped[str] = mapped_column(Text, nullable=False)
    token_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    bounding_box_json: Mapped[dict | None] = mapped_column(_json_variant, nullable=True)
    font_metadata_json: Mapped[dict | None] = mapped_column(_json_variant, nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, onupdate=_utcnow
    )

    page: Mapped["Page"] = relationship("Page", back_populates="paragraphs")
    document: Mapped["Document"] = relationship("Document", back_populates="paragraphs")
    text_chunks: Mapped[list["TextChunk"]] = relationship(
        "TextChunk",
        back_populates="paragraph",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return f"<Paragraph id={self.id} page_id={self.page_id} index={self.paragraph_index}>"
