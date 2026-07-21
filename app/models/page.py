"""Page ORM model: per-page extracted text and block metadata."""

from datetime import UTC, datetime
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

from sqlalchemy import (
    JSON,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.base import Base

if TYPE_CHECKING:
    from app.models.document import Document
    from app.models.paragraph import Paragraph
    from app.models.table import Table
    from app.models.text_chunk import TextChunk

# JSONB on PostgreSQL, portable JSON elsewhere (e.g. SQLite in tests).
_json_variant = JSON().with_variant(JSONB(), "postgresql")


def _utcnow() -> datetime:
    """Return the current timezone-aware UTC timestamp."""
    return datetime.now(UTC)


class Page(Base):
    """A single page of a document with raw and cleaned text."""

    __tablename__ = "pages"
    __table_args__ = (
        UniqueConstraint("document_id", "page_number", name="uq_pages_document_page"),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    document_id: Mapped[UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True
    )
    page_number: Mapped[int] = mapped_column(Integer, nullable=False)
    width: Mapped[float | None] = mapped_column(Float, nullable=True)
    height: Mapped[float | None] = mapped_column(Float, nullable=True)
    raw_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    cleaned_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    text_blocks_json: Mapped[list] = mapped_column(_json_variant, nullable=False, default=list)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, onupdate=_utcnow
    )

    document: Mapped["Document"] = relationship("Document", back_populates="pages")
    paragraphs: Mapped[list["Paragraph"]] = relationship(
        "Paragraph",
        back_populates="page",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    text_chunks: Mapped[list["TextChunk"]] = relationship(
        "TextChunk",
        back_populates="page",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    tables: Mapped[list["Table"]] = relationship(
        "Table",
        back_populates="page",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return f"<Page id={self.id} document_id={self.document_id} number={self.page_number}>"
