"""Table ORM model: structured financial tables extracted from documents."""

from datetime import UTC, datetime
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

from sqlalchemy import (
    JSON,
    CheckConstraint,
    DateTime,
    Float,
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
    from app.models.table_summary import TableSummary

# JSONB on PostgreSQL, portable JSON elsewhere (e.g. SQLite in tests).
_json_variant = JSON().with_variant(JSONB(), "postgresql")


def _utcnow() -> datetime:
    """Return the current timezone-aware UTC timestamp."""
    return datetime.now(UTC)


class Table(Base):
    """A structured table preserved with headers, rows, and provenance."""

    __tablename__ = "tables"
    __table_args__ = (
        UniqueConstraint("page_id", "table_index", name="uq_tables_page_index"),
        CheckConstraint(
            "extraction_confidence >= 0 AND extraction_confidence <= 1",
            name="ck_tables_confidence_range",
        ),
        CheckConstraint("row_count > 0", name="ck_tables_row_count"),
        CheckConstraint("column_count > 0", name="ck_tables_column_count"),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    document_id: Mapped[UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True
    )
    page_id: Mapped[UUID] = mapped_column(
        ForeignKey("pages.id", ondelete="CASCADE"), nullable=False, index=True
    )
    source_page_number: Mapped[int] = mapped_column(Integer, nullable=False)
    section_title: Mapped[str | None] = mapped_column(String(512), nullable=True, index=True)
    table_index: Mapped[int] = mapped_column(Integer, nullable=False)
    table_title: Mapped[str | None] = mapped_column(String(512), nullable=True)

    headers_json: Mapped[dict] = mapped_column(_json_variant, nullable=False, default=dict)
    rows_json: Mapped[list] = mapped_column(_json_variant, nullable=False, default=list)
    markdown_content: Mapped[str] = mapped_column(Text, nullable=False)
    raw_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    bounding_box_json: Mapped[dict] = mapped_column(_json_variant, nullable=False, default=dict)

    extraction_method: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    extraction_confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    extraction_warnings_json: Mapped[list] = mapped_column(
        _json_variant, nullable=False, default=list
    )

    row_count: Mapped[int] = mapped_column(Integer, nullable=False)
    column_count: Mapped[int] = mapped_column(Integer, nullable=False)
    units: Mapped[str | None] = mapped_column(String(64), nullable=True)
    currency: Mapped[str | None] = mapped_column(String(8), nullable=True)

    table_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    is_continuation: Mapped[bool] = mapped_column(nullable=False, default=False)
    continuation_of_table_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("tables.id", ondelete="SET NULL"), nullable=True
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, onupdate=_utcnow
    )

    document: Mapped["Document"] = relationship("Document", back_populates="tables")
    page: Mapped["Page"] = relationship("Page", back_populates="tables")
    continuation_of: Mapped["Table | None"] = relationship(
        "Table",
        remote_side=[id],
        back_populates="continuations",
    )
    continuations: Mapped[list["Table"]] = relationship(
        "Table",
        back_populates="continuation_of",
    )
    summary: Mapped["TableSummary | None"] = relationship(
        "TableSummary",
        back_populates="table",
        cascade="all, delete-orphan",
        passive_deletes=True,
        uselist=False,
    )

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return (
            f"<Table id={self.id} page_id={self.page_id} index={self.table_index} "
            f"method={self.extraction_method}>"
        )
