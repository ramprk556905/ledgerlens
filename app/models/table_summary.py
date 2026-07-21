"""TableSummary ORM model: searchable textual summaries of extracted tables.

Each summary is stored separately from its source table (one summary per
table) and carries a combined ``search_text`` representation used later by the
search pipeline. The vector ``embedding`` column is intentionally deferred to
Phase 7, where embeddings are generated for both text chunks and table
summaries together.
"""

from datetime import UTC, datetime
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

from sqlalchemy import DateTime, ForeignKey, String, Text, UniqueConstraint
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.types import JSON

from app.config import get_settings
from app.database.base import Base
from app.database.vector_type import embedding_column_type

if TYPE_CHECKING:
    from app.models.document import Document
    from app.models.table import Table

# JSONB on PostgreSQL, portable JSON elsewhere (e.g. SQLite in tests).
_json_variant = JSON().with_variant(JSONB(), "postgresql")


def _utcnow() -> datetime:
    """Return the current timezone-aware UTC timestamp."""
    return datetime.now(UTC)


class TableSummary(Base):
    """A factual, searchable textual summary of a single extracted table."""

    __tablename__ = "table_summaries"
    __table_args__ = (UniqueConstraint("table_id", name="uq_table_summaries_table_id"),)

    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    document_id: Mapped[UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True
    )
    table_id: Mapped[UUID] = mapped_column(
        ForeignKey("tables.id", ondelete="CASCADE"), nullable=False, index=True
    )

    summary_text: Mapped[str] = mapped_column(Text, nullable=False)
    search_text: Mapped[str] = mapped_column(Text, nullable=False)

    embedding: Mapped[list[float] | None] = mapped_column(
        embedding_column_type(get_settings().embedding_dimension), nullable=True
    )

    source_model: Mapped[str | None] = mapped_column(String(64), nullable=True)
    is_validated: Mapped[bool] = mapped_column(nullable=False, default=False)
    validation_warnings_json: Mapped[list] = mapped_column(
        _json_variant, nullable=False, default=list
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow, onupdate=_utcnow
    )

    document: Mapped["Document"] = relationship("Document", back_populates="table_summaries")
    table: Mapped["Table"] = relationship("Table", back_populates="summary")

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return f"<TableSummary id={self.id} table_id={self.table_id} model={self.source_model}>"
