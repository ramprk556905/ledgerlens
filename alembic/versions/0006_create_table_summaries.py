"""create table_summaries table and add summary columns to documents

Revision ID: 0006
Revises: 0005
Create Date: 2026-07-25

Creates the ``table_summaries`` table (one searchable textual summary per
extracted table) and adds table-summarization-lifecycle columns to the
``documents`` table. The vector ``embedding`` column described in the data
model is intentionally deferred to Phase 7, where embeddings are generated for
both text chunks and table summaries. JSON columns use JSONB on PostgreSQL and
portable JSON elsewhere. Enum-like columns use portable CHECK constraints so
the schema works on both PostgreSQL and SQLite.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "0006"
down_revision: str | None = "0005"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_TABLE_SUMMARY_STATUS = ("pending", "processing", "completed", "failed")

# JSONB on PostgreSQL, portable JSON elsewhere.
_json_variant = sa.JSON().with_variant(postgresql.JSONB(), "postgresql")


def upgrade() -> None:
    """Create table_summaries table and add summary columns to documents."""
    table_summary_status = sa.Enum(
        *_TABLE_SUMMARY_STATUS,
        name="table_summary_status",
        native_enum=False,
        length=20,
        create_constraint=True,
    )

    op.add_column(
        "documents",
        sa.Column(
            "table_summary_status",
            table_summary_status,
            nullable=False,
            server_default="pending",
        ),
    )
    op.add_column("documents", sa.Column("table_summary_error", sa.Text(), nullable=True))
    op.add_column(
        "documents",
        sa.Column("table_summary_count", sa.Integer(), nullable=False, server_default="0"),
    )
    op.add_column(
        "documents",
        sa.Column("table_summaries_generated_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index(
        "ix_documents_table_summary_status",
        "documents",
        ["table_summary_status"],
    )

    op.create_table(
        "table_summaries",
        sa.Column("id", sa.Uuid(), primary_key=True, nullable=False),
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("table_id", sa.Uuid(), nullable=False),
        sa.Column("summary_text", sa.Text(), nullable=False),
        sa.Column("search_text", sa.Text(), nullable=False),
        sa.Column("source_model", sa.String(length=64), nullable=True),
        sa.Column("is_validated", sa.Boolean(), nullable=False),
        sa.Column("validation_warnings_json", _json_variant, nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.ForeignKeyConstraint(["document_id"], ["documents.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["table_id"], ["tables.id"], ondelete="CASCADE"),
        sa.UniqueConstraint("table_id", name="uq_table_summaries_table_id"),
    )
    op.create_index("ix_table_summaries_document_id", "table_summaries", ["document_id"])
    op.create_index("ix_table_summaries_table_id", "table_summaries", ["table_id"])


def downgrade() -> None:
    """Drop table_summaries table and remove summary columns from documents."""
    op.drop_index("ix_table_summaries_table_id", table_name="table_summaries")
    op.drop_index("ix_table_summaries_document_id", table_name="table_summaries")
    op.drop_table("table_summaries")

    op.drop_index("ix_documents_table_summary_status", table_name="documents")
    op.drop_column("documents", "table_summaries_generated_at")
    op.drop_column("documents", "table_summary_count")
    op.drop_column("documents", "table_summary_error")
    op.drop_column("documents", "table_summary_status")
