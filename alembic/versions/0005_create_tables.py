"""create tables table and add table-extraction columns to documents

Revision ID: 0005
Revises: 0004
Create Date: 2026-07-24

Creates the ``tables`` table (structured financial tables that reference their
source page and document) and adds table-extraction-lifecycle columns to the
``documents`` table. JSON columns use JSONB on PostgreSQL and portable JSON
elsewhere. Enum-like columns use portable CHECK constraints so the schema works
on both PostgreSQL and SQLite.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "0005"
down_revision: str | None = "0004"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_TABLE_EXTRACTION_STATUS = ("pending", "processing", "completed", "failed")

# JSONB on PostgreSQL, portable JSON elsewhere.
_json_variant = sa.JSON().with_variant(postgresql.JSONB(), "postgresql")


def upgrade() -> None:
    """Create tables table and add table-extraction columns to documents."""
    table_extraction_status = sa.Enum(
        *_TABLE_EXTRACTION_STATUS,
        name="table_extraction_status",
        native_enum=False,
        length=20,
        create_constraint=True,
    )

    op.add_column(
        "documents",
        sa.Column(
            "table_extraction_status",
            table_extraction_status,
            nullable=False,
            server_default="pending",
        ),
    )
    op.add_column(
        "documents", sa.Column("table_extraction_error", sa.Text(), nullable=True)
    )
    op.add_column(
        "documents",
        sa.Column("table_count", sa.Integer(), nullable=False, server_default="0"),
    )
    op.add_column(
        "documents",
        sa.Column("tables_extracted_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index(
        "ix_documents_table_extraction_status",
        "documents",
        ["table_extraction_status"],
    )

    op.create_table(
        "tables",
        sa.Column("id", sa.Uuid(), primary_key=True, nullable=False),
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("page_id", sa.Uuid(), nullable=False),
        sa.Column("source_page_number", sa.Integer(), nullable=False),
        sa.Column("section_title", sa.String(length=512), nullable=True),
        sa.Column("table_index", sa.Integer(), nullable=False),
        sa.Column("table_title", sa.String(length=512), nullable=True),
        sa.Column("headers_json", _json_variant, nullable=False),
        sa.Column("rows_json", _json_variant, nullable=False),
        sa.Column("markdown_content", sa.Text(), nullable=False),
        sa.Column("raw_text", sa.Text(), nullable=True),
        sa.Column("bounding_box_json", _json_variant, nullable=False),
        sa.Column("extraction_method", sa.String(length=32), nullable=False),
        sa.Column("extraction_confidence", sa.Float(), nullable=False),
        sa.Column("extraction_warnings_json", _json_variant, nullable=False),
        sa.Column("row_count", sa.Integer(), nullable=False),
        sa.Column("column_count", sa.Integer(), nullable=False),
        sa.Column("units", sa.String(length=64), nullable=True),
        sa.Column("currency", sa.String(length=8), nullable=True),
        sa.Column("table_fingerprint", sa.String(length=64), nullable=False),
        sa.Column("is_continuation", sa.Boolean(), nullable=False),
        sa.Column("continuation_of_table_id", sa.Uuid(), nullable=True),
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
        sa.ForeignKeyConstraint(["page_id"], ["pages.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(
            ["continuation_of_table_id"], ["tables.id"], ondelete="SET NULL"
        ),
        sa.UniqueConstraint("page_id", "table_index", name="uq_tables_page_index"),
        sa.CheckConstraint(
            "extraction_confidence >= 0 AND extraction_confidence <= 1",
            name="ck_tables_confidence_range",
        ),
        sa.CheckConstraint("row_count > 0", name="ck_tables_row_count"),
        sa.CheckConstraint("column_count > 0", name="ck_tables_column_count"),
    )
    op.create_index("ix_tables_document_id", "tables", ["document_id"])
    op.create_index("ix_tables_page_id", "tables", ["page_id"])
    op.create_index("ix_tables_section_title", "tables", ["section_title"])
    op.create_index("ix_tables_extraction_method", "tables", ["extraction_method"])
    op.create_index("ix_tables_table_fingerprint", "tables", ["table_fingerprint"])


def downgrade() -> None:
    """Drop tables table and remove table-extraction columns from documents."""
    op.drop_index("ix_tables_table_fingerprint", table_name="tables")
    op.drop_index("ix_tables_extraction_method", table_name="tables")
    op.drop_index("ix_tables_section_title", table_name="tables")
    op.drop_index("ix_tables_page_id", table_name="tables")
    op.drop_index("ix_tables_document_id", table_name="tables")
    op.drop_table("tables")

    op.drop_index("ix_documents_table_extraction_status", table_name="documents")
    op.drop_column("documents", "tables_extracted_at")
    op.drop_column("documents", "table_count")
    op.drop_column("documents", "table_extraction_error")
    op.drop_column("documents", "table_extraction_status")
