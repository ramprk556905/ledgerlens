"""create text_chunks table and add chunking columns to documents

Revision ID: 0004
Revises: 0003
Create Date: 2026-07-23

Creates the ``text_chunks`` table (small searchable chunks that reference their
source paragraph, page, and document) and adds chunk-lifecycle columns to the
``documents`` table. Enum-like columns use portable CHECK constraints so the
schema works on both PostgreSQL and SQLite.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0004"
down_revision: str | None = "0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_CHUNKING_STATUS = ("pending", "processing", "completed", "failed")


def upgrade() -> None:
    """Create text_chunks and add chunking columns to documents."""
    chunking_status = sa.Enum(
        *_CHUNKING_STATUS,
        name="chunking_status",
        native_enum=False,
        length=20,
        create_constraint=True,
    )

    op.add_column(
        "documents",
        sa.Column(
            "chunking_status",
            chunking_status,
            nullable=False,
            server_default="pending",
        ),
    )
    op.add_column("documents", sa.Column("chunking_error", sa.Text(), nullable=True))
    op.add_column(
        "documents",
        sa.Column("chunk_count", sa.Integer(), nullable=False, server_default="0"),
    )
    op.add_column(
        "documents",
        sa.Column("chunked_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index(
        "ix_documents_chunking_status", "documents", ["chunking_status"]
    )

    op.create_table(
        "text_chunks",
        sa.Column("id", sa.Uuid(), primary_key=True, nullable=False),
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("page_id", sa.Uuid(), nullable=False),
        sa.Column("paragraph_id", sa.Uuid(), nullable=False),
        sa.Column("section_title", sa.String(length=512), nullable=True),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("chunk_text", sa.Text(), nullable=False),
        sa.Column("search_text", sa.Text(), nullable=False),
        sa.Column("start_char", sa.Integer(), nullable=False),
        sa.Column("end_char", sa.Integer(), nullable=False),
        sa.Column("token_count", sa.Integer(), nullable=False),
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
        sa.ForeignKeyConstraint(["paragraph_id"], ["paragraphs.id"], ondelete="CASCADE"),
        sa.UniqueConstraint(
            "paragraph_id", "chunk_index", name="uq_text_chunks_paragraph_index"
        ),
        sa.CheckConstraint("start_char >= 0", name="ck_text_chunks_start_char"),
        sa.CheckConstraint("end_char > start_char", name="ck_text_chunks_end_char"),
        sa.CheckConstraint("token_count > 0", name="ck_text_chunks_token_count"),
        sa.CheckConstraint("length(chunk_text) > 0", name="ck_text_chunks_non_empty"),
    )
    op.create_index("ix_text_chunks_document_id", "text_chunks", ["document_id"])
    op.create_index("ix_text_chunks_page_id", "text_chunks", ["page_id"])
    op.create_index("ix_text_chunks_paragraph_id", "text_chunks", ["paragraph_id"])
    op.create_index("ix_text_chunks_section_title", "text_chunks", ["section_title"])


def downgrade() -> None:
    """Drop text_chunks and remove chunking columns from documents."""
    op.drop_index("ix_text_chunks_section_title", table_name="text_chunks")
    op.drop_index("ix_text_chunks_paragraph_id", table_name="text_chunks")
    op.drop_index("ix_text_chunks_page_id", table_name="text_chunks")
    op.drop_index("ix_text_chunks_document_id", table_name="text_chunks")
    op.drop_table("text_chunks")

    op.drop_index("ix_documents_chunking_status", table_name="documents")
    op.drop_column("documents", "chunked_at")
    op.drop_column("documents", "chunk_count")
    op.drop_column("documents", "chunking_error")
    op.drop_column("documents", "chunking_status")
