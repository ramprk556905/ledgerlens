"""create pages and paragraphs tables

Revision ID: 0003
Revises: 0002
Create Date: 2026-07-22

Creates the ``pages`` and ``paragraphs`` tables with UUID primary keys,
cascading foreign keys to ``documents`` (and ``pages`` for paragraphs),
uniqueness constraints, indexes, and JSON columns (JSONB on PostgreSQL).
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "0003"
down_revision: str | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_json_variant = sa.JSON().with_variant(postgresql.JSONB(), "postgresql")


def upgrade() -> None:
    """Create the pages and paragraphs tables with indexes and constraints."""
    op.create_table(
        "pages",
        sa.Column("id", sa.Uuid(), primary_key=True, nullable=False),
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("page_number", sa.Integer(), nullable=False),
        sa.Column("width", sa.Float(), nullable=True),
        sa.Column("height", sa.Float(), nullable=True),
        sa.Column("raw_text", sa.Text(), nullable=True),
        sa.Column("cleaned_text", sa.Text(), nullable=True),
        sa.Column("text_blocks_json", _json_variant, nullable=False),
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
        sa.ForeignKeyConstraint(
            ["document_id"], ["documents.id"], ondelete="CASCADE"
        ),
        sa.UniqueConstraint(
            "document_id", "page_number", name="uq_pages_document_page"
        ),
    )
    op.create_index("ix_pages_document_id", "pages", ["document_id"])

    op.create_table(
        "paragraphs",
        sa.Column("id", sa.Uuid(), primary_key=True, nullable=False),
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("page_id", sa.Uuid(), nullable=False),
        sa.Column("section_title", sa.String(length=512), nullable=True),
        sa.Column("paragraph_index", sa.Integer(), nullable=False),
        sa.Column("full_text", sa.Text(), nullable=False),
        sa.Column("token_count", sa.Integer(), nullable=False),
        sa.Column("bounding_box_json", _json_variant, nullable=True),
        sa.Column("font_metadata_json", _json_variant, nullable=True),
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
        sa.ForeignKeyConstraint(
            ["document_id"], ["documents.id"], ondelete="CASCADE"
        ),
        sa.ForeignKeyConstraint(["page_id"], ["pages.id"], ondelete="CASCADE"),
        sa.UniqueConstraint(
            "page_id", "paragraph_index", name="uq_paragraphs_page_index"
        ),
    )
    op.create_index("ix_paragraphs_document_id", "paragraphs", ["document_id"])
    op.create_index("ix_paragraphs_page_id", "paragraphs", ["page_id"])
    op.create_index("ix_paragraphs_section_title", "paragraphs", ["section_title"])


def downgrade() -> None:
    """Drop the paragraphs and pages tables and their indexes."""
    op.drop_index("ix_paragraphs_section_title", table_name="paragraphs")
    op.drop_index("ix_paragraphs_page_id", table_name="paragraphs")
    op.drop_index("ix_paragraphs_document_id", table_name="paragraphs")
    op.drop_table("paragraphs")
    op.drop_index("ix_pages_document_id", table_name="pages")
    op.drop_table("pages")
