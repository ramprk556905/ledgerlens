"""create documents table

Revision ID: 0002
Revises: 0001
Create Date: 2026-07-21

Creates the ``documents`` table with a UUID primary key, a unique/indexed
file hash, an indexed processing status, and timezone-aware timestamps.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_processing_status = sa.Enum(
    "uploaded",
    "processing",
    "completed",
    "failed",
    name="processing_status",
    native_enum=False,
    length=20,
    create_constraint=True,
)


def upgrade() -> None:
    """Create the documents table and its indexes."""
    op.create_table(
        "documents",
        sa.Column("id", sa.Uuid(), primary_key=True, nullable=False),
        sa.Column("original_filename", sa.String(length=512), nullable=False),
        sa.Column("stored_filename", sa.String(length=255), nullable=False),
        sa.Column("file_path", sa.String(length=1024), nullable=False),
        sa.Column("file_hash", sa.String(length=64), nullable=False),
        sa.Column("mime_type", sa.String(length=128), nullable=False),
        sa.Column("file_size", sa.BigInteger(), nullable=False),
        sa.Column("total_pages", sa.Integer(), nullable=True),
        sa.Column("document_type", sa.String(length=64), nullable=True),
        sa.Column("company_name", sa.String(length=255), nullable=True),
        sa.Column("reporting_period", sa.String(length=64), nullable=True),
        sa.Column("fiscal_year", sa.String(length=16), nullable=True),
        sa.Column(
            "processing_status",
            _processing_status,
            nullable=False,
            server_default="uploaded",
        ),
        sa.Column("processing_error", sa.Text(), nullable=True),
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
    )
    op.create_index("ix_documents_original_filename", "documents", ["original_filename"])
    op.create_index("ix_documents_file_hash", "documents", ["file_hash"], unique=True)
    op.create_index("ix_documents_processing_status", "documents", ["processing_status"])


def downgrade() -> None:
    """Drop the documents table and its indexes."""
    op.drop_index("ix_documents_processing_status", table_name="documents")
    op.drop_index("ix_documents_file_hash", table_name="documents")
    op.drop_index("ix_documents_original_filename", table_name="documents")
    op.drop_table("documents")
