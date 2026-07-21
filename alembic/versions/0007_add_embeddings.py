"""add embedding columns, vector indexes, and document embedding lifecycle

Revision ID: 0007
Revises: 0006
Create Date: 2026-07-21

Adds a pgvector ``embedding`` column to ``text_chunks`` and ``table_summaries``
and embedding-lifecycle columns to ``documents``. Creates cosine-distance vector
indexes for approximate nearest-neighbour search. All vector-specific DDL is
PostgreSQL-only and is skipped on other dialects; the pgvector extension itself
is enabled by migration 0001. The vector dimension is read from the
``EMBEDDING_DIMENSION`` environment variable (default 1536) so it stays aligned
with the application's configured dimension; changing the dimension later
requires a new migration.
"""

import os
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0007"
down_revision: str | None = "0006"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_EMBEDDING_STATUS = ("pending", "processing", "completed", "failed")


def _dimension() -> int:
    """Return the configured embedding dimension for the vector columns."""
    return int(os.environ.get("EMBEDDING_DIMENSION", "1536"))


def _index_lists() -> int:
    """Return the ivfflat ``lists`` parameter for vector indexes."""
    return int(os.environ.get("EMBEDDING_INDEX_LISTS", "100"))


def upgrade() -> None:
    """Add embedding columns, indexes, and document lifecycle columns."""
    bind = op.get_bind()
    is_postgres = bind.dialect.name == "postgresql"
    dim = _dimension()

    embedding_status = sa.Enum(
        *_EMBEDDING_STATUS,
        name="embedding_status",
        native_enum=False,
        length=20,
        create_constraint=True,
    )

    op.add_column(
        "documents",
        sa.Column(
            "embedding_status",
            embedding_status,
            nullable=False,
            server_default="pending",
        ),
    )
    op.add_column("documents", sa.Column("embedding_error", sa.Text(), nullable=True))
    op.add_column(
        "documents",
        sa.Column("embedding_count", sa.Integer(), nullable=False, server_default="0"),
    )
    op.add_column("documents", sa.Column("embedding_model", sa.String(length=128), nullable=True))
    op.add_column("documents", sa.Column("embedding_dimension", sa.Integer(), nullable=True))
    op.add_column(
        "documents",
        sa.Column("embeddings_generated_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index("ix_documents_embedding_status", "documents", ["embedding_status"])

    if is_postgres:
        op.execute(f"ALTER TABLE text_chunks ADD COLUMN embedding vector({dim})")
        op.execute(f"ALTER TABLE table_summaries ADD COLUMN embedding vector({dim})")
        lists = _index_lists()
        op.execute(
            "CREATE INDEX ix_text_chunks_embedding ON text_chunks "
            f"USING ivfflat (embedding vector_cosine_ops) WITH (lists = {lists})"
        )
        op.execute(
            "CREATE INDEX ix_table_summaries_embedding ON table_summaries "
            f"USING ivfflat (embedding vector_cosine_ops) WITH (lists = {lists})"
        )
    else:
        # Portable JSON column for non-PostgreSQL dialects (e.g. SQLite tests).
        op.add_column("text_chunks", sa.Column("embedding", sa.JSON(), nullable=True))
        op.add_column("table_summaries", sa.Column("embedding", sa.JSON(), nullable=True))


def downgrade() -> None:
    """Remove embedding columns, indexes, and document lifecycle columns."""
    bind = op.get_bind()
    is_postgres = bind.dialect.name == "postgresql"

    if is_postgres:
        op.execute("DROP INDEX IF EXISTS ix_table_summaries_embedding")
        op.execute("DROP INDEX IF EXISTS ix_text_chunks_embedding")
    op.drop_column("table_summaries", "embedding")
    op.drop_column("text_chunks", "embedding")

    op.drop_index("ix_documents_embedding_status", table_name="documents")
    op.drop_column("documents", "embeddings_generated_at")
    op.drop_column("documents", "embedding_dimension")
    op.drop_column("documents", "embedding_model")
    op.drop_column("documents", "embedding_count")
    op.drop_column("documents", "embedding_error")
    op.drop_column("documents", "embedding_status")
