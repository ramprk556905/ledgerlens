"""add keyword full-text search vectors and GIN indexes

Revision ID: 0008
Revises: 0007
Create Date: 2026-08-04

Adds PostgreSQL full-text search support for keyword search. Persisted,
generated ``tsvector`` columns are added to ``text_chunks`` and
``table_summaries`` and indexed with GIN for fast ``@@`` matching. The columns
are ``GENERATED ALWAYS ... STORED``, so PostgreSQL recomputes them automatically
whenever the underlying text changes (including when chunks or summaries are
regenerated), which keeps the search vectors from ever going stale without any
triggers or application writes.

For text chunks the section title is weighted ``A`` and the searchable text
``B``; for table summaries the structured searchable text (which already
contains the title, section, headers, row labels, and values) is weighted ``A``
and the narrative summary ``B``.

All full-text DDL is PostgreSQL-only and is skipped on other dialects (such as
the SQLite database used by the test suite, whose keyword-search path scores
lexically in Python and never references these columns). The text-search
configuration is read from the ``KEYWORD_SEARCH_LANGUAGE`` environment variable
(default ``english``) and validated to contain only lowercase letters and
underscores before being embedded in the generated-column expression.
"""

import os
import re
from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0008"
down_revision: str | None = "0007"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _language() -> str:
    """Return a validated text-search configuration name."""
    language = os.environ.get("KEYWORD_SEARCH_LANGUAGE", "english")
    if not re.fullmatch(r"[a-z_]+", language):
        return "english"
    return language


def upgrade() -> None:
    """Add generated tsvector columns and GIN indexes (PostgreSQL only)."""
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        return

    language = _language()

    op.execute(
        f"""
        ALTER TABLE text_chunks ADD COLUMN search_vector tsvector
        GENERATED ALWAYS AS (
            setweight(to_tsvector('{language}', coalesce(section_title, '')), 'A') ||
            setweight(to_tsvector('{language}', coalesce(search_text, '')), 'B')
        ) STORED
        """
    )
    op.execute(
        f"""
        ALTER TABLE table_summaries ADD COLUMN search_vector tsvector
        GENERATED ALWAYS AS (
            setweight(to_tsvector('{language}', coalesce(search_text, '')), 'A') ||
            setweight(to_tsvector('{language}', coalesce(summary_text, '')), 'B')
        ) STORED
        """
    )
    op.execute(
        "CREATE INDEX ix_text_chunks_search_vector ON text_chunks "
        "USING gin (search_vector)"
    )
    op.execute(
        "CREATE INDEX ix_table_summaries_search_vector ON table_summaries "
        "USING gin (search_vector)"
    )


def downgrade() -> None:
    """Remove keyword full-text columns and indexes (PostgreSQL only)."""
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        return

    op.execute("DROP INDEX IF EXISTS ix_table_summaries_search_vector")
    op.execute("DROP INDEX IF EXISTS ix_text_chunks_search_vector")
    op.drop_column("table_summaries", "search_vector")
    op.drop_column("text_chunks", "search_vector")
