"""Repository performing keyword (lexical full-text) search over content.

Searches both text chunks and table summaries. On PostgreSQL it uses native
full-text search: a ``tsquery`` built with ``websearch_to_tsquery`` is matched
against the persisted, generated ``search_vector`` columns (backed by GIN
indexes) and ranked with ``ts_rank_cd``. Structural filters (document, page,
section) are applied in the same statement so ranking only ever considers the
matching, filtered subset, and a ``LIMIT`` bounds the result set.

On other dialects (the SQLite database used by the test suite, which has no
``tsvector`` column) it loads the structurally-filtered candidate rows and
computes a deterministic token-overlap score in Python. That path is a
test-portability approximation only and is **not** equivalent to PostgreSQL
full-text search.

All user input reaches the database exclusively through bound parameters and
SQLAlchemy expression constructs; no query text is ever concatenated into SQL.
"""

from dataclasses import dataclass, field
from uuid import UUID

from sqlalchemy import func, literal_column, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.sql.elements import ColumnElement

from app.models.page import Page
from app.models.table import Table
from app.models.table_summary import TableSummary
from app.models.text_chunk import TextChunk
from app.repositories.search_repository import TABLE_SUMMARY, TEXT_CHUNK
from app.services.keyword_query import (
    ParsedQuery,
    lexical_base_score,
    numeric_cores_in_text,
    tokenize,
    years_in_text,
)


@dataclass(frozen=True)
class KeywordHit:
    """A single keyword-search candidate with its lexical base score."""

    result_type: str
    source_id: UUID
    document_id: UUID
    page_id: UUID | None
    page_number: int | None
    paragraph_id: UUID | None
    table_id: UUID | None
    section_title: str | None
    title: str | None
    content: str
    searchable_text: str
    base_score: float


@dataclass(frozen=True)
class KeywordSearchFilters:
    """Structural constraints narrowing a keyword search."""

    document_id: UUID | None = None
    page_number: int | None = None
    section_title: str | None = None
    result_types: frozenset[str] = field(default_factory=lambda: frozenset())


def _normalized_rank(rank: float) -> float:
    """Map an unbounded ``ts_rank_cd`` value into ``[0, 1)``."""
    if rank <= 0.0:
        return 0.0
    return rank / (rank + 1.0)


def _sqlite_has_signal(parsed: ParsedQuery, searchable_text: str) -> bool:
    """Return whether any query signal appears in the searchable text (SQLite)."""
    lowered = searchable_text.lower()
    text_tokens = set(tokenize(searchable_text))
    if any(token in text_tokens for token in parsed.tokens):
        return True
    if any(phrase in lowered for phrase in parsed.phrases):
        return True
    if parsed.years and years_in_text(searchable_text) & set(parsed.years):
        return True
    if parsed.numeric_cores and numeric_cores_in_text(searchable_text) & set(parsed.numeric_cores):
        return True
    return False


class KeywordSearchRepository:
    """Lexical full-text search across text chunks and table summaries."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    @property
    def _is_postgres(self) -> bool:
        return self.session.bind is not None and self.session.bind.dialect.name == "postgresql"

    async def search(
        self,
        parsed: ParsedQuery,
        *,
        filters: KeywordSearchFilters,
        language: str,
        limit: int,
    ) -> list[KeywordHit]:
        """Return up to ``limit`` keyword hits per content type (unranked merge).

        The service is responsible for applying ranking bonuses, de-duplication,
        minimum-score filtering, and final ordering. This method only performs
        matching, structural filtering, and lexical base scoring.
        """
        include_chunks = not filters.result_types or TEXT_CHUNK in filters.result_types
        include_summaries = not filters.result_types or TABLE_SUMMARY in filters.result_types

        hits: list[KeywordHit] = []
        if include_chunks:
            hits.extend(await self._search_text_chunks(parsed, filters, language, limit))
        if include_summaries:
            hits.extend(await self._search_table_summaries(parsed, filters, language, limit))
        return hits

    async def _search_text_chunks(
        self,
        parsed: ParsedQuery,
        filters: KeywordSearchFilters,
        language: str,
        limit: int,
    ) -> list[KeywordHit]:
        conditions: list[ColumnElement[bool]] = []
        if filters.document_id is not None:
            conditions.append(TextChunk.document_id == filters.document_id)
        if filters.section_title is not None:
            conditions.append(TextChunk.section_title == filters.section_title)
        if filters.page_number is not None:
            conditions.append(Page.page_number == filters.page_number)

        if self._is_postgres:
            tsquery = func.websearch_to_tsquery(language, parsed.normalized)
            search_vector: ColumnElement = literal_column("text_chunks.search_vector")
            rank = func.ts_rank_cd(search_vector, tsquery)
            stmt = (
                select(TextChunk, Page.page_number, rank.label("rank"))
                .join(Page, TextChunk.page_id == Page.id)
                .where(search_vector.op("@@")(tsquery), *conditions)
                .order_by(rank.desc())
                .limit(limit)
            )
            rows = (await self.session.execute(stmt)).all()
            return [
                self._chunk_hit(chunk, page_number, _normalized_rank(float(rank_value)))
                for chunk, page_number, rank_value in rows
            ]

        stmt = (
            select(TextChunk, Page.page_number)
            .join(Page, TextChunk.page_id == Page.id)
            .where(*conditions)
        )
        rows = (await self.session.execute(stmt)).all()
        hits: list[KeywordHit] = []
        for chunk, page_number in rows:
            searchable = self._chunk_searchable_text(chunk)
            if not _sqlite_has_signal(parsed, searchable):
                continue
            hits.append(self._chunk_hit(chunk, page_number, lexical_base_score(parsed, searchable)))
        return hits

    async def _search_table_summaries(
        self,
        parsed: ParsedQuery,
        filters: KeywordSearchFilters,
        language: str,
        limit: int,
    ) -> list[KeywordHit]:
        conditions: list[ColumnElement[bool]] = []
        if filters.document_id is not None:
            conditions.append(TableSummary.document_id == filters.document_id)
        if filters.section_title is not None:
            conditions.append(Table.section_title == filters.section_title)
        if filters.page_number is not None:
            conditions.append(Table.source_page_number == filters.page_number)

        if self._is_postgres:
            tsquery = func.websearch_to_tsquery(language, parsed.normalized)
            search_vector: ColumnElement = literal_column("table_summaries.search_vector")
            rank = func.ts_rank_cd(search_vector, tsquery)
            stmt = (
                select(TableSummary, Table, rank.label("rank"))
                .join(Table, TableSummary.table_id == Table.id)
                .where(search_vector.op("@@")(tsquery), *conditions)
                .order_by(rank.desc())
                .limit(limit)
            )
            rows = (await self.session.execute(stmt)).all()
            return [
                self._summary_hit(summary, table, _normalized_rank(float(rank_value)))
                for summary, table, rank_value in rows
            ]

        stmt = (
            select(TableSummary, Table)
            .join(Table, TableSummary.table_id == Table.id)
            .where(*conditions)
        )
        rows = (await self.session.execute(stmt)).all()
        hits: list[KeywordHit] = []
        for summary, table in rows:
            searchable = self._summary_searchable_text(summary, table)
            if not _sqlite_has_signal(parsed, searchable):
                continue
            hits.append(self._summary_hit(summary, table, lexical_base_score(parsed, searchable)))
        return hits

    @staticmethod
    def _chunk_searchable_text(chunk: TextChunk) -> str:
        parts = [chunk.section_title or "", chunk.search_text or "", chunk.chunk_text or ""]
        return " ".join(part for part in parts if part)

    @staticmethod
    def _summary_searchable_text(summary: TableSummary, table: Table) -> str:
        parts = [
            table.table_title or "",
            table.section_title or "",
            summary.search_text or "",
            summary.summary_text or "",
        ]
        return " ".join(part for part in parts if part)

    @classmethod
    def _chunk_hit(cls, chunk: TextChunk, page_number: int | None, base_score: float) -> KeywordHit:
        return KeywordHit(
            result_type=TEXT_CHUNK,
            source_id=chunk.id,
            document_id=chunk.document_id,
            page_id=chunk.page_id,
            page_number=page_number,
            paragraph_id=chunk.paragraph_id,
            table_id=None,
            section_title=chunk.section_title,
            title=None,
            content=chunk.chunk_text,
            searchable_text=cls._chunk_searchable_text(chunk),
            base_score=base_score,
        )

    @classmethod
    def _summary_hit(cls, summary: TableSummary, table: Table, base_score: float) -> KeywordHit:
        return KeywordHit(
            result_type=TABLE_SUMMARY,
            source_id=summary.id,
            document_id=summary.document_id,
            page_id=table.page_id,
            page_number=table.source_page_number,
            paragraph_id=None,
            table_id=summary.table_id,
            section_title=table.section_title,
            title=table.table_title,
            content=summary.summary_text,
            searchable_text=cls._summary_searchable_text(summary, table),
            base_score=base_score,
        )
