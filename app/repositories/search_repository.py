"""Repository performing semantic (vector) search across embedded content.

Searches both text chunks and table summaries using cosine similarity between a
query embedding and stored embeddings. On PostgreSQL it uses pgvector's native
``cosine_distance`` operator with the ivfflat index; on other dialects (such as
the SQLite database used by the test suite, where embeddings are stored as JSON
lists) it fetches candidate rows and computes cosine similarity in Python. This
Python path exists solely for test portability and is not a silent production
fallback.
"""

import math
from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.sql.elements import ColumnElement

from app.models.page import Page
from app.models.table import Table
from app.models.table_summary import TableSummary
from app.models.text_chunk import TextChunk

TEXT_CHUNK = "text_chunk"
TABLE_SUMMARY = "table_summary"


@dataclass(frozen=True)
class SearchHit:
    """A single ranked semantic-search result with provenance."""

    result_type: str
    id: UUID
    document_id: UUID
    page_number: int | None
    section_title: str | None
    score: float
    content: str
    page_id: UUID | None = None
    paragraph_id: UUID | None = None
    table_id: UUID | None = None


@dataclass(frozen=True)
class SearchFilters:
    """Optional constraints narrowing a semantic search."""

    document_id: UUID | None = None
    content_type: str | None = None
    page_number: int | None = None
    section_title: str | None = None


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Return the cosine similarity of two equal-length vectors."""
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for x, y in zip(a, b, strict=False):
        dot += x * y
        norm_a += x * x
        norm_b += y * y
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (math.sqrt(norm_a) * math.sqrt(norm_b))


class SearchRepository:
    """Vector-similarity search across text chunks and table summaries."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def semantic_search(
        self,
        query_embedding: list[float],
        *,
        filters: SearchFilters,
        limit: int,
    ) -> list[SearchHit]:
        """Return up to ``limit`` hits ranked by descending cosine similarity."""
        hits: list[SearchHit] = []
        include_chunks = filters.content_type in (None, TEXT_CHUNK)
        include_summaries = filters.content_type in (None, TABLE_SUMMARY)

        if include_chunks:
            hits.extend(await self._search_text_chunks(query_embedding, filters, limit))
        if include_summaries:
            hits.extend(await self._search_table_summaries(query_embedding, filters, limit))

        hits.sort(key=lambda hit: hit.score, reverse=True)
        return hits[:limit]

    @property
    def _is_postgres(self) -> bool:
        return self.session.bind is not None and self.session.bind.dialect.name == "postgresql"

    async def _search_text_chunks(
        self,
        query_embedding: list[float],
        filters: SearchFilters,
        limit: int,
    ) -> list[SearchHit]:
        conditions: list[ColumnElement[bool]] = [TextChunk.embedding.is_not(None)]
        if filters.document_id is not None:
            conditions.append(TextChunk.document_id == filters.document_id)
        if filters.section_title is not None:
            conditions.append(TextChunk.section_title == filters.section_title)
        if filters.page_number is not None:
            conditions.append(Page.page_number == filters.page_number)

        if self._is_postgres:
            distance = TextChunk.embedding.cosine_distance(query_embedding)
            stmt = (
                select(TextChunk, Page.page_number, distance.label("distance"))
                .join(Page, TextChunk.page_id == Page.id)
                .where(*conditions)
                .order_by(distance.asc())
                .limit(limit)
            )
            rows = (await self.session.execute(stmt)).all()
            return [
                self._chunk_hit(chunk, page_number, 1.0 - float(dist))
                for chunk, page_number, dist in rows
            ]

        stmt = (
            select(TextChunk, Page.page_number)
            .join(Page, TextChunk.page_id == Page.id)
            .where(*conditions)
        )
        rows = (await self.session.execute(stmt)).all()
        scored = [
            self._chunk_hit(
                chunk, page_number, _cosine_similarity(query_embedding, chunk.embedding)
            )
            for chunk, page_number in rows
            if chunk.embedding is not None
        ]
        scored.sort(key=lambda hit: hit.score, reverse=True)
        return scored[:limit]

    async def _search_table_summaries(
        self,
        query_embedding: list[float],
        filters: SearchFilters,
        limit: int,
    ) -> list[SearchHit]:
        conditions: list[ColumnElement[bool]] = [TableSummary.embedding.is_not(None)]
        if filters.document_id is not None:
            conditions.append(TableSummary.document_id == filters.document_id)
        if filters.section_title is not None:
            conditions.append(Table.section_title == filters.section_title)
        if filters.page_number is not None:
            conditions.append(Table.source_page_number == filters.page_number)

        if self._is_postgres:
            distance = TableSummary.embedding.cosine_distance(query_embedding)
            stmt = (
                select(
                    TableSummary,
                    Table.source_page_number,
                    Table.section_title,
                    distance.label("distance"),
                )
                .join(Table, TableSummary.table_id == Table.id)
                .where(*conditions)
                .order_by(distance.asc())
                .limit(limit)
            )
            rows = (await self.session.execute(stmt)).all()
            return [
                self._summary_hit(summary, page_number, section_title, 1.0 - float(dist))
                for summary, page_number, section_title, dist in rows
            ]

        stmt = (
            select(TableSummary, Table.source_page_number, Table.section_title)
            .join(Table, TableSummary.table_id == Table.id)
            .where(*conditions)
        )
        rows = (await self.session.execute(stmt)).all()
        scored = [
            self._summary_hit(
                summary,
                page_number,
                section_title,
                _cosine_similarity(query_embedding, summary.embedding),
            )
            for summary, page_number, section_title in rows
            if summary.embedding is not None
        ]
        scored.sort(key=lambda hit: hit.score, reverse=True)
        return scored[:limit]

    @staticmethod
    def _chunk_hit(chunk: TextChunk, page_number: int | None, score: float) -> SearchHit:
        return SearchHit(
            result_type=TEXT_CHUNK,
            id=chunk.id,
            document_id=chunk.document_id,
            page_number=page_number,
            section_title=chunk.section_title,
            score=score,
            content=chunk.chunk_text,
            page_id=chunk.page_id,
            paragraph_id=chunk.paragraph_id,
        )

    @staticmethod
    def _summary_hit(
        summary: TableSummary,
        page_number: int | None,
        section_title: str | None,
        score: float,
    ) -> SearchHit:
        return SearchHit(
            result_type=TABLE_SUMMARY,
            id=summary.id,
            document_id=summary.document_id,
            page_number=page_number,
            section_title=section_title,
            score=score,
            content=summary.summary_text,
            table_id=summary.table_id,
        )
