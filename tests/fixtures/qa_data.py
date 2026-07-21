"""Shared fixtures for question-answering tests: seeding and fake retrieval."""

from uuid import UUID, uuid4

from app.models.document import (
    ChunkingStatus,
    Document,
    EmbeddingStatus,
    ProcessingStatus,
    TableExtractionStatus,
    TableSummaryStatus,
)
from app.models.page import Page
from app.models.paragraph import Paragraph
from app.models.table import Table
from app.repositories.search_repository import TABLE_SUMMARY, TEXT_CHUNK
from app.services.hybrid_fusion import HybridCandidate
from app.services.query_classifier import QueryClassification, QueryType
from app.services.reranked_search_service import RerankedSearchOutcome
from app.services.reranking_service import RankingSignals, RerankedCandidate


async def seed_answerable_document(
    session,
    *,
    unique: str,
    paragraph_text: str = "Revenue rose in 2025. Net income also rose.",
    table_headers: list[str] | None = None,
    table_rows: list[list[str]] | None = None,
    page_number: int = 48,
    section: str = "Financial Statements",
    table_title: str = "Consolidated Statements of Operations",
    embeddings_completed: bool = True,
) -> dict:
    """Seed a document with one paragraph and (optionally) one table."""
    document = Document(
        original_filename="q.pdf",
        stored_filename="q.pdf",
        file_path="/tmp/q.pdf",
        file_hash=f"hash-qa-{unique}",
        file_size=10,
        mime_type="application/pdf",
        processing_status=ProcessingStatus.COMPLETED,
        chunking_status=ChunkingStatus.COMPLETED,
        table_extraction_status=TableExtractionStatus.COMPLETED,
        table_summary_status=TableSummaryStatus.COMPLETED,
        embedding_status=(
            EmbeddingStatus.COMPLETED if embeddings_completed else EmbeddingStatus.PENDING
        ),
    )
    session.add(document)
    await session.flush()

    page = Page(
        document_id=document.id,
        page_number=page_number,
        width=600.0,
        height=800.0,
        raw_text="",
        cleaned_text="",
        text_blocks_json=[],
    )
    session.add(page)
    await session.flush()

    paragraph = Paragraph(
        document_id=document.id,
        page_id=page.id,
        section_title=section,
        paragraph_index=0,
        full_text=paragraph_text,
        token_count=len(paragraph_text.split()),
    )
    session.add(paragraph)
    await session.flush()

    table_id = None
    if table_headers is not None:
        table = Table(
            document_id=document.id,
            page_id=page.id,
            source_page_number=page_number,
            section_title=section,
            table_index=0,
            table_title=table_title,
            headers_json={"header_rows": [table_headers], "flattened_headers": table_headers},
            rows_json=table_rows or [],
            markdown_content="| " + " | ".join(table_headers) + " |",
            raw_text="",
            bounding_box_json={"x0": 0.0, "y0": 0.0, "x1": 1.0, "y1": 1.0},
            extraction_method="pdfplumber_lines",
            extraction_confidence=0.9,
            extraction_warnings_json=[],
            row_count=max(1, len(table_rows or [])),
            column_count=len(table_headers),
            table_fingerprint=f"fp-qa-{unique}",
            is_continuation=False,
        )
        session.add(table)
        await session.flush()
        table_id = table.id

    await session.commit()
    return {
        "document_id": document.id,
        "page_id": page.id,
        "paragraph_id": paragraph.id,
        "table_id": table_id,
        "page_number": page_number,
        "section": section,
        "table_title": table_title,
    }


def text_candidate(seed: dict, *, rerank: float = 0.9, matched=()) -> RerankedCandidate:
    candidate = HybridCandidate(
        result_type=TEXT_CHUNK,
        source_id=uuid4(),
        document_id=seed["document_id"],
        page_id=seed["page_id"],
        page_number=seed["page_number"],
        paragraph_id=seed["paragraph_id"],
        table_id=None,
        section_title=seed["section"],
        title=None,
        content="chunk fragment",
        raw_semantic_score=rerank,
        raw_keyword_score=rerank,
        normalized_semantic_score=rerank,
        normalized_keyword_score=rerank,
        hybrid_score=rerank,
        matched_terms=list(matched),
        match_type=None,
        has_semantic=True,
        has_keyword=True,
    )
    return RerankedCandidate(
        candidate=candidate, rerank_score=rerank, ranking_signals=RankingSignals()
    )


def table_candidate(seed: dict, *, rerank: float = 0.8) -> RerankedCandidate:
    candidate = HybridCandidate(
        result_type=TABLE_SUMMARY,
        source_id=uuid4(),
        document_id=seed["document_id"],
        page_id=seed["page_id"],
        page_number=seed["page_number"],
        paragraph_id=None,
        table_id=seed["table_id"],
        section_title=seed["section"],
        title=seed["table_title"],
        content="summary text",
        raw_semantic_score=rerank,
        raw_keyword_score=rerank,
        normalized_semantic_score=rerank,
        normalized_keyword_score=rerank,
        hybrid_score=rerank,
        matched_terms=[],
        match_type=None,
        has_semantic=True,
        has_keyword=True,
    )
    return RerankedCandidate(
        candidate=candidate, rerank_score=rerank, ranking_signals=RankingSignals()
    )


def make_classification(
    query_type: QueryType = QueryType.COMPARISON,
    *,
    years: tuple[int, ...] = (2025,),
    financial_terms: tuple[str, ...] = ("revenue",),
) -> QueryClassification:
    return QueryClassification(
        query_type=query_type,
        confidence=0.9,
        years=years,
        numbers=(),
        percentages=(),
        currency_values=(),
        financial_terms=financial_terms,
        requires_table=True,
        requires_calculation=False,
        matched_indicators=(),
    )


def make_outcome(
    candidates: list[RerankedCandidate], classification: QueryClassification | None = None
) -> RerankedSearchOutcome:
    return RerankedSearchOutcome(
        classification=classification or make_classification(),
        results=candidates,
        semantic_weight=0.45,
        keyword_weight=0.55,
    )


class FakeReranked:
    """A fake reranked-search service returning a fixed outcome."""

    def __init__(self, outcome: RerankedSearchOutcome, *, error: Exception | None = None) -> None:
        self.outcome = outcome
        self.error = error
        self.calls: list[object] = []

    async def search(self, request):
        self.calls.append(request)
        if self.error is not None:
            raise self.error
        return self.outcome


def uuid(n: int) -> UUID:
    return UUID(int=n)
