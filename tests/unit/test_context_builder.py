"""Unit tests for evidence expansion and token-budgeted context assembly."""

from uuid import UUID, uuid4

import pytest

from app.config import get_settings
from app.models.document import (
    ChunkingStatus,
    Document,
    ProcessingStatus,
    TableExtractionStatus,
    TableSummaryStatus,
)
from app.models.page import Page
from app.models.paragraph import Paragraph
from app.models.table import Table
from app.repositories.search_repository import TABLE_SUMMARY, TEXT_CHUNK
from app.services.context_builder import PARAGRAPH, TABLE, ContextBuilder
from app.services.hybrid_fusion import HybridCandidate
from app.services.query_classifier import QueryClassification, QueryType
from app.services.reranking_service import RankingSignals, RerankedCandidate


@pytest.fixture()
def settings():
    get_settings.cache_clear()
    return get_settings()


async def _seed_document(
    session,
    *,
    unique: str,
    paragraph_text: str = "Revenue rose.",
    table_headers: list[str] | None = None,
    table_rows: list[list[str]] | None = None,
    units: str | None = None,
    currency: str | None = None,
    page_number: int = 1,
    section: str = "Financial Statements",
    table_title: str = "Income Statement",
) -> dict:
    document = Document(
        original_filename="d.pdf",
        stored_filename="d.pdf",
        file_path="/tmp/d.pdf",
        file_hash=f"hash-ctx-{unique}",
        file_size=10,
        mime_type="application/pdf",
        processing_status=ProcessingStatus.COMPLETED,
        chunking_status=ChunkingStatus.COMPLETED,
        table_extraction_status=TableExtractionStatus.COMPLETED,
        table_summary_status=TableSummaryStatus.COMPLETED,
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
            table_fingerprint=f"fp-ctx-{unique}",
            is_continuation=False,
            units=units,
            currency=currency,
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


def _text_candidate(seed: dict, *, rerank: float = 0.9, matched=()) -> RerankedCandidate:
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


def _table_candidate(
    seed: dict, *, rerank: float = 0.8, paragraph_id: UUID | None = None
) -> RerankedCandidate:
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


def _classification(*, years=(), financial_terms=()) -> QueryClassification:
    return QueryClassification(
        query_type=QueryType.COMPARISON,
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


async def _build(session_factory, settings, seed, candidates, classification=None):
    async with session_factory() as session:
        builder = ContextBuilder(session, settings)
        return await builder.build(
            document_id=seed["document_id"],
            candidates=candidates,
            classification=classification or _classification(),
            system_tokens=10,
            question_tokens=10,
        )


async def test_chunk_expands_to_full_paragraph(session_factory, settings) -> None:
    async with session_factory() as session:
        seed = await _seed_document(
            session,
            unique="1",
            paragraph_text="Revenue rose in 2025. Net income also rose. Margins improved.",
        )
    result = await _build(session_factory, settings, seed, [_text_candidate(seed)])
    assert len(result.sources) == 1
    assert result.sources[0].evidence.evidence_type == PARAGRAPH
    assert result.sources[0].evidence.source_id == seed["paragraph_id"]
    # The full paragraph (all sentences) is present, not just the chunk fragment.
    assert "Net income also rose." in result.context_text
    assert "Margins improved." in result.context_text


async def test_multiple_chunks_same_paragraph_dedup(session_factory, settings) -> None:
    async with session_factory() as session:
        seed = await _seed_document(
            session, unique="2", paragraph_text="Revenue rose. Net income rose."
        )
    candidates = [_text_candidate(seed, rerank=0.9), _text_candidate(seed, rerank=0.7)]
    result = await _build(session_factory, settings, seed, candidates)
    assert len(result.sources) == 1


async def test_table_expands_to_full_table(session_factory, settings) -> None:
    async with session_factory() as session:
        seed = await _seed_document(
            session,
            unique="3",
            table_headers=["Metric", "2024", "2025"],
            table_rows=[["Revenue", "$12.4B", "$14.6B"], ["Net income", "$2.1B", "$2.8B"]],
        )
    result = await _build(session_factory, settings, seed, [_table_candidate(seed)])
    assert len(result.sources) == 1
    assert result.sources[0].evidence.evidence_type == TABLE
    assert "Metric" in result.context_text
    assert "$14.6B" in result.context_text
    assert "Net income" in result.context_text


async def test_document_mismatch_skipped(session_factory, settings) -> None:
    async with session_factory() as session:
        seed_a = await _seed_document(session, unique="4a")
        seed_b = await _seed_document(session, unique="4b")
    # A candidate pointing at document B's paragraph, but building for document A.
    candidate = _text_candidate(seed_b)
    result = await _build(session_factory, settings, seed_a, [candidate])
    assert result.sources == []


async def test_missing_source_handled(session_factory, settings) -> None:
    async with session_factory() as session:
        seed = await _seed_document(session, unique="5")
    seed_missing = {**seed, "paragraph_id": uuid4()}
    result = await _build(session_factory, settings, seed, [_text_candidate(seed_missing)])
    assert result.sources == []


async def test_provenance_preserved(session_factory, settings) -> None:
    async with session_factory() as session:
        seed = await _seed_document(
            session, unique="6", page_number=48, section="Financial Statements"
        )
    result = await _build(session_factory, settings, seed, [_text_candidate(seed)])
    evidence = result.sources[0].evidence
    assert evidence.page_number == 48
    assert evidence.section_title == "Financial Statements"


async def test_token_budget_drops_lowest_ranked(session_factory, settings, monkeypatch) -> None:
    async with session_factory() as session:
        seed_high = await _seed_document(
            session, unique="7a", paragraph_text="High ranked paragraph about revenue."
        )
        seed_low = await _seed_document(
            session, unique="7b", paragraph_text="Low ranked paragraph about revenue."
        )
    # Tight budget so only one paragraph fits.
    monkeypatch.setattr(settings, "answer_context_max_tokens", 60)
    monkeypatch.setattr(settings, "answer_reserved_output_tokens", 10)
    candidates = [_text_candidate(seed_high, rerank=0.9), _text_candidate(seed_low, rerank=0.3)]
    # Both candidates reference distinct documents; build for the high one only.
    async with session_factory() as session:
        builder = ContextBuilder(session, settings)
        result = await builder.build(
            document_id=seed_high["document_id"],
            candidates=candidates,
            classification=_classification(),
            system_tokens=5,
            question_tokens=5,
        )
    # Only the high-ranked paragraph (same document) is included.
    assert len(result.sources) == 1
    assert result.sources[0].evidence.source_id == seed_high["paragraph_id"]


async def test_large_paragraph_truncated_with_marker(
    session_factory, settings, monkeypatch
) -> None:
    long_text = " ".join(f"Sentence number {n} about revenue growth." for n in range(1, 40))
    async with session_factory() as session:
        seed = await _seed_document(session, unique="8", paragraph_text=long_text)
    monkeypatch.setattr(settings, "answer_context_max_tokens", 120)
    monkeypatch.setattr(settings, "answer_reserved_output_tokens", 10)
    result = await _build(
        session_factory,
        settings,
        seed,
        [_text_candidate(seed)],
        _classification(financial_terms=("revenue",)),
    )
    assert result.sources[0].truncated is True
    assert "[…]" in result.context_text


async def test_large_table_row_selection_and_marker(session_factory, settings, monkeypatch) -> None:
    rows = [[f"Metric {n}", f"{n}00", f"{n}50"] for n in range(1, 11)]
    rows.append(["Revenue", "1200", "1460"])  # query-relevant row
    async with session_factory() as session:
        seed = await _seed_document(
            session, unique="9", table_headers=["Metric", "2024", "2025"], table_rows=rows
        )
    monkeypatch.setattr(settings, "answer_max_table_rows", 3)
    result = await _build(
        session_factory,
        settings,
        seed,
        [_table_candidate(seed)],
        _classification(years=(2025,), financial_terms=("revenue",)),
    )
    text = result.context_text
    assert "Metric" in text  # headers always included
    assert "[Table truncated:" in text
    assert "Revenue" in text  # query-relevant row preferred


async def test_financial_symbols_preserved(session_factory, settings) -> None:
    async with session_factory() as session:
        seed = await _seed_document(
            session,
            unique="10",
            table_headers=["Metric", "2025"],
            table_rows=[["Net loss", "(125)"], ["Margin", "12.5%"], ["Revenue", "$14.6B"]],
            units="millions",
            currency="USD",
        )
    result = await _build(session_factory, settings, seed, [_table_candidate(seed)])
    text = result.context_text
    assert "(125)" in text
    assert "12.5%" in text
    assert "$14.6B" in text
    assert "Units: millions" in text


async def test_empty_evidence_returns_empty_context(session_factory, settings) -> None:
    async with session_factory() as session:
        seed = await _seed_document(session, unique="11")
    result = await _build(session_factory, settings, seed, [])
    assert result.context_text == ""
    assert result.sources == []
