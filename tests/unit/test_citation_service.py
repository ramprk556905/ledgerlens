"""Unit tests for citation extraction and validation."""

from uuid import UUID

from app.services.citation_service import CitationService
from app.services.context_builder import PARAGRAPH, TABLE, ContextSource, Evidence

service = CitationService()


def _uuid(n: int) -> UUID:
    return UUID(int=n)


def _source(
    number: int, *, evidence_type: str = PARAGRAPH, document_id: int = 1000
) -> ContextSource:
    evidence = Evidence(
        evidence_type=evidence_type,
        source_id=_uuid(500 + number),
        document_id=_uuid(document_id),
        page_id=_uuid(600 + number),
        page_number=40 + number,
        section_title="Financial Statements",
        title="Statement" if evidence_type == TABLE else None,
        rerank_score=0.9,
        hybrid_score=0.8,
        matched_terms=[],
    )
    return ContextSource(source_number=number, evidence=evidence, excerpt="…", truncated=False)


def test_extract_markers_first_appearance_dedup() -> None:
    assert service.extract_markers("a [SOURCE 2] b [SOURCE 1] c [SOURCE 2]") == [2, 1]


def test_valid_single_marker() -> None:
    citations = service.build_citations(
        answer_text="Revenue rose [SOURCE 1].",
        provider_numbers=[],
        sources=[_source(1)],
        document_id=_uuid(1000),
    )
    assert len(citations) == 1
    assert citations[0].source_marker == "SOURCE 1"
    assert citations[0].source_id == _uuid(501)
    assert citations[0].page_number == 41


def test_multiple_markers_ordered_by_appearance() -> None:
    citations = service.build_citations(
        answer_text="A [SOURCE 2] then B [SOURCE 1].",
        provider_numbers=[],
        sources=[_source(1), _source(2)],
        document_id=_uuid(1000),
    )
    assert [c.source_marker for c in citations] == ["SOURCE 2", "SOURCE 1"]


def test_duplicate_markers_collapse() -> None:
    citations = service.build_citations(
        answer_text="[SOURCE 1] and again [SOURCE 1].",
        provider_numbers=[1],
        sources=[_source(1)],
        document_id=_uuid(1000),
    )
    assert len(citations) == 1


def test_unknown_marker_dropped() -> None:
    citations = service.build_citations(
        answer_text="Revenue rose [SOURCE 9].",
        provider_numbers=[],
        sources=[_source(1)],
        document_id=_uuid(1000),
    )
    assert citations == []


def test_out_of_range_provider_number_dropped() -> None:
    citations = service.build_citations(
        answer_text="Revenue rose.",
        provider_numbers=[5],
        sources=[_source(1)],
        document_id=_uuid(1000),
    )
    assert citations == []


def test_paragraph_citation_uses_paragraph_type() -> None:
    citations = service.build_citations(
        answer_text="[SOURCE 1]",
        provider_numbers=[],
        sources=[_source(1, evidence_type=PARAGRAPH)],
        document_id=_uuid(1000),
    )
    assert citations[0].source_type == PARAGRAPH


def test_table_citation_uses_table_type_and_title() -> None:
    citations = service.build_citations(
        answer_text="[SOURCE 1]",
        provider_numbers=[],
        sources=[_source(1, evidence_type=TABLE)],
        document_id=_uuid(1000),
    )
    assert citations[0].source_type == TABLE
    assert citations[0].title == "Statement"


def test_wrong_document_source_rejected() -> None:
    citations = service.build_citations(
        answer_text="[SOURCE 1]",
        provider_numbers=[],
        sources=[_source(1, document_id=2000)],
        document_id=_uuid(1000),
    )
    assert citations == []


def test_provider_numbers_appended_after_prose_markers() -> None:
    citations = service.build_citations(
        answer_text="Only [SOURCE 2] here.",
        provider_numbers=[1, 2],
        sources=[_source(1), _source(2)],
        document_id=_uuid(1000),
    )
    assert [c.source_marker for c in citations] == ["SOURCE 2", "SOURCE 1"]
