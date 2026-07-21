"""Pydantic schemas for the question-answering endpoint."""

from uuid import UUID

from pydantic import BaseModel, Field

from app.services.citation_service import Citation
from app.services.question_answering_service import AnswerOutcome


class QuestionRequest(BaseModel):
    """A grounded question over a single document."""

    document_id: UUID = Field(description="Document to answer from.")
    question: str = Field(min_length=1, description="The user's question.")
    top_k: int | None = Field(
        default=None, ge=1, description="Maximum evidence candidates to retrieve."
    )
    page_number: int | None = Field(
        default=None, ge=1, description="Restrict evidence to a specific page number."
    )
    section_title: str | None = Field(
        default=None, description="Restrict evidence to a specific section title."
    )
    result_types: list[str] | None = Field(
        default=None,
        description="Restrict evidence to 'text_chunk' and/or 'table_summary' sources.",
    )


class AnswerCitation(BaseModel):
    """A validated citation to a paragraph or table in the source document."""

    source_type: str
    source_id: UUID
    page_number: int | None = None
    section_title: str | None = None
    title: str | None = None
    evidence_excerpt: str
    source_marker: str

    @classmethod
    def from_citation(cls, citation: Citation) -> "AnswerCitation":
        """Build a response citation from an internal citation."""
        return cls(
            source_type=citation.source_type,
            source_id=citation.source_id,
            page_number=citation.page_number,
            section_title=citation.section_title,
            title=citation.title,
            evidence_excerpt=citation.evidence_excerpt,
            source_marker=citation.source_marker,
        )


class AnswerRetrievalMetadata(BaseModel):
    """Retrieval counts describing how the answer was grounded."""

    candidate_count: int
    evidence_count: int


class QuestionResponse(BaseModel):
    """A grounded answer with citations and retrieval metadata."""

    document_id: UUID
    question: str
    answer: str
    query_type: str
    confidence: float
    citations: list[AnswerCitation]
    retrieval: AnswerRetrievalMetadata
    no_answer: bool

    @classmethod
    def from_outcome(cls, outcome: AnswerOutcome) -> "QuestionResponse":
        """Build the response from a question-answering outcome."""
        return cls(
            document_id=outcome.document_id,
            question=outcome.question,
            answer=outcome.answer,
            query_type=outcome.query_type,
            confidence=outcome.confidence,
            citations=[AnswerCitation.from_citation(c) for c in outcome.citations],
            retrieval=AnswerRetrievalMetadata(
                candidate_count=outcome.candidate_count,
                evidence_count=outcome.evidence_count,
            ),
            no_answer=outcome.no_answer,
        )
