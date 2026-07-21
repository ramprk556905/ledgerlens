"""Grounded question-answering orchestration.

Validates a question, retrieves and re-ranks evidence via the Phase 10 reranked
search, expands it into complete paragraphs and tables, assembles a
token-budgeted context, calls the answer provider, and validates citations. It
is read-only: it never modifies documents, chunks, paragraphs, tables,
summaries, or embeddings, and it never calls the provider when there is no
evidence. Retrieval, classification, and re-ranking logic are reused, not
duplicated.
"""

from dataclasses import dataclass
from time import perf_counter
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.chunking.tokenizer import get_default_tokenizer
from app.config import Settings
from app.core.exceptions import AppException
from app.core.logging import get_logger
from app.prompts.answer_prompt import NO_ANSWER_TEXT, SYSTEM_PROMPT, build_user_prompt
from app.services.answer_client import (
    AnswerClient,
    AnswerClientError,
    AnswerProviderResult,
    TransientAnswerError,
)
from app.services.citation_service import Citation, CitationService
from app.services.context_builder import PARAGRAPH, TABLE, ContextBuilder, ContextResult
from app.services.query_classifier import QueryClassification
from app.services.reranked_search_service import (
    RerankedSearchOutcome,
    RerankedSearchQuery,
    RerankedSearchService,
)
from app.services.reranking_service import RerankedCandidate

logger = get_logger(__name__)

_QUERY_LENGTH_ERROR_MAP = {
    "RERANKED_SEARCH_QUERY_EMPTY": "QUESTION_EMPTY",
    "RERANKED_SEARCH_QUERY_TOO_LONG": "QUESTION_TOO_LONG",
}


@dataclass
class QuestionQuery:
    """A question-answering request prior to validation."""

    question: str
    document_id: UUID
    top_k: int | None = None
    page_number: int | None = None
    section_title: str | None = None
    result_types: list[str] | None = None


@dataclass(frozen=True)
class AnswerOutcome:
    """The final grounded answer and its metadata."""

    question: str
    document_id: UUID
    answer: str
    query_type: str
    confidence: float
    citations: list[Citation]
    candidate_count: int
    evidence_count: int
    no_answer: bool


class QuestionAnsweringService:
    """Coordinates retrieval, evidence expansion, generation, and citations."""

    def __init__(
        self,
        session: AsyncSession,
        settings: Settings,
        reranked_service: RerankedSearchService,
        answer_client: AnswerClient | None,
    ) -> None:
        self.settings = settings
        self.reranked = reranked_service
        self.answer_client = answer_client
        self.context_builder = ContextBuilder(session, settings)
        self.citations = CitationService()
        self.tokenizer = get_default_tokenizer()

    async def answer(self, request: QuestionQuery) -> AnswerOutcome:
        """Return a grounded answer with page-level citations.

        Raises:
            AppException: ``QUESTION_EMPTY`` (400), ``QUESTION_TOO_LONG`` (400),
                ``INVALID_SEARCH_FILTER`` (400), ``DOCUMENT_NOT_FOUND`` (404),
                ``EMBEDDINGS_NOT_GENERATED`` (409),
                ``ANSWER_PROVIDER_UNAVAILABLE`` (503), or a normalized
                answer/context/citation failure. Search provider/embedding errors
                propagate unchanged.
        """
        started = perf_counter()
        question = self._validate_question(request.question)
        top_k = self._resolve_top_k(request.top_k)

        search = await self._retrieve(question, request, top_k)
        classification = search.classification
        candidates = search.results
        candidate_count = len(candidates)

        if not candidates:
            return self._no_answer(request, question, classification, candidate_count, 0)

        context = await self._build_context(
            request.document_id, candidates, classification, question
        )
        if not context.sources:
            return self._no_answer(request, question, classification, candidate_count, 0)

        if self.answer_client is None:
            raise AppException(
                code="ANSWER_PROVIDER_UNAVAILABLE",
                message="No answer provider is configured.",
                status_code=503,
            )

        result = self._generate(question, classification, context)
        answer_text = result.answer_text.strip()
        if result.insufficient_evidence or not answer_text or answer_text == NO_ANSWER_TEXT:
            return self._no_answer(
                request, question, classification, candidate_count, len(context.sources)
            )

        citations = self._validate_citations(answer_text, result, context, request.document_id)
        confidence = self._confidence(context, citations)

        self._log(
            request,
            question,
            classification,
            candidate_count=candidate_count,
            context=context,
            citation_count=len(citations),
            no_answer=False,
            started=started,
        )
        return AnswerOutcome(
            question=question,
            document_id=request.document_id,
            answer=answer_text,
            query_type=str(classification.query_type),
            confidence=confidence,
            citations=citations,
            candidate_count=candidate_count,
            evidence_count=len(context.sources),
            no_answer=False,
        )

    async def _retrieve(
        self, question: str, request: QuestionQuery, top_k: int
    ) -> RerankedSearchOutcome:
        try:
            return await self.reranked.search(
                RerankedSearchQuery(
                    query=question,
                    document_id=request.document_id,
                    top_k=top_k,
                    page_number=request.page_number,
                    section_title=request.section_title,
                    result_types=request.result_types,
                )
            )
        except AppException as exc:
            mapped = _QUERY_LENGTH_ERROR_MAP.get(exc.code)
            if mapped is not None:
                raise AppException(code=mapped, message=exc.message, status_code=400) from exc
            raise

    async def _build_context(
        self,
        document_id: UUID,
        candidates: list[RerankedCandidate],
        classification: QueryClassification,
        question: str,
    ) -> ContextResult:
        try:
            return await self.context_builder.build(
                document_id=document_id,
                candidates=candidates,
                classification=classification,
                system_tokens=self.tokenizer.count(SYSTEM_PROMPT),
                question_tokens=self.tokenizer.count(question),
            )
        except Exception as exc:  # noqa: BLE001 - boundary: never leak internals
            raise AppException(
                code="CONTEXT_BUILD_FAILED",
                message="The answer context could not be assembled.",
                status_code=500,
            ) from exc

    def _generate(
        self, question: str, classification: QueryClassification, context: ContextResult
    ) -> AnswerProviderResult:
        assert self.answer_client is not None
        user_prompt = build_user_prompt(
            question, str(classification.query_type), context.context_text
        )
        attempts = self.settings.answer_max_retries + 1
        for attempt in range(attempts):
            try:
                return self.answer_client.generate_answer(
                    system_prompt=SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    max_output_tokens=self.settings.answer_max_output_tokens,
                )
            except TransientAnswerError as exc:
                if attempt >= attempts - 1:
                    raise AppException(
                        code=exc.code,
                        message="The answer request failed after retries.",
                        status_code=502,
                    ) from exc
            except AnswerClientError as exc:
                status = 503 if exc.code == "ANSWER_PROVIDER_UNAVAILABLE" else 502
                raise AppException(code=exc.code, message=exc.message, status_code=status) from exc
            except AppException:
                raise
            except Exception as exc:  # noqa: BLE001 - normalize unexpected provider errors
                raise AppException(
                    code="ANSWER_GENERATION_FAILED",
                    message="The answer could not be generated.",
                    status_code=502,
                ) from exc
        raise AppException(  # pragma: no cover - loop always returns or raises
            code="ANSWER_GENERATION_FAILED",
            message="The answer could not be generated.",
            status_code=502,
        )

    def _validate_citations(
        self,
        answer_text: str,
        result: AnswerProviderResult,
        context: ContextResult,
        document_id: UUID,
    ) -> list[Citation]:
        try:
            return self.citations.build_citations(
                answer_text=answer_text,
                provider_numbers=result.cited_source_numbers,
                sources=context.sources,
                document_id=document_id,
            )
        except Exception as exc:  # noqa: BLE001 - boundary: never leak internals
            raise AppException(
                code="CITATION_VALIDATION_FAILED",
                message="The answer citations could not be validated.",
                status_code=500,
            ) from exc

    def _confidence(self, context: ContextResult, citations: list[Citation]) -> float:
        """Return a documented heuristic confidence in ``[0, 1]``."""
        if not context.sources:
            return 0.0
        top = context.sources[:3]
        mean_rerank = sum(source.evidence.rerank_score for source in top) / len(top)
        coverage = min(1.0, len(citations) / len(context.sources))
        return round(min(1.0, max(0.0, 0.7 * mean_rerank + 0.3 * coverage)), 4)

    def _no_answer(
        self,
        request: QuestionQuery,
        question: str,
        classification: QueryClassification,
        candidate_count: int,
        evidence_count: int,
    ) -> AnswerOutcome:
        logger.info(
            "question answered with no-answer fallback",
            extra={
                "document_id": str(request.document_id),
                "question_length": len(question),
                "query_type": str(classification.query_type),
                "retrieved_candidate_count": candidate_count,
                "expanded_evidence_count": evidence_count,
                "no_answer": True,
            },
        )
        return AnswerOutcome(
            question=question,
            document_id=request.document_id,
            answer=NO_ANSWER_TEXT,
            query_type=str(classification.query_type),
            confidence=0.0,
            citations=[],
            candidate_count=candidate_count,
            evidence_count=evidence_count,
            no_answer=True,
        )

    def _validate_question(self, raw: str) -> str:
        question = raw.strip()
        if not question:
            raise AppException(
                code="QUESTION_EMPTY",
                message="The question must not be empty.",
                status_code=400,
            )
        if len(question) > self.settings.question_max_length:
            raise AppException(
                code="QUESTION_TOO_LONG",
                message=(
                    "The question exceeds the maximum length of "
                    f"{self.settings.question_max_length} characters."
                ),
                status_code=400,
            )
        return question

    def _resolve_top_k(self, top_k: int | None) -> int:
        if top_k is None:
            return self.settings.answer_retrieval_top_k
        if top_k < 1:
            raise AppException(
                code="INVALID_SEARCH_FILTER",
                message="top_k must be a positive integer.",
                status_code=400,
            )
        return min(top_k, self.settings.answer_max_retrieval_top_k)

    def _log(
        self,
        request: QuestionQuery,
        question: str,
        classification: QueryClassification,
        *,
        candidate_count: int,
        context: ContextResult,
        citation_count: int,
        no_answer: bool,
        started: float,
    ) -> None:
        paragraph_count = sum(1 for s in context.sources if s.evidence.evidence_type == PARAGRAPH)
        table_count = sum(1 for s in context.sources if s.evidence.evidence_type == TABLE)
        logger.info(
            "question answered",
            extra={
                "document_id": str(request.document_id),
                "question_length": len(question),
                "query_type": str(classification.query_type),
                "retrieved_candidate_count": candidate_count,
                "expanded_evidence_count": len(context.sources),
                "paragraph_evidence_count": paragraph_count,
                "table_evidence_count": table_count,
                "context_token_count": self.tokenizer.count(context.context_text),
                "citation_count": citation_count,
                "no_answer": no_answer,
                "total_duration_ms": round((perf_counter() - started) * 1000, 2),
                "provider": self.settings.answer_provider,
                "model": self.settings.answer_model,
            },
        )
