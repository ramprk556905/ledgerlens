"""Question-answering endpoint.

Exposes a single POST endpoint that answers a natural-language question grounded
only in one document's evidence. The handler stays thin: it maps the request to
a validated query, delegates to
:class:`~app.services.question_answering_service.QuestionAnsweringService`, and
returns the answer with page-level citations.
"""

from fastapi import APIRouter, Depends

from app.dependencies import get_question_answering_service
from app.schemas.question import QuestionRequest, QuestionResponse
from app.services.question_answering_service import QuestionAnsweringService, QuestionQuery

router = APIRouter(prefix="/questions", tags=["questions"])


@router.post("", response_model=QuestionResponse)
async def ask_question(
    request: QuestionRequest,
    service: QuestionAnsweringService = Depends(get_question_answering_service),
) -> QuestionResponse:
    """Return a grounded answer with citations for a question over one document."""
    outcome = await service.answer(
        QuestionQuery(
            question=request.question,
            document_id=request.document_id,
            top_k=request.top_k,
            page_number=request.page_number,
            section_title=request.section_title,
            result_types=request.result_types,
        )
    )
    return QuestionResponse.from_outcome(outcome)
