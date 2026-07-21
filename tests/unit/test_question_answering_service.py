"""Unit tests for the question-answering orchestration service."""

from uuid import uuid4

import pytest

from app.config import get_settings
from app.core.exceptions import AppException
from app.prompts.answer_prompt import NO_ANSWER_TEXT
from app.services.answer_client import AnswerProviderResult
from app.services.question_answering_service import QuestionAnsweringService, QuestionQuery
from tests.fixtures.fake_answer import (
    RecordingAnswerClient,
    always_transient_client,
    auth_error_client,
    cited_answer_client,
    invalid_citation_client,
    no_answer_client,
)
from tests.fixtures.qa_data import (
    FakeReranked,
    make_outcome,
    seed_answerable_document,
    table_candidate,
    text_candidate,
)


@pytest.fixture()
def settings():
    get_settings.cache_clear()
    return get_settings()


async def _service(session_factory, settings, reranked, answer_client):
    session = session_factory()
    service = QuestionAnsweringService(
        session=await session.__aenter__(),
        settings=settings,
        reranked_service=reranked,  # type: ignore[arg-type]
        answer_client=answer_client,
    )
    return service, session


async def _answer(session_factory, settings, reranked, answer_client, **query):
    service, session = await _service(session_factory, settings, reranked, answer_client)
    try:
        return await service.answer(QuestionQuery(**query))
    finally:
        await session.__aexit__(None, None, None)


async def test_valid_answer_with_mixed_evidence(session_factory, settings) -> None:
    async with session_factory() as session:
        seed = await seed_answerable_document(
            session,
            unique="1",
            table_headers=["Metric", "2024", "2025"],
            table_rows=[["Revenue", "$12.4B", "$14.6B"]],
        )
    reranked = FakeReranked(make_outcome([text_candidate(seed), table_candidate(seed)]))
    answer = cited_answer_client()
    outcome = await _answer(
        session_factory,
        settings,
        reranked,
        answer,
        question="How did revenue change?",
        document_id=seed["document_id"],
    )
    assert outcome.no_answer is False
    assert outcome.answer == "Revenue increased [SOURCE 1]."
    assert outcome.query_type == "comparison"
    assert len(outcome.citations) == 1
    assert outcome.evidence_count == 2


async def test_full_paragraph_supplied_to_provider(session_factory, settings) -> None:
    async with session_factory() as session:
        seed = await seed_answerable_document(
            session,
            unique="2",
            paragraph_text="Revenue rose in 2025. Net income also rose. Margins improved further.",
        )
    answer = cited_answer_client()
    await _answer(
        session_factory,
        settings,
        FakeReranked(make_outcome([text_candidate(seed)])),
        answer,
        question="How did revenue change?",
        document_id=seed["document_id"],
    )
    # The provider received the complete paragraph, not just the chunk fragment.
    assert "Net income also rose." in answer.last_user_prompt
    assert "Margins improved further." in answer.last_user_prompt


async def test_full_table_supplied_to_provider(session_factory, settings) -> None:
    async with session_factory() as session:
        seed = await seed_answerable_document(
            session,
            unique="3",
            table_headers=["Metric", "2024", "2025"],
            table_rows=[["Revenue", "$12.4B", "$14.6B"], ["Net income", "$2.1B", "$2.8B"]],
        )
    answer = cited_answer_client()
    await _answer(
        session_factory,
        settings,
        FakeReranked(make_outcome([table_candidate(seed)])),
        answer,
        question="Compare revenue.",
        document_id=seed["document_id"],
    )
    prompt = answer.last_user_prompt
    assert "$14.6B" in prompt and "$2.8B" in prompt  # full table rows, not just the summary


async def test_no_evidence_returns_fallback_without_calling_provider(
    session_factory, settings
) -> None:
    async with session_factory() as session:
        seed = await seed_answerable_document(session, unique="4")
    answer = cited_answer_client()
    outcome = await _answer(
        session_factory,
        settings,
        FakeReranked(make_outcome([])),
        answer,
        question="What is revenue?",
        document_id=seed["document_id"],
    )
    assert outcome.no_answer is True
    assert outcome.answer == NO_ANSWER_TEXT
    assert outcome.citations == []
    assert answer.calls == 0  # provider never called without evidence


async def test_provider_insufficient_returns_fallback(session_factory, settings) -> None:
    async with session_factory() as session:
        seed = await seed_answerable_document(session, unique="5")
    outcome = await _answer(
        session_factory,
        settings,
        FakeReranked(make_outcome([text_candidate(seed)])),
        no_answer_client(),
        question="What is revenue?",
        document_id=seed["document_id"],
    )
    assert outcome.no_answer is True
    assert outcome.answer == NO_ANSWER_TEXT


async def test_empty_provider_answer_returns_fallback(session_factory, settings) -> None:
    async with session_factory() as session:
        seed = await seed_answerable_document(session, unique="6")
    answer = RecordingAnswerClient(AnswerProviderResult(answer_text="   "))
    outcome = await _answer(
        session_factory,
        settings,
        FakeReranked(make_outcome([text_candidate(seed)])),
        answer,
        question="What is revenue?",
        document_id=seed["document_id"],
    )
    assert outcome.no_answer is True


async def test_invalid_citation_marker_dropped(session_factory, settings) -> None:
    async with session_factory() as session:
        seed = await seed_answerable_document(session, unique="7")
    outcome = await _answer(
        session_factory,
        settings,
        FakeReranked(make_outcome([text_candidate(seed)])),
        invalid_citation_client(),
        question="What is revenue?",
        document_id=seed["document_id"],
    )
    # The answer is returned but the invalid [SOURCE 99] marker yields no citation.
    assert outcome.no_answer is False
    assert outcome.citations == []


async def test_provider_unavailable_raises(session_factory, settings) -> None:
    async with session_factory() as session:
        seed = await seed_answerable_document(session, unique="8")
    with pytest.raises(AppException) as exc:
        await _answer(
            session_factory,
            settings,
            FakeReranked(make_outcome([text_candidate(seed)])),
            None,
            question="What is revenue?",
            document_id=seed["document_id"],
        )
    assert exc.value.code == "ANSWER_PROVIDER_UNAVAILABLE"


async def test_transient_provider_failure_normalized(session_factory, settings) -> None:
    async with session_factory() as session:
        seed = await seed_answerable_document(session, unique="9")
    with pytest.raises(AppException) as exc:
        await _answer(
            session_factory,
            settings,
            FakeReranked(make_outcome([text_candidate(seed)])),
            always_transient_client(),
            question="What is revenue?",
            document_id=seed["document_id"],
        )
    assert exc.value.code == "ANSWER_REQUEST_FAILED"


async def test_auth_failure_not_retried(session_factory, settings) -> None:
    async with session_factory() as session:
        seed = await seed_answerable_document(session, unique="10")
    client = auth_error_client()
    with pytest.raises(AppException) as exc:
        await _answer(
            session_factory,
            settings,
            FakeReranked(make_outcome([text_candidate(seed)])),
            client,
            question="What is revenue?",
            document_id=seed["document_id"],
        )
    assert exc.value.code == "ANSWER_AUTH_FAILED"
    assert client.calls == 1  # not retried


async def test_retrieval_error_propagates(session_factory, settings) -> None:
    reranked = FakeReranked(
        make_outcome([]),
        error=AppException(code="EMBEDDINGS_NOT_GENERATED", message="x", status_code=409),
    )
    with pytest.raises(AppException) as exc:
        await _answer(
            session_factory,
            settings,
            reranked,
            cited_answer_client(),
            question="What is revenue?",
            document_id=uuid4(),
        )
    assert exc.value.code == "EMBEDDINGS_NOT_GENERATED"


async def test_empty_question_rejected(session_factory, settings) -> None:
    with pytest.raises(AppException) as exc:
        await _answer(
            session_factory,
            settings,
            FakeReranked(make_outcome([])),
            cited_answer_client(),
            question="   ",
            document_id=uuid4(),
        )
    assert exc.value.code == "QUESTION_EMPTY"


async def test_long_question_rejected(session_factory, settings) -> None:
    with pytest.raises(AppException) as exc:
        await _answer(
            session_factory,
            settings,
            FakeReranked(make_outcome([])),
            cited_answer_client(),
            question="x " * 2000,
            document_id=uuid4(),
        )
    assert exc.value.code == "QUESTION_TOO_LONG"


async def test_confidence_in_unit_interval(session_factory, settings) -> None:
    async with session_factory() as session:
        seed = await seed_answerable_document(session, unique="11")
    outcome = await _answer(
        session_factory,
        settings,
        FakeReranked(make_outcome([text_candidate(seed)])),
        cited_answer_client(),
        question="What is revenue?",
        document_id=seed["document_id"],
    )
    assert 0.0 < outcome.confidence <= 1.0


async def test_no_data_modified(session_factory, settings) -> None:
    async with session_factory() as session:
        seed = await seed_answerable_document(session, unique="12", paragraph_text="Original text.")
    await _answer(
        session_factory,
        settings,
        FakeReranked(make_outcome([text_candidate(seed)])),
        cited_answer_client(),
        question="What is revenue?",
        document_id=seed["document_id"],
    )
    async with session_factory() as session:
        from app.models.paragraph import Paragraph

        paragraph = await session.get(Paragraph, seed["paragraph_id"])
        assert paragraph is not None
        assert paragraph.full_text == "Original text."
