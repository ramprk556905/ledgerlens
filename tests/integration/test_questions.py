"""Integration tests for the question-answering API endpoint.

A deterministic bag-of-words embedding client and a deterministic fake answer
provider are injected via dependency overrides so the full upload -> process ->
chunk -> extract -> summarize -> embed -> ask pipeline runs offline. The fake
answer client records the prompt it receives so tests can assert that complete
paragraphs and tables were supplied.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from tests.fixtures import pdf_factory as pf
from tests.fixtures.fake_answer import (
    cited_answer_client,
    invalid_citation_client,
    no_answer_client,
)
from tests.fixtures.fake_embedding import BagOfWordsEmbeddingClient

UPLOAD_URL = "/api/v1/documents/upload"
BASE = "/api/v1/documents"
SEARCH_URL = "/api/v1/search"
HYBRID_URL = "/api/v1/search/hybrid"
RERANKED_URL = "/api/v1/search/reranked"
QUESTIONS_URL = "/api/v1/questions"


@asynccontextmanager
async def qa_app(session_factory, answer_client) -> AsyncIterator[object]:
    """Yield an AsyncClient with fake embedding and answer providers wired in."""
    from fastapi import Depends
    from httpx import ASGITransport, AsyncClient

    from app.config import get_settings
    from app.database.session import get_session
    from app.dependencies import (
        get_embedding_service,
        get_question_answering_service,
        get_reranked_search_service,
        get_semantic_search_service,
    )
    from app.main import create_app
    from app.services.embedding_service import EmbeddingService
    from app.services.question_answering_service import QuestionAnsweringService
    from app.services.semantic_search_service import SemanticSearchService

    settings = get_settings()
    fake_embed = BagOfWordsEmbeddingClient(settings.embedding_dimension)
    application = create_app()

    async def override_get_session() -> AsyncIterator[object]:
        async with session_factory() as session:
            yield session

    async def override_embedding_service() -> AsyncIterator[EmbeddingService]:
        async with session_factory() as session:
            yield EmbeddingService(session, settings, embedding_client=fake_embed)

    async def override_search_service() -> AsyncIterator[SemanticSearchService]:
        async with session_factory() as session:
            yield SemanticSearchService(session, settings, embedding_client=fake_embed)

    async def override_qa(
        reranked=Depends(get_reranked_search_service),
    ) -> AsyncIterator[QuestionAnsweringService]:
        async with session_factory() as session:
            yield QuestionAnsweringService(session, settings, reranked, answer_client)

    application.dependency_overrides[get_session] = override_get_session
    application.dependency_overrides[get_embedding_service] = override_embedding_service
    application.dependency_overrides[get_semantic_search_service] = override_search_service
    application.dependency_overrides[get_question_answering_service] = override_qa

    transport = ASGITransport(app=application)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        yield client
    application.dependency_overrides.clear()


async def _prepare(client, content: bytes, filename: str, *, embed: bool = True) -> str:
    uploaded = await client.post(UPLOAD_URL, files={"file": (filename, content, "application/pdf")})
    assert uploaded.status_code == 201, uploaded.text
    document_id = uploaded.json()["id"]
    assert (await client.post(f"{BASE}/{document_id}/process")).status_code == 200
    assert (await client.post(f"{BASE}/{document_id}/chunks/generate")).status_code == 200
    assert (await client.post(f"{BASE}/{document_id}/tables/extract")).status_code == 200
    assert (await client.post(f"{BASE}/{document_id}/tables/summaries/generate")).status_code == 200
    if embed:
        assert (await client.post(f"{BASE}/{document_id}/embeddings/generate")).status_code == 200
    return document_id


async def test_question_returns_grounded_answer(session_factory, upload_dir) -> None:
    answer = cited_answer_client()
    async with qa_app(session_factory, answer) as client:
        document_id = await _prepare(client, pf.currency_table_pdf(), "q1.pdf")
        response = await client.post(
            QUESTIONS_URL,
            json={"document_id": document_id, "question": "How did revenue change in 2025?"},
        )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["no_answer"] is False
    assert body["answer"] == "Revenue increased [SOURCE 1]."
    assert body["query_type"]
    assert body["retrieval"]["evidence_count"] >= 1
    assert len(body["citations"]) == 1
    citation = body["citations"][0]
    assert citation["source_type"] in {"paragraph", "table"}
    assert citation["page_number"] is not None


async def test_full_paragraph_supplied_end_to_end(session_factory, upload_dir) -> None:
    answer = cited_answer_client()
    async with qa_app(session_factory, answer) as client:
        document_id = await _prepare(client, pf.currency_table_pdf(), "q2.pdf")
        await client.post(
            QUESTIONS_URL,
            json={"document_id": document_id, "question": "How did revenue change?"},
        )
    # The provider received formatted evidence source blocks (full expansion).
    assert "[SOURCE 1]" in answer.last_user_prompt
    assert "Type: Paragraph" in answer.last_user_prompt or "Type: Table" in answer.last_user_prompt


async def test_no_answer_returns_exact_fallback(session_factory, upload_dir) -> None:
    async with qa_app(session_factory, no_answer_client()) as client:
        document_id = await _prepare(client, pf.currency_table_pdf(), "q3.pdf")
        response = await client.post(
            QUESTIONS_URL,
            json={"document_id": document_id, "question": "What is the CEO's favorite color?"},
        )
    body = response.json()
    assert body["no_answer"] is True
    assert body["answer"] == (
        "The provided document does not contain enough information to answer this question."
    )
    assert body["citations"] == []


async def test_invalid_citation_marker_produces_no_citation(session_factory, upload_dir) -> None:
    async with qa_app(session_factory, invalid_citation_client()) as client:
        document_id = await _prepare(client, pf.currency_table_pdf(), "q4.pdf")
        response = await client.post(
            QUESTIONS_URL, json={"document_id": document_id, "question": "What was revenue?"}
        )
    body = response.json()
    assert body["no_answer"] is False
    assert body["citations"] == []


async def test_unknown_document_returns_404(session_factory, upload_dir) -> None:
    async with qa_app(session_factory, cited_answer_client()) as client:
        response = await client.post(
            QUESTIONS_URL,
            json={
                "document_id": "00000000-0000-0000-0000-000000000000",
                "question": "What was revenue?",
            },
        )
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "DOCUMENT_NOT_FOUND"


async def test_missing_embeddings_returns_controlled_error(session_factory, upload_dir) -> None:
    async with qa_app(session_factory, cited_answer_client()) as client:
        document_id = await _prepare(client, pf.ruled_table_pdf(), "q5.pdf", embed=False)
        response = await client.post(
            QUESTIONS_URL, json={"document_id": document_id, "question": "What was revenue?"}
        )
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "EMBEDDINGS_NOT_GENERATED"


async def test_provider_unavailable_returns_503(session_factory, upload_dir) -> None:
    async with qa_app(session_factory, None) as client:
        document_id = await _prepare(client, pf.currency_table_pdf(), "q6.pdf")
        response = await client.post(
            QUESTIONS_URL, json={"document_id": document_id, "question": "What was revenue?"}
        )
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "ANSWER_PROVIDER_UNAVAILABLE"


async def test_empty_question_returns_400(session_factory, upload_dir) -> None:
    async with qa_app(session_factory, cited_answer_client()) as client:
        document_id = await _prepare(client, pf.ruled_table_pdf(), "q7.pdf")
        response = await client.post(
            QUESTIONS_URL, json={"document_id": document_id, "question": "   "}
        )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "QUESTION_EMPTY"


async def test_long_question_returns_400(session_factory, upload_dir) -> None:
    async with qa_app(session_factory, cited_answer_client()) as client:
        document_id = await _prepare(client, pf.ruled_table_pdf(), "q8.pdf")
        response = await client.post(
            QUESTIONS_URL, json={"document_id": document_id, "question": "x " * 2000}
        )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "QUESTION_TOO_LONG"


async def test_deterministic_repeated_requests(session_factory, upload_dir) -> None:
    async with qa_app(session_factory, cited_answer_client()) as client:
        document_id = await _prepare(client, pf.currency_table_pdf(), "q9.pdf")
        payload = {"document_id": document_id, "question": "How did revenue change in 2025?"}
        first = (await client.post(QUESTIONS_URL, json=payload)).json()
        second = (await client.post(QUESTIONS_URL, json=payload)).json()
    assert first["answer"] == second["answer"]
    assert [c["source_id"] for c in first["citations"]] == [
        c["source_id"] for c in second["citations"]
    ]


async def test_existing_search_endpoints_still_work(session_factory, upload_dir) -> None:
    async with qa_app(session_factory, cited_answer_client()) as client:
        document_id = await _prepare(client, pf.currency_table_pdf(), "q10.pdf")
        semantic = await client.post(
            SEARCH_URL, json={"document_id": document_id, "query": "revenue", "top_k": 3}
        )
        hybrid = await client.post(
            HYBRID_URL, json={"document_id": document_id, "query": "revenue"}
        )
        reranked = await client.post(
            RERANKED_URL, json={"document_id": document_id, "query": "revenue"}
        )
    assert semantic.status_code == 200 and "search_type" not in semantic.json()
    assert hybrid.json()["search_type"] == "hybrid"
    assert reranked.json()["search_type"] == "reranked"


async def test_question_does_not_modify_data(session_factory, upload_dir) -> None:
    async with qa_app(session_factory, cited_answer_client()) as client:
        document_id = await _prepare(client, pf.currency_table_pdf(), "q11.pdf")
        before = (await client.get(f"{BASE}/{document_id}/embeddings/status")).json()
        await client.post(
            QUESTIONS_URL, json={"document_id": document_id, "question": "What was revenue?"}
        )
        after = (await client.get(f"{BASE}/{document_id}/embeddings/status")).json()
    assert after["embedding_status"] == before["embedding_status"] == "completed"
    assert after["embedding_count"] == before["embedding_count"]
