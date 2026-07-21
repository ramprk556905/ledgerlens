"""Integration tests for the embeddings and semantic-search API.

A deterministic bag-of-words embedding client is injected via dependency
overrides so the full upload -> process -> extract -> summarize -> embed ->
search pipeline runs offline with no external network calls.
"""

from collections.abc import AsyncIterator

import pytest

from tests.fixtures import pdf_factory as pf
from tests.fixtures.fake_embedding import BagOfWordsEmbeddingClient

UPLOAD_URL = "/api/v1/documents/upload"
BASE = "/api/v1/documents"
SEARCH_URL = "/api/v1/search"


@pytest.fixture()
async def embed_client(session_factory, upload_dir) -> AsyncIterator[object]:
    """Yield an AsyncClient with DB and a fake embedding provider wired in."""
    from httpx import ASGITransport, AsyncClient

    from app.config import get_settings
    from app.database.session import get_session
    from app.dependencies import get_embedding_service, get_semantic_search_service
    from app.main import create_app
    from app.services.embedding_service import EmbeddingService
    from app.services.semantic_search_service import SemanticSearchService

    settings = get_settings()
    fake = BagOfWordsEmbeddingClient(settings.embedding_dimension)
    application = create_app()

    async def override_get_session() -> AsyncIterator[object]:
        async with session_factory() as session:
            yield session

    async def override_embedding_service() -> AsyncIterator[EmbeddingService]:
        async with session_factory() as session:
            yield EmbeddingService(session, settings, embedding_client=fake)

    async def override_search_service() -> AsyncIterator[SemanticSearchService]:
        async with session_factory() as session:
            yield SemanticSearchService(session, settings, embedding_client=fake)

    application.dependency_overrides[get_session] = override_get_session
    application.dependency_overrides[get_embedding_service] = override_embedding_service
    application.dependency_overrides[get_semantic_search_service] = override_search_service

    transport = ASGITransport(app=application)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        yield client
    application.dependency_overrides.clear()


async def _prepare_document(client, content: bytes, filename: str) -> str:
    uploaded = await client.post(UPLOAD_URL, files={"file": (filename, content, "application/pdf")})
    assert uploaded.status_code == 201, uploaded.text
    document_id = uploaded.json()["id"]
    assert (await client.post(f"{BASE}/{document_id}/process")).status_code == 200
    assert (await client.post(f"{BASE}/{document_id}/chunks/generate")).status_code == 200
    assert (await client.post(f"{BASE}/{document_id}/tables/extract")).status_code == 200
    assert (await client.post(f"{BASE}/{document_id}/tables/summaries/generate")).status_code == 200
    return document_id


async def test_generate_embeddings_and_status(embed_client):
    document_id = await _prepare_document(embed_client, pf.currency_table_pdf(), "e.pdf")

    gen = await embed_client.post(f"{BASE}/{document_id}/embeddings/generate")
    assert gen.status_code == 200, gen.text
    body = gen.json()
    assert body["embedding_status"] == "completed"
    assert body["embedding_count"] == body["chunk_count"] + body["summary_count"]

    status = await embed_client.get(f"{BASE}/{document_id}/embeddings/status")
    assert status.status_code == 200
    assert status.json()["embedding_status"] == "completed"
    assert status.json()["embedding_dimension"] is not None


async def test_search_returns_ranked_results(embed_client):
    document_id = await _prepare_document(embed_client, pf.currency_table_pdf(), "s.pdf")
    await embed_client.post(f"{BASE}/{document_id}/embeddings/generate")

    response = await embed_client.post(
        SEARCH_URL, json={"query": "revenue", "document_id": document_id, "top_k": 5}
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["query"] == "revenue"
    assert body["count"] == len(body["results"])
    if body["results"]:
        scores = [item["score"] for item in body["results"]]
        assert scores == sorted(scores, reverse=True)
        for item in body["results"]:
            assert item["result_type"] in {"text_chunk", "table_summary"}
            assert item["document_id"] == document_id


async def test_search_requires_embeddings(embed_client):
    document_id = await _prepare_document(embed_client, pf.ruled_table_pdf(), "r.pdf")
    response = await embed_client.post(
        SEARCH_URL, json={"query": "revenue", "document_id": document_id}
    )
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "EMBEDDINGS_NOT_GENERATED"


async def test_search_rejects_empty_query(embed_client):
    response = await embed_client.post(SEARCH_URL, json={"query": "   "})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "SEARCH_QUERY_INVALID"


async def test_embeddings_require_summaries(embed_client):
    uploaded = await embed_client.post(
        UPLOAD_URL, files={"file": ("x.pdf", pf.ruled_table_pdf(), "application/pdf")}
    )
    document_id = uploaded.json()["id"]
    await embed_client.post(f"{BASE}/{document_id}/process")
    await embed_client.post(f"{BASE}/{document_id}/chunks/generate")
    # Tables not extracted or summarized yet.
    response = await embed_client.post(f"{BASE}/{document_id}/embeddings/generate")
    assert response.status_code == 409
    assert response.json()["error"]["code"] in {
        "DOCUMENT_NOT_CHUNKED",
        "DOCUMENT_TABLES_NOT_SUMMARIZED",
    }


async def test_regenerating_summaries_resets_embeddings(embed_client):
    document_id = await _prepare_document(embed_client, pf.currency_table_pdf(), "reset.pdf")
    await embed_client.post(f"{BASE}/{document_id}/embeddings/generate")

    # Regenerating summaries should mark embeddings stale.
    await embed_client.post(f"{BASE}/{document_id}/tables/summaries/generate")
    status = await embed_client.get(f"{BASE}/{document_id}/embeddings/status")
    assert status.json()["embedding_status"] == "pending"
