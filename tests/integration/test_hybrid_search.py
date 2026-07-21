"""Integration tests for the hybrid-search API endpoint.

A deterministic bag-of-words embedding client is injected via dependency
overrides so the full upload -> process -> chunk -> extract -> summarize ->
embed -> hybrid-search pipeline runs offline with no external calls. The
standalone semantic and keyword endpoints are exercised through the same app to
confirm they remain unchanged.
"""

from collections.abc import AsyncIterator

import pytest

from tests.fixtures import pdf_factory as pf
from tests.fixtures.fake_embedding import BagOfWordsEmbeddingClient

UPLOAD_URL = "/api/v1/documents/upload"
BASE = "/api/v1/documents"
SEARCH_URL = "/api/v1/search"
KEYWORD_URL = "/api/v1/search/keyword"
HYBRID_URL = "/api/v1/search/hybrid"


@pytest.fixture()
async def hybrid_client(session_factory, upload_dir) -> AsyncIterator[object]:
    """Yield an AsyncClient with a fake embedding provider wired into search."""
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


async def test_hybrid_search_returns_fused_results(hybrid_client) -> None:
    document_id = await _prepare(hybrid_client, pf.currency_table_pdf(), "h1.pdf")
    response = await hybrid_client.post(
        HYBRID_URL, json={"document_id": document_id, "query": "revenue", "top_k": 5}
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["search_type"] == "hybrid"
    assert body["semantic_weight"] == 0.6
    assert body["keyword_weight"] == 0.4
    assert body["count"] == len(body["results"])
    for item in body["results"]:
        assert 0.0 <= item["semantic_score"] <= 1.0
        assert 0.0 <= item["keyword_score"] <= 1.0
        assert 0.0 <= item["hybrid_score"] <= 1.0
        assert item["document_id"] == document_id
        assert item["result_type"] in {"text_chunk", "table_summary"}


async def test_hybrid_results_ranked_descending(hybrid_client) -> None:
    document_id = await _prepare(hybrid_client, pf.currency_table_pdf(), "h2.pdf")
    body = (
        await hybrid_client.post(
            HYBRID_URL, json={"document_id": document_id, "query": "revenue net income"}
        )
    ).json()
    scores = [item["hybrid_score"] for item in body["results"]]
    assert scores == sorted(scores, reverse=True)


async def test_hybrid_unknown_document_returns_404(hybrid_client) -> None:
    response = await hybrid_client.post(
        HYBRID_URL,
        json={
            "document_id": "00000000-0000-0000-0000-000000000000",
            "query": "revenue",
        },
    )
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "DOCUMENT_NOT_FOUND"


async def test_hybrid_missing_embeddings_controlled_error(hybrid_client) -> None:
    document_id = await _prepare(hybrid_client, pf.ruled_table_pdf(), "h3.pdf", embed=False)
    response = await hybrid_client.post(
        HYBRID_URL, json={"document_id": document_id, "query": "revenue"}
    )
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "EMBEDDINGS_NOT_GENERATED"


async def test_hybrid_empty_query_returns_400(hybrid_client) -> None:
    document_id = await _prepare(hybrid_client, pf.ruled_table_pdf(), "h4.pdf")
    response = await hybrid_client.post(
        HYBRID_URL, json={"document_id": document_id, "query": "   "}
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "HYBRID_SEARCH_QUERY_EMPTY"


async def test_hybrid_result_type_filter(hybrid_client) -> None:
    document_id = await _prepare(hybrid_client, pf.currency_table_pdf(), "h5.pdf")
    response = await hybrid_client.post(
        HYBRID_URL,
        json={
            "document_id": document_id,
            "query": "revenue",
            "result_types": ["table_summary"],
        },
    )
    assert response.status_code == 200
    for item in response.json()["results"]:
        assert item["result_type"] == "table_summary"


async def test_hybrid_page_filter_no_match_is_empty(hybrid_client) -> None:
    document_id = await _prepare(hybrid_client, pf.currency_table_pdf(), "h6.pdf")
    response = await hybrid_client.post(
        HYBRID_URL,
        json={"document_id": document_id, "query": "revenue", "page_number": 999},
    )
    assert response.status_code == 200
    assert response.json()["results"] == []


async def test_hybrid_minimum_score_filter(hybrid_client) -> None:
    document_id = await _prepare(hybrid_client, pf.currency_table_pdf(), "h7.pdf")
    response = await hybrid_client.post(
        HYBRID_URL,
        json={"document_id": document_id, "query": "revenue", "minimum_score": 1.0},
    )
    assert response.status_code == 200
    # A threshold of 1.0 keeps only results that reach the maximum hybrid score.
    for item in response.json()["results"]:
        assert item["hybrid_score"] >= 1.0


async def test_hybrid_top_k(hybrid_client) -> None:
    document_id = await _prepare(hybrid_client, pf.currency_table_pdf(), "h8.pdf")
    response = await hybrid_client.post(
        HYBRID_URL, json={"document_id": document_id, "query": "revenue", "top_k": 1}
    )
    assert response.status_code == 200
    assert len(response.json()["results"]) <= 1


async def test_hybrid_stable_ordering_across_requests(hybrid_client) -> None:
    document_id = await _prepare(hybrid_client, pf.currency_table_pdf(), "h9.pdf")
    payload = {"document_id": document_id, "query": "revenue net income 2025"}
    first = (await hybrid_client.post(HYBRID_URL, json=payload)).json()["results"]
    second = (await hybrid_client.post(HYBRID_URL, json=payload)).json()["results"]
    assert [item["source_id"] for item in first] == [item["source_id"] for item in second]


async def test_standalone_semantic_endpoint_unchanged(hybrid_client) -> None:
    document_id = await _prepare(hybrid_client, pf.currency_table_pdf(), "h10.pdf")
    response = await hybrid_client.post(
        SEARCH_URL, json={"document_id": document_id, "query": "revenue", "top_k": 5}
    )
    assert response.status_code == 200
    body = response.json()
    assert "results" in body and "search_type" not in body


async def test_standalone_keyword_endpoint_unchanged(hybrid_client) -> None:
    document_id = await _prepare(hybrid_client, pf.currency_table_pdf(), "h11.pdf")
    response = await hybrid_client.post(
        KEYWORD_URL, json={"document_id": document_id, "query": "revenue"}
    )
    assert response.status_code == 200
    assert response.json()["search_type"] == "keyword"


async def test_hybrid_does_not_alter_stored_data(hybrid_client) -> None:
    document_id = await _prepare(hybrid_client, pf.currency_table_pdf(), "h12.pdf")
    before = (await hybrid_client.get(f"{BASE}/{document_id}/embeddings/status")).json()
    await hybrid_client.post(HYBRID_URL, json={"document_id": document_id, "query": "revenue"})
    after = (await hybrid_client.get(f"{BASE}/{document_id}/embeddings/status")).json()
    assert after["embedding_status"] == before["embedding_status"] == "completed"
    assert after["embedding_count"] == before["embedding_count"]
