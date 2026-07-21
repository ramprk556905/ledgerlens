"""Integration tests for the reranked-search API endpoint.

A deterministic bag-of-words embedding client is injected via dependency
overrides so the full upload -> process -> chunk -> extract -> summarize ->
embed -> reranked-search pipeline runs offline. The standalone semantic,
keyword, and hybrid endpoints are exercised through the same app to confirm they
remain unchanged.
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
RERANKED_URL = "/api/v1/search/reranked"


@pytest.fixture()
async def reranked_client(session_factory, upload_dir) -> AsyncIterator[object]:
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


async def test_reranked_returns_classification_and_signals(reranked_client) -> None:
    document_id = await _prepare(reranked_client, pf.currency_table_pdf(), "r1.pdf")
    response = await reranked_client.post(
        RERANKED_URL,
        json={"document_id": document_id, "query": "What was revenue in 2025?", "top_k": 5},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["search_type"] == "reranked"
    classification = body["query_classification"]
    assert classification["query_type"] == "table_lookup"
    assert 0.0 <= classification["confidence"] <= 1.0
    assert classification["detected_years"] == [2025]
    assert body["effective_weights"] == {"semantic": 0.35, "keyword": 0.65}
    for item in body["results"]:
        assert 0.0 <= item["rerank_score"] <= 1.0
        signals = item["ranking_signals"]
        assert set(signals) == {
            "exact_year_match",
            "financial_term_match",
            "numeric_table_bonus",
            "section_match",
            "title_match",
            "result_type_bonus",
            "page_proximity",
        }


async def test_reranked_results_sorted_by_rerank_score(reranked_client) -> None:
    document_id = await _prepare(reranked_client, pf.currency_table_pdf(), "r2.pdf")
    body = (
        await reranked_client.post(
            RERANKED_URL, json={"document_id": document_id, "query": "revenue net income 2025"}
        )
    ).json()
    scores = [item["rerank_score"] for item in body["results"]]
    assert scores == sorted(scores, reverse=True)


async def test_table_lookup_prefers_table_via_result_type_bonus(reranked_client) -> None:
    document_id = await _prepare(reranked_client, pf.currency_table_pdf(), "r3.pdf")
    body = (
        await reranked_client.post(
            RERANKED_URL,
            json={"document_id": document_id, "query": "What was total revenue in 2025?"},
        )
    ).json()
    assert body["query_classification"]["query_type"] == "table_lookup"
    for item in body["results"]:
        expected = 0.10 if item["result_type"] == "table_summary" else 0.0
        assert item["ranking_signals"]["result_type_bonus"] == pytest.approx(expected)


async def test_definition_prefers_text_via_result_type_bonus(reranked_client) -> None:
    document_id = await _prepare(reranked_client, pf.currency_table_pdf(), "r4.pdf")
    body = (
        await reranked_client.post(
            RERANKED_URL, json={"document_id": document_id, "query": "What is goodwill?"}
        )
    ).json()
    assert body["query_classification"]["query_type"] == "definition"
    assert body["effective_weights"]["semantic"] > body["effective_weights"]["keyword"]
    for item in body["results"]:
        expected = 0.10 if item["result_type"] == "text_chunk" else 0.0
        assert item["ranking_signals"]["result_type_bonus"] == pytest.approx(expected)


async def test_comparison_classification(reranked_client) -> None:
    document_id = await _prepare(reranked_client, pf.currency_table_pdf(), "r5.pdf")
    body = (
        await reranked_client.post(
            RERANKED_URL,
            json={
                "document_id": document_id,
                "query": "Compare revenue and net income between 2024 and 2025",
            },
        )
    ).json()
    classification = body["query_classification"]
    assert classification["query_type"] == "comparison"
    assert classification["detected_years"] == [2024, 2025]
    assert "revenue" in classification["financial_terms"]


async def test_risk_classification(reranked_client) -> None:
    document_id = await _prepare(reranked_client, pf.currency_table_pdf(), "r6.pdf")
    body = (
        await reranked_client.post(
            RERANKED_URL,
            json={"document_id": document_id, "query": "What are the main business risks?"},
        )
    ).json()
    assert body["query_classification"]["query_type"] == "risk_analysis"


async def test_result_type_filter(reranked_client) -> None:
    document_id = await _prepare(reranked_client, pf.currency_table_pdf(), "r7.pdf")
    body = (
        await reranked_client.post(
            RERANKED_URL,
            json={
                "document_id": document_id,
                "query": "revenue",
                "result_types": ["table_summary"],
            },
        )
    ).json()
    for item in body["results"]:
        assert item["result_type"] == "table_summary"


async def test_page_filter_no_match_is_empty(reranked_client) -> None:
    document_id = await _prepare(reranked_client, pf.currency_table_pdf(), "r8.pdf")
    body = (
        await reranked_client.post(
            RERANKED_URL,
            json={"document_id": document_id, "query": "revenue", "page_number": 999},
        )
    ).json()
    assert body["results"] == []


async def test_minimum_score_filter(reranked_client) -> None:
    document_id = await _prepare(reranked_client, pf.currency_table_pdf(), "r9.pdf")
    body = (
        await reranked_client.post(
            RERANKED_URL,
            json={"document_id": document_id, "query": "revenue", "minimum_score": 1.0},
        )
    ).json()
    for item in body["results"]:
        assert item["rerank_score"] >= 1.0


async def test_top_k(reranked_client) -> None:
    document_id = await _prepare(reranked_client, pf.currency_table_pdf(), "r10.pdf")
    body = (
        await reranked_client.post(
            RERANKED_URL, json={"document_id": document_id, "query": "revenue", "top_k": 1}
        )
    ).json()
    assert len(body["results"]) <= 1


async def test_unknown_document_returns_404(reranked_client) -> None:
    response = await reranked_client.post(
        RERANKED_URL,
        json={"document_id": "00000000-0000-0000-0000-000000000000", "query": "revenue"},
    )
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "DOCUMENT_NOT_FOUND"


async def test_missing_embeddings_controlled_error(reranked_client) -> None:
    document_id = await _prepare(reranked_client, pf.ruled_table_pdf(), "r11.pdf", embed=False)
    response = await reranked_client.post(
        RERANKED_URL, json={"document_id": document_id, "query": "revenue"}
    )
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "EMBEDDINGS_NOT_GENERATED"


async def test_empty_query_returns_400(reranked_client) -> None:
    document_id = await _prepare(reranked_client, pf.ruled_table_pdf(), "r12.pdf")
    response = await reranked_client.post(
        RERANKED_URL, json={"document_id": document_id, "query": "   "}
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "RERANKED_SEARCH_QUERY_EMPTY"


async def test_stable_ordering_across_requests(reranked_client) -> None:
    document_id = await _prepare(reranked_client, pf.currency_table_pdf(), "r13.pdf")
    payload = {"document_id": document_id, "query": "revenue net income 2025"}
    first = (await reranked_client.post(RERANKED_URL, json=payload)).json()["results"]
    second = (await reranked_client.post(RERANKED_URL, json=payload)).json()["results"]
    assert [i["source_id"] for i in first] == [i["source_id"] for i in second]


async def test_existing_endpoints_still_work(reranked_client) -> None:
    document_id = await _prepare(reranked_client, pf.currency_table_pdf(), "r14.pdf")
    semantic = await reranked_client.post(
        SEARCH_URL, json={"document_id": document_id, "query": "revenue", "top_k": 3}
    )
    keyword = await reranked_client.post(
        KEYWORD_URL, json={"document_id": document_id, "query": "revenue"}
    )
    hybrid = await reranked_client.post(
        HYBRID_URL, json={"document_id": document_id, "query": "revenue"}
    )
    assert semantic.status_code == 200 and "search_type" not in semantic.json()
    assert keyword.json()["search_type"] == "keyword"
    assert hybrid.json()["search_type"] == "hybrid"


async def test_reranked_does_not_alter_stored_data(reranked_client) -> None:
    document_id = await _prepare(reranked_client, pf.currency_table_pdf(), "r15.pdf")
    before = (await reranked_client.get(f"{BASE}/{document_id}/embeddings/status")).json()
    await reranked_client.post(RERANKED_URL, json={"document_id": document_id, "query": "revenue"})
    after = (await reranked_client.get(f"{BASE}/{document_id}/embeddings/status")).json()
    assert after["embedding_status"] == before["embedding_status"] == "completed"
    assert after["embedding_count"] == before["embedding_count"]
