"""Integration tests for the keyword-search API endpoint."""

from uuid import uuid4

from tests.fixtures.embedding_data import make_embeddable_document

_KEYWORD_URL = "/api/v1/search/keyword"


async def _seed(session_factory, **kwargs):
    async with session_factory() as session:
        return await make_embeddable_document(session, **kwargs)


async def test_keyword_search_returns_text_and_table_results(api_client, session_factory) -> None:
    doc = await _seed(
        session_factory,
        chunk_texts=["Net income increased in 2025"],
        summary_texts=["Total revenue was 4.8 million"],
        unique="1",
    )
    response = await api_client.post(
        _KEYWORD_URL, json={"document_id": str(doc.id), "query": "net income"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["search_type"] == "keyword"
    assert body["count"] >= 1
    assert body["results"][0]["match_type"]


async def test_keyword_search_year_and_percentage(api_client, session_factory) -> None:
    doc = await _seed(
        session_factory,
        chunk_texts=["Operating margin was 12.5% in fiscal 2025"],
        summary_texts=[],
        unique="2",
    )
    year = await api_client.post(_KEYWORD_URL, json={"document_id": str(doc.id), "query": "2025"})
    assert year.status_code == 200
    assert year.json()["count"] == 1

    pct = await api_client.post(_KEYWORD_URL, json={"document_id": str(doc.id), "query": "12.5%"})
    assert pct.status_code == 200
    assert pct.json()["count"] == 1


async def test_keyword_search_quoted_phrase(api_client, session_factory) -> None:
    doc = await _seed(
        session_factory,
        chunk_texts=["The net income figure grew"],
        summary_texts=[],
        unique="3",
    )
    response = await api_client.post(
        _KEYWORD_URL, json={"document_id": str(doc.id), "query": '"net income"'}
    )
    assert response.status_code == 200
    assert "net income" in response.json()["results"][0]["matched_terms"]


async def test_keyword_search_page_and_section_filters(api_client, session_factory) -> None:
    doc = await _seed(
        session_factory,
        chunk_texts=["Net income appears here"],
        summary_texts=[],
        unique="4",
        section_title="Income Statement",
        page_number=2,
    )
    ok = await api_client.post(
        _KEYWORD_URL,
        json={
            "document_id": str(doc.id),
            "query": "net income",
            "page_number": 2,
            "section_title": "Income Statement",
        },
    )
    assert ok.status_code == 200
    assert ok.json()["count"] == 1

    miss = await api_client.post(
        _KEYWORD_URL,
        json={"document_id": str(doc.id), "query": "net income", "page_number": 9},
    )
    assert miss.status_code == 200
    assert miss.json()["count"] == 0


async def test_keyword_search_result_type_filter(api_client, session_factory) -> None:
    doc = await _seed(
        session_factory,
        chunk_texts=["Net income narrative"],
        summary_texts=["Net income table"],
        unique="5",
    )
    response = await api_client.post(
        _KEYWORD_URL,
        json={
            "document_id": str(doc.id),
            "query": "net income",
            "result_types": ["table_summary"],
        },
    )
    assert response.status_code == 200
    results = response.json()["results"]
    assert results
    assert all(item["result_type"] == "table_summary" for item in results)


async def test_keyword_search_unknown_document_returns_404(api_client) -> None:
    response = await api_client.post(
        _KEYWORD_URL, json={"document_id": str(uuid4()), "query": "net income"}
    )
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "DOCUMENT_NOT_FOUND"


async def test_keyword_search_empty_query_returns_400(api_client) -> None:
    response = await api_client.post(_KEYWORD_URL, json={"query": "   "})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "KEYWORD_SEARCH_QUERY_EMPTY"


async def test_keyword_search_too_long_query_returns_400(api_client) -> None:
    response = await api_client.post(_KEYWORD_URL, json={"query": "revenue " * 100})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "KEYWORD_SEARCH_QUERY_TOO_LONG"


async def test_keyword_search_no_results_is_empty_list(api_client, session_factory) -> None:
    doc = await _seed(session_factory, chunk_texts=["Net income"], summary_texts=[], unique="6")
    response = await api_client.post(
        _KEYWORD_URL, json={"document_id": str(doc.id), "query": "zznonexistent"}
    )
    assert response.status_code == 200
    assert response.json()["results"] == []


async def test_keyword_search_works_without_embeddings(api_client, session_factory) -> None:
    doc = await _seed(
        session_factory, chunk_texts=["Net income figure"], summary_texts=[], unique="7"
    )
    response = await api_client.post(
        _KEYWORD_URL, json={"document_id": str(doc.id), "query": "net income"}
    )
    assert response.status_code == 200
    assert response.json()["count"] == 1


async def test_semantic_endpoint_still_routed(api_client, session_factory) -> None:
    doc = await _seed(session_factory, chunk_texts=["Net income"], summary_texts=[], unique="8")
    response = await api_client.post(
        "/api/v1/search", json={"document_id": str(doc.id), "query": "net income"}
    )
    # The semantic route remains mounted and returns a controlled error (not 404)
    # when embeddings/provider are unavailable in the test environment.
    assert response.status_code != 404


async def test_keyword_search_top_k(api_client, session_factory) -> None:
    doc = await _seed(
        session_factory,
        chunk_texts=["Net income a", "Net income b", "Net income c"],
        summary_texts=[],
        unique="9",
    )
    response = await api_client.post(
        _KEYWORD_URL, json={"document_id": str(doc.id), "query": "net income", "top_k": 2}
    )
    assert response.status_code == 200
    assert response.json()["count"] == 2
