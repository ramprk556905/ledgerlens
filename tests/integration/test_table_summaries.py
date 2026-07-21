"""Integration tests for the table-summary API (upload -> process -> extract -> summarize).

The test environment configures no LLM API key, so summaries are produced by the
deterministic fallback path. This keeps the tests fully offline with no external
network calls while still exercising the end-to-end endpoints.
"""

from uuid import uuid4

from tests.fixtures import pdf_factory as pf

UPLOAD_URL = "/api/v1/documents/upload"
BASE = "/api/v1/documents"


async def _upload_process_extract(api_client, content: bytes, filename: str) -> str:
    uploaded = await api_client.post(
        UPLOAD_URL, files={"file": (filename, content, "application/pdf")}
    )
    assert uploaded.status_code == 201, uploaded.text
    document_id = uploaded.json()["id"]
    processed = await api_client.post(f"{BASE}/{document_id}/process")
    assert processed.status_code == 200, processed.text
    extracted = await api_client.post(f"{BASE}/{document_id}/tables/extract")
    assert extracted.status_code == 200, extracted.text
    return document_id


async def test_generate_summaries_success(api_client):
    document_id = await _upload_process_extract(api_client, pf.currency_table_pdf(), "c.pdf")
    response = await api_client.post(f"{BASE}/{document_id}/tables/summaries/generate")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["document_id"] == document_id
    assert body["table_summary_status"] == "completed"
    assert body["table_count"] == 1
    assert body["summary_count"] == 1
    # No API key in tests -> deterministic fallback path.
    assert body["fallback_count"] == 1
    assert body["source_model"] is None


async def test_every_table_has_a_summary(api_client):
    document_id = await _upload_process_extract(api_client, pf.two_tables_one_page_pdf(), "two.pdf")
    listing = await api_client.get(f"{BASE}/{document_id}/tables")
    table_total = listing.json()["total"]
    assert table_total >= 1

    gen = await api_client.post(f"{BASE}/{document_id}/tables/summaries/generate")
    assert gen.json()["summary_count"] == table_total

    summaries = await api_client.get(f"{BASE}/{document_id}/tables/summaries")
    assert summaries.json()["total"] == table_total
    for item in summaries.json()["items"]:
        assert item["summary_text"].strip()
        assert item["search_text"].strip()


async def test_get_single_table_summary(api_client):
    document_id = await _upload_process_extract(api_client, pf.ruled_table_pdf(), "r.pdf")
    await api_client.post(f"{BASE}/{document_id}/tables/summaries/generate")
    listing = await api_client.get(f"{BASE}/{document_id}/tables")
    table_id = listing.json()["items"][0]["id"]
    response = await api_client.get(f"{BASE}/{document_id}/tables/{table_id}/summary")
    assert response.status_code == 200
    body = response.json()
    assert body["table_id"] == table_id
    assert body["summary_text"].strip()


async def test_summary_search_text_contains_table_context(api_client):
    document_id = await _upload_process_extract(api_client, pf.currency_table_pdf(), "s.pdf")
    await api_client.post(f"{BASE}/{document_id}/tables/summaries/generate")
    summaries = await api_client.get(f"{BASE}/{document_id}/tables/summaries")
    search_text = summaries.json()["items"][0]["search_text"]
    assert "Columns:" in search_text or "Rows:" in search_text


async def test_generate_requires_extracted_tables(api_client):
    uploaded = await api_client.post(
        UPLOAD_URL, files={"file": ("x.pdf", pf.ruled_table_pdf(), "application/pdf")}
    )
    document_id = uploaded.json()["id"]
    await api_client.post(f"{BASE}/{document_id}/process")
    # Tables not extracted yet.
    response = await api_client.post(f"{BASE}/{document_id}/tables/summaries/generate")
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "DOCUMENT_TABLES_NOT_EXTRACTED"


async def test_generate_missing_document(api_client):
    response = await api_client.post(f"{BASE}/{uuid4()}/tables/summaries/generate")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "DOCUMENT_NOT_FOUND"


async def test_regeneration_replaces_summaries(api_client):
    document_id = await _upload_process_extract(api_client, pf.ruled_table_pdf(), "re.pdf")
    first = await api_client.post(f"{BASE}/{document_id}/tables/summaries/generate")
    second = await api_client.post(f"{BASE}/{document_id}/tables/summaries/generate")
    assert second.status_code == 200
    assert second.json()["summary_count"] == first.json()["summary_count"] == 1
    listing = await api_client.get(f"{BASE}/{document_id}/tables/summaries")
    assert listing.json()["total"] == 1


async def test_no_tables_succeeds_with_zero(api_client):
    document_id = await _upload_process_extract(api_client, pf.page_without_table_pdf(), "n.pdf")
    response = await api_client.post(f"{BASE}/{document_id}/tables/summaries/generate")
    assert response.status_code == 200
    body = response.json()
    assert body["table_summary_status"] == "completed"
    assert body["summary_count"] == 0


async def test_get_summary_not_found(api_client):
    document_id = await _upload_process_extract(api_client, pf.ruled_table_pdf(), "nf.pdf")
    await api_client.post(f"{BASE}/{document_id}/tables/summaries/generate")
    response = await api_client.get(f"{BASE}/{document_id}/tables/{uuid4()}/summary")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "TABLE_SUMMARY_NOT_FOUND"
