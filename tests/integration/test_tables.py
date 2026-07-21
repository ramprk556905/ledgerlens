"""Integration tests for the table extraction API (upload -> process -> extract)."""

from uuid import uuid4

from tests.fixtures import pdf_factory as pf

UPLOAD_URL = "/api/v1/documents/upload"
BASE = "/api/v1/documents"


async def _upload_and_process(api_client, content: bytes, filename: str) -> str:
    uploaded = await api_client.post(
        UPLOAD_URL, files={"file": (filename, content, "application/pdf")}
    )
    assert uploaded.status_code == 201, uploaded.text
    document_id = uploaded.json()["id"]
    processed = await api_client.post(f"{BASE}/{document_id}/process")
    assert processed.status_code == 200, processed.text
    return document_id


async def test_extract_ruled_table_success(api_client):
    document_id = await _upload_and_process(api_client, pf.ruled_table_pdf(), "r.pdf")
    response = await api_client.post(f"{BASE}/{document_id}/tables/extract")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["document_id"] == document_id
    assert body["table_extraction_status"] == "completed"
    assert body["table_count"] == 1
    assert "pdfplumber_lines" in body["methods_used"]


async def test_extract_borderless_table_success(api_client):
    document_id = await _upload_and_process(api_client, pf.borderless_table_pdf(), "b.pdf")
    response = await api_client.post(f"{BASE}/{document_id}/tables/extract")
    assert response.json()["table_count"] == 1
    assert "pdfplumber_text" in response.json()["methods_used"]


async def test_extract_no_tables_succeeds_with_zero(api_client):
    document_id = await _upload_and_process(api_client, pf.page_without_table_pdf(), "n.pdf")
    response = await api_client.post(f"{BASE}/{document_id}/tables/extract")
    assert response.status_code == 200
    body = response.json()
    assert body["table_extraction_status"] == "completed"
    assert body["table_count"] == 0


async def test_prose_and_lists_not_extracted(api_client):
    for builder, name in [
        (pf.numeric_prose_pdf, "prose.pdf"),
        (pf.numbered_bullet_list_pdf, "list.pdf"),
    ]:
        document_id = await _upload_and_process(api_client, builder(), name)
        response = await api_client.post(f"{BASE}/{document_id}/tables/extract")
        assert response.json()["table_count"] == 0


async def test_extract_requires_processed_document(api_client):
    uploaded = await api_client.post(
        UPLOAD_URL, files={"file": ("x.pdf", pf.ruled_table_pdf(), "application/pdf")}
    )
    document_id = uploaded.json()["id"]
    response = await api_client.post(f"{BASE}/{document_id}/tables/extract")
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "DOCUMENT_NOT_PROCESSED"


async def test_extract_missing_document(api_client):
    response = await api_client.post(f"{BASE}/{uuid4()}/tables/extract")
    assert response.status_code == 404


async def test_re_extraction_replaces_tables(api_client):
    document_id = await _upload_and_process(api_client, pf.ruled_table_pdf(), "re.pdf")
    first = await api_client.post(f"{BASE}/{document_id}/tables/extract")
    second = await api_client.post(f"{BASE}/{document_id}/tables/extract")
    assert second.status_code == 200
    assert second.json()["table_count"] == first.json()["table_count"] == 1
    listing = await api_client.get(f"{BASE}/{document_id}/tables")
    assert listing.json()["total"] == 1


async def test_list_tables_pagination_and_fields(api_client):
    document_id = await _upload_and_process(api_client, pf.currency_table_pdf(), "c.pdf")
    await api_client.post(f"{BASE}/{document_id}/tables/extract")
    response = await api_client.get(f"{BASE}/{document_id}/tables?page=1&page_size=10")
    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 1
    item = body["items"][0]
    assert item["page_number"] >= 1
    assert item["headers"]
    assert item["rows"]
    assert item["markdown_content"].startswith("|")
    assert "x0" in item["bounding_box"]
    assert 0.0 <= item["extraction_confidence"] <= 1.0


async def test_get_single_table(api_client):
    document_id = await _upload_and_process(api_client, pf.ruled_table_pdf(), "g.pdf")
    await api_client.post(f"{BASE}/{document_id}/tables/extract")
    listing = await api_client.get(f"{BASE}/{document_id}/tables")
    table_id = listing.json()["items"][0]["id"]
    response = await api_client.get(f"{BASE}/{document_id}/tables/{table_id}")
    assert response.status_code == 200
    assert response.json()["id"] == table_id


async def test_get_table_not_found(api_client):
    document_id = await _upload_and_process(api_client, pf.ruled_table_pdf(), "nf.pdf")
    await api_client.post(f"{BASE}/{document_id}/tables/extract")
    response = await api_client.get(f"{BASE}/{document_id}/tables/{uuid4()}")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "TABLE_NOT_FOUND"


async def test_continuation_detected_across_pages(api_client):
    document_id = await _upload_and_process(
        api_client, pf.two_page_continued_table_pdf(), "cont.pdf"
    )
    await api_client.post(f"{BASE}/{document_id}/tables/extract")
    listing = await api_client.get(f"{BASE}/{document_id}/tables")
    items = listing.json()["items"]
    assert len(items) == 2
    continuations = [i for i in items if i["is_continuation"]]
    assert len(continuations) == 1
    assert continuations[0]["continuation_of_table_id"] is not None


async def test_list_filters_min_confidence(api_client):
    document_id = await _upload_and_process(api_client, pf.ruled_table_pdf(), "mc.pdf")
    await api_client.post(f"{BASE}/{document_id}/tables/extract")
    response = await api_client.get(f"{BASE}/{document_id}/tables?min_confidence=0.99")
    assert response.status_code == 200
    assert response.json()["total"] == 0
