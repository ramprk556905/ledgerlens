"""Integration tests for the document processing API."""

from tests.fixtures import pdf_factory as pf

UPLOAD_URL = "/api/v1/documents/upload"
BASE = "/api/v1/documents"


async def _upload(client, content: bytes, filename: str = "report.pdf"):
    return await client.post(UPLOAD_URL, files={"file": (filename, content, "application/pdf")})


async def _upload_and_process(api_client, content: bytes, filename: str):
    uploaded = await _upload(api_client, content, filename=filename)
    assert uploaded.status_code == 201
    document_id = uploaded.json()["id"]
    processed = await api_client.post(f"{BASE}/{document_id}/process")
    return document_id, processed


async def test_process_document_success(api_client):
    document_id, response = await _upload_and_process(api_client, pf.multi_page_pdf(2), "multi.pdf")
    assert response.status_code == 200
    body = response.json()
    assert body["document_id"] == document_id
    assert body["processing_status"] == "completed"
    assert body["total_pages"] == 2
    assert body["paragraph_count"] >= 2


async def test_process_updates_document_status(api_client):
    document_id, _ = await _upload_and_process(api_client, pf.heading_pdf(), "heading.pdf")
    detail = await api_client.get(f"{BASE}/{document_id}")
    assert detail.json()["processing_status"] == "completed"


async def test_pages_endpoint_returns_pages(api_client):
    document_id, _ = await _upload_and_process(api_client, pf.multi_page_pdf(2), "pages.pdf")
    response = await api_client.get(f"{BASE}/{document_id}/pages")
    assert response.status_code == 200
    body = response.json()
    assert body["total_pages"] == 2
    assert len(body["items"]) == 2
    assert body["items"][0]["page_number"] == 1
    assert "cleaned_text" in body["items"][0]


async def test_single_page_endpoint(api_client):
    document_id, _ = await _upload_and_process(api_client, pf.multi_page_pdf(2), "page.pdf")
    response = await api_client.get(f"{BASE}/{document_id}/pages/1")
    assert response.status_code == 200
    assert response.json()["page_number"] == 1


async def test_page_not_found_returns_404(api_client):
    document_id, _ = await _upload_and_process(api_client, pf.simple_narrative_pdf(), "p.pdf")
    response = await api_client.get(f"{BASE}/{document_id}/pages/99")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "PAGE_NOT_FOUND"


async def test_paragraphs_endpoint_returns_paragraphs(api_client):
    document_id, _ = await _upload_and_process(api_client, pf.sectioned_two_page_pdf(), "para.pdf")
    response = await api_client.get(f"{BASE}/{document_id}/paragraphs")
    assert response.status_code == 200
    body = response.json()
    assert body["total_paragraphs"] >= 1
    assert body["items"][0]["section_title"] == "Management Discussion"


async def test_process_unknown_document_returns_404(api_client):
    from uuid import uuid4

    response = await api_client.post(f"{BASE}/{uuid4()}/process")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "DOCUMENT_NOT_FOUND"


async def test_process_image_only_pdf_reports_failure(api_client):
    document_id, response = await _upload_and_process(api_client, pf.image_only_pdf(), "image.pdf")
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "PDF_TEXT_NOT_FOUND"

    detail = await api_client.get(f"{BASE}/{document_id}")
    assert detail.json()["processing_status"] == "failed"


async def test_reprocess_completed_document(api_client):
    document_id, first = await _upload_and_process(api_client, pf.multi_page_pdf(2), "reproc.pdf")
    assert first.status_code == 200
    second = await api_client.post(f"{BASE}/{document_id}/process")
    assert second.status_code == 200
    assert second.json()["total_pages"] == 2

    pages = await api_client.get(f"{BASE}/{document_id}/pages")
    assert pages.json()["total_pages"] == 2
