"""Integration tests for the chunking API (upload -> process -> chunk)."""

from uuid import uuid4

from tests.fixtures import pdf_factory as pf

UPLOAD_URL = "/api/v1/documents/upload"
BASE = "/api/v1/documents"


async def _upload_and_process(api_client, content: bytes, filename: str) -> str:
    uploaded = await api_client.post(
        UPLOAD_URL, files={"file": (filename, content, "application/pdf")}
    )
    assert uploaded.status_code == 201
    document_id = uploaded.json()["id"]
    processed = await api_client.post(f"{BASE}/{document_id}/process")
    assert processed.status_code == 200
    return document_id


async def test_generate_chunks_success(api_client):
    document_id = await _upload_and_process(api_client, pf.sectioned_two_page_pdf(), "c.pdf")
    response = await api_client.post(f"{BASE}/{document_id}/chunks/generate")
    assert response.status_code == 200
    body = response.json()
    assert body["document_id"] == document_id
    assert body["chunking_status"] == "completed"
    assert body["chunk_count"] > 0
    assert body["paragraph_count"] > 0


async def test_generate_requires_processed_document(api_client):
    uploaded = await api_client.post(
        UPLOAD_URL, files={"file": ("x.pdf", pf.simple_narrative_pdf(), "application/pdf")}
    )
    document_id = uploaded.json()["id"]
    response = await api_client.post(f"{BASE}/{document_id}/chunks/generate")
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "DOCUMENT_NOT_PROCESSED"


async def test_generate_missing_document(api_client):
    response = await api_client.post(f"{BASE}/{uuid4()}/chunks/generate")
    assert response.status_code == 404


async def test_list_chunks_pagination_and_links(api_client):
    document_id = await _upload_and_process(api_client, pf.sectioned_two_page_pdf(), "l.pdf")
    await api_client.post(f"{BASE}/{document_id}/chunks/generate")

    response = await api_client.get(f"{BASE}/{document_id}/chunks?page=1&page_size=5")
    assert response.status_code == 200
    body = response.json()
    assert body["page"] == 1
    assert body["page_size"] == 5
    assert body["total"] > 0
    for item in body["items"]:
        assert item["paragraph_id"]
        assert item["page_number"] >= 1
        assert item["end_char"] > item["start_char"]
        assert item["token_count"] > 0


async def test_get_single_chunk(api_client):
    document_id = await _upload_and_process(api_client, pf.simple_narrative_pdf(), "g.pdf")
    await api_client.post(f"{BASE}/{document_id}/chunks/generate")
    listing = await api_client.get(f"{BASE}/{document_id}/chunks")
    chunk_id = listing.json()["items"][0]["id"]

    response = await api_client.get(f"{BASE}/{document_id}/chunks/{chunk_id}")
    assert response.status_code == 200
    assert response.json()["id"] == chunk_id


async def test_get_chunk_not_found(api_client):
    document_id = await _upload_and_process(api_client, pf.simple_narrative_pdf(), "nf.pdf")
    await api_client.post(f"{BASE}/{document_id}/chunks/generate")
    response = await api_client.get(f"{BASE}/{document_id}/chunks/{uuid4()}")
    assert response.status_code == 404


async def test_rechunk_produces_no_duplicates(api_client):
    document_id = await _upload_and_process(api_client, pf.sectioned_two_page_pdf(), "rc.pdf")
    first = await api_client.post(f"{BASE}/{document_id}/chunks/generate")
    second = await api_client.post(f"{BASE}/{document_id}/chunks/generate")
    assert first.json()["chunk_count"] == second.json()["chunk_count"]

    listing = await api_client.get(f"{BASE}/{document_id}/chunks?page_size=200")
    assert listing.json()["total"] == second.json()["chunk_count"]


async def test_filter_by_paragraph(api_client):
    document_id = await _upload_and_process(api_client, pf.sectioned_two_page_pdf(), "fp.pdf")
    await api_client.post(f"{BASE}/{document_id}/chunks/generate")
    listing = await api_client.get(f"{BASE}/{document_id}/chunks?page_size=200")
    paragraph_id = listing.json()["items"][0]["paragraph_id"]

    filtered = await api_client.get(f"{BASE}/{document_id}/chunks?paragraph_id={paragraph_id}")
    assert filtered.status_code == 200
    assert all(item["paragraph_id"] == paragraph_id for item in filtered.json()["items"])
